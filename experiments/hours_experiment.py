"""Проверка дополнительных входных полей для прогноза часов."""

import _paths  # Подключаем общие модули модели.

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, QuantileRegressor, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor
from threadpoolctl import threadpool_limits

from core import sizes
from team_assembly import (EARLY, KEY, LEAD, MAIN, MISSING_SYSTEMS, STREAM, SYSTEM_COUNT,
                           add_early_features, fit_group_median, forecast_group_median, load_history,
                           make_splits, normalize_stream, save_csv)
RIDGE_VARIANTS = {
    "ridge_stream": ([STREAM], False),
    "ridge_stream_systems": ([STREAM], True),
    "ridge_stream_systems_lead": ([STREAM, LEAD], True),
}


def fit_predict(train, validation, categories, include_count, estimator, log_target, scale_count=False):
    transformers = [("categories", OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                     categories)]
    if include_count:
        imputer = SimpleImputer(strategy="median")
        count_transformer = make_pipeline(imputer, StandardScaler()) if scale_count else imputer
        transformers.extend([
            ("count", count_transformer, [SYSTEM_COUNT]),
            ("missing", "passthrough", [MISSING_SYSTEMS]),
        ])
    known_train = train.loc[train[STREAM].ne("")]
    model = make_pipeline(ColumnTransformer(transformers), estimator)
    target = known_train["y_true"]
    model.fit(known_train, np.log1p(target) if log_target else target)
    known = validation[STREAM].isin(known_train[STREAM])
    predictions = np.full(len(validation), float(train["y_true"].median()))
    if known.any():
        raw_predictions = model.predict(validation.loc[known])
        values = np.expm1(raw_predictions) if log_target else raw_predictions
        predictions[known.to_numpy()] = np.maximum(0, values)
    if not np.isfinite(predictions).all():
        raise ValueError("Получен неконечный прогноз.")
    return predictions


def predict_catboost(train, validation):
    from catboost import CatBoostRegressor

    fields = [STREAM, LEAD, SYSTEM_COUNT, MISSING_SYSTEMS]
    known_train = train.loc[train[STREAM].ne("")]
    known = validation[STREAM].isin(known_train[STREAM])
    predictions = np.full(len(validation), float(train["y_true"].median()))
    if not known.any():
        return predictions

    median_count = known_train[SYSTEM_COUNT].median()
    train_features = known_train[fields].fillna({SYSTEM_COUNT: median_count})
    validation_features = validation.loc[known, fields].fillna({SYSTEM_COUNT: median_count})
    # Фиксированные настройки. Валидация не используется для остановки или подбора.
    model = CatBoostRegressor(
        loss_function="MAE", depth=4, iterations=300, learning_rate=0.05,
        random_seed=42, thread_count=4, allow_writing_files=False, verbose=False,
    )
    model.fit(train_features, known_train["y_true"], cat_features=[STREAM, LEAD])
    predictions[known.to_numpy()] = np.maximum(0, model.predict(validation_features))
    if not np.isfinite(predictions).all():
        raise ValueError("CatBoost выдал неконечный прогноз.")
    return predictions


def predict_group_median(train, validation):
    """Сгладить оценки малых групп в сторону общей медианы обучения."""
    return forecast_group_median(fit_group_median(train), validation)


def predict_nearest_median(train, validation, min_neighbors=30):
    """Использовать медиану ближайших примеров с учётом одинаковых расстояний."""
    median = float(train["y_true"].median())
    counts = train[SYSTEM_COUNT].to_numpy(dtype=float)
    target = train["y_true"].to_numpy()
    streams = train[STREAM].to_numpy()
    teams = train[LEAD].to_numpy()
    approved_streams = set(streams) - {""}
    predictions = []
    for stream, lead, count in validation[[STREAM, LEAD, SYSTEM_COUNT]].itertuples(index=False, name=None):
        if stream not in approved_streams:
            predictions.append(median)
            continue
        # Различие категории даёт один балл расстояния. Разница в три системы также даёт один балл.
        count_distance = np.where(np.isnan(counts) | pd.isna(count),
                                  np.isnan(counts) != pd.isna(count),
                                  np.minimum(np.abs(counts - count) / 3, 1))
        distance = (streams != stream).astype(float) + (teams != lead) + count_distance
        cutoff_idx = min(min_neighbors, len(distance)) - 1
        cutoff = np.partition(distance, cutoff_idx)[cutoff_idx]
        predictions.append(float(np.median(target[distance <= cutoff])))
    return np.asarray(predictions)


def predict_pooled_median(train, validation, categories):
    """Объединить наблюдения по категориям, исключённым из группировки."""
    median = float(train["y_true"].median())

    def grouped(rows):
        bands = pd.cut(rows[SYSTEM_COUNT], [0, 1, 3, np.inf], labels=["1", "2–3", "4+"])
        return rows.assign(systems_band=bands.astype("string").fillna("unknown"))

    fields = [*categories, "systems_band"]
    stats = grouped(train).groupby(fields, observed=True)["y_true"].agg(["median", "size"])
    inputs = grouped(validation)
    keys = inputs[fields[0]] if len(fields) == 1 else pd.MultiIndex.from_frame(inputs[fields])
    matched = stats.reindex(keys)
    count = matched["size"].fillna(0).to_numpy()
    return median + (count / (count + 10)) * (matched["median"].fillna(median).to_numpy() - median)


def predict_size_then_hours(train, validation):
    """Выбрать размер по входам и использовать наблюдаемые часы обучения внутри категории."""
    fields = [STREAM, LEAD, SYSTEM_COUNT, MISSING_SYSTEMS]
    known_train = train.loc[train[STREAM].ne("")]
    known = validation[STREAM].isin(known_train[STREAM])
    predictions = np.full(len(validation), float(train["y_true"].median()))
    if not known.any():
        return predictions
    labels = sizes(known_train["y_true"])
    representatives = known_train.groupby(labels)["y_true"].median()
    preprocess = ColumnTransformer([
        ("category", OneHotEncoder(handle_unknown="ignore"), [STREAM, LEAD]),
        ("count", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), [SYSTEM_COUNT]),
        ("missing", "passthrough", [MISSING_SYSTEMS]),
    ])
    model = make_pipeline(preprocess, LogisticRegression(C=1.0, max_iter=500))
    model.fit(known_train[fields], labels)
    classes = model.predict(validation.loc[known, fields])
    predictions[known.to_numpy()] = representatives.loc[classes].to_numpy()
    return predictions


def summarize(facts, predicted, size_by_hours, observed_size, large_cutoff):
    errors = predicted - facts
    large = facts >= large_cutoff
    predicted_sizes = np.char.lower(sizes(predicted).astype(str))
    comparable = observed_size.isin(["xs", "s", "m", "l", "xl", "extreme l"]).to_numpy()
    return {
        "N": len(facts),
        "MAE": np.abs(errors).mean(),
        "large_cutoff_train_p90": large_cutoff,
        "large_N": int(large.sum()),
        "large_MAE": float(np.abs(errors[large]).mean()),
        "large_bias": float(errors[large].mean()),
        "large_under_N": int((errors[large] < 0).sum()),
        "size_N": int(comparable.sum()),
        "size_correct": int((predicted_sizes[comparable] == observed_size[comparable]).sum()),
        "size_by_hours_correct": int((predicted_sizes == size_by_hours).sum()),
        "predicted_size_categories": int(np.unique(predicted_sizes).size),
        "predicted_M": int((predicted_sizes == "m").sum()),
        "actual_hours_ge_320": int((facts >= 320).sum()),
        "predicted_Extreme_L": int((predicted_sizes == "extreme l").sum()),
    }


def run(path, out, family="ridge"):
    history, control = load_history(path, include_early_context=family == "hours_size")
    history = add_early_features(history)
    history["historical_size"] = normalize_stream(history["Размер итоговый"]).str.lower()
    history["historical_size"] = history["historical_size"].replace("extremel", "extreme l")
    fields = [KEY, LEAD, SYSTEM_COUNT, MISSING_SYSTEMS, "historical_size"]
    periods = [("main", MAIN, history, 587, 155),
               ("early", EARLY, history.loc[history["finish"].lt(MAIN)], 355, 157)]
    metrics = []
    predictions = []
    for period, cutoff, source, expected_train, expected_validation in periods:
        actual = make_splits(source, cutoff)
        actual = actual.loc[actual["target"].eq("hours")].merge(
            source[fields], on=KEY, validate="one_to_one")
        train = actual.loc[actual["split"].eq("train")]
        validation = actual.loc[actual["split"].eq("validation")]
        assert (len(train), len(validation)) == (expected_train, expected_validation)
        assert set(actual[KEY]).isdisjoint(control[KEY])
        facts = validation["y_true"].to_numpy()
        observed_size = validation["historical_size"]
        large_cutoff = float(train["y_true"].quantile(0.90))
        size_by_hours = np.char.lower(sizes(facts).astype(str))
        candidates = {"median": np.full(len(validation), float(train["y_true"].median()))}
        if family == "ridge":
            for name, settings in RIDGE_VARIANTS.items():
                ridge = Ridge(alpha=1.0, solver="svd")
                candidates[name] = fit_predict(train, validation, *settings, ridge, True, scale_count=True)
        elif family == "catboost":
            forest = RandomForestRegressor(n_estimators=100, min_samples_leaf=5, random_state=42)
            candidates["forest_systems_lead_log"] = fit_predict(
                train, validation, [STREAM, LEAD], True, forest, True)
            candidates["catboost_mae"] = predict_catboost(train, validation)
        elif family == "hours_size":
            candidates["group_median_shrunk"] = predict_group_median(train, validation)
            regression = QuantileRegressor(quantile=0.5, alpha=0.01, solver="highs")
            candidates["median_regression"] = fit_predict(
                train, validation, [STREAM, LEAD], True, regression, False, scale_count=True)
            candidates["size_then_hours"] = predict_size_then_hours(train, validation)
            if period == "main":
                main_train = train
        elif family == "boost_neighbors":
            candidates["group_median_shrunk"] = predict_group_median(train, validation)
            candidates["nearest_median"] = predict_nearest_median(train, validation)
            boosting = HistGradientBoostingRegressor(
                loss="absolute_error", max_iter=150, learning_rate=0.05,
                max_leaf_nodes=7, min_samples_leaf=15, early_stopping=False, random_state=42,
            )
            with threadpool_limits(limits=4):
                candidates["hist_boost_mae"] = fit_predict(
                    train, validation, [STREAM, LEAD], True, boosting, False)
        elif family == "pooling":
            candidates["group_median_shrunk"] = predict_group_median(train, validation)
            for name, categories in [
                ("systems_band_median", []),
                ("stream_systems_band_median", [STREAM]),
                ("lead_systems_band_median", [LEAD]),
            ]:
                candidates[name] = predict_pooled_median(train, validation, categories)
        else:
            transforms = (False, True) if family == "trees_compare" else (False,)
            for log_target in transforms:
                suffix = "_log" if log_target else ""
                estimators = {
                    "tree_systems_lead": DecisionTreeRegressor(max_depth=3, random_state=42),
                    "forest_systems_lead": RandomForestRegressor(
                        n_estimators=100, min_samples_leaf=5, random_state=42),
                }
                for name, estimator in estimators.items():
                    candidates[name + suffix] = fit_predict(
                        train, validation, [STREAM, LEAD], True, estimator, log_target)
        for name, values in candidates.items():
            result = summarize(facts, values, size_by_hours, observed_size, large_cutoff)
            metrics.append({"period": period, "cutoff": cutoff, "model": name, **result})
            predictions.append(pd.DataFrame({
                KEY: validation[KEY], "period": period, "model": name, "actual_hours": facts,
                "predicted_hours": values, "actual_size": observed_size,
                "predicted_size": sizes(values), "large": facts >= large_cutoff,
            }))
    summary = pd.DataFrame(metrics)
    out.mkdir(parents=True, exist_ok=True)
    save_csv(summary, out / "metrics.csv")
    save_csv(pd.concat(predictions, ignore_index=True), out / "predictions.csv")
    if family == "hours_size":
        # Проверяем только диапазон прогнозов. Факты контрольных инициатив отсутствуют.
        values = predict_group_median(main_train, add_early_features(control))
        preview = control[[KEY]].assign(predicted_hours=values.round(2), predicted_size=sizes(values))
        save_csv(preview, out / "control_preview_group_median.csv")
    print(summary.round(dict.fromkeys(summary.select_dtypes(include="number"), 3)).to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("xls", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--family", choices=["ridge", "trees", "trees_compare", "catboost", "hours_size",
                                            "boost_neighbors", "pooling"],
                        default="ridge")
    args = parser.parse_args()
    run(args.xls, args.output, args.family)


if __name__ == "__main__":
    main()
