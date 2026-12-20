"""Локальная проверка гипотез трёх независимых рецензентов."""

import _paths  # Подключаем общие модули модели.

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, QuantileRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from core import sizes
from hours_experiment import fit_predict, predict_group_median, summarize
from team_assembly import (EARLY, KEY, LEAD, MAIN, MISSING_SYSTEMS, STREAM, SYSTEMS, SYSTEM_COUNT,
                           add_early_features, hours_group_keys, load_history, make_splits,
                           normalize_stream, save_csv)

EXECUTORS = "Команда исполнитель"
EXTRA_TEAM_BAND = "extra_team_band"


def extra_team_band(executors, leaders):
    def teams(value):
        return {part.strip().casefold() for part in value.split(",") if part.strip()}

    assigned, leading = teams(executors), teams(leaders)
    if not assigned or not leading:
        return "unknown"
    count = len(assigned - leading)
    return str(count) if count < 2 else "2+"


def forecast_group_median_extra_teams(train, validation):
    """Уточнить групповую медиану по похожей подгруппе с известными исполнителями."""
    def keys(rows):
        primary = hours_group_keys(rows)
        return pd.MultiIndex.from_arrays([
            *(primary.get_level_values(i) for i in range(primary.nlevels)), rows[EXTRA_TEAM_BAND],
        ])

    parent = predict_group_median(train, validation)
    known_train = train.loc[train[EXTRA_TEAM_BAND].ne("unknown")]
    stats = known_train.y_true.groupby(keys(known_train)).agg(["median", "size"])
    matched = stats.reindex(keys(validation))
    count = matched["size"].fillna(0).to_numpy()
    subgroup_median = matched["median"].to_numpy()
    return parent + np.where(count > 0, count / (count + 10) * (subgroup_median - parent), 0)


def weighted_median(values, weights):
    order = np.argsort(values, kind="stable")
    cumulative = weights[order].cumsum()
    middle = np.searchsorted(cumulative, cumulative[-1] / 2)
    return float(values[order[middle]])


def system_band_groups(rows):
    bands = pd.cut(rows[SYSTEM_COUNT], [0, 1, 3, np.inf], labels=["1", "2–3", "4+"])
    return rows.assign(systems_band=bands.astype("string").fillna("unknown"))


def forecast_recent_medians(train, validation, cutoff):
    """Взвесить исторические результаты по давности завершения с периодом полураспада 180 дней."""
    aged = system_band_groups(train)
    age = (cutoff - aged["finish"]).dt.total_seconds() / 86400
    assert age.gt(0).all()
    aged["weight"] = np.exp2(-age / 180)
    reference = weighted_median(aged.y_true.to_numpy(), aged.weight.to_numpy())
    estimates = {}
    for key, part in aged.groupby([STREAM, "systems_band"]):
        weights = part.weight.to_numpy()
        local = weighted_median(part.y_true.to_numpy(), weights)
        effective_count = weights.sum() ** 2 / np.square(weights).sum()
        estimates[key] = reference + effective_count / (effective_count + 10) * (local - reference)
    adjusted = np.array([estimates.get(key, reference) for key in
                         system_band_groups(validation)[[STREAM, "systems_band"]]
                         .itertuples(index=False, name=None)])
    return np.full(len(validation), reference), adjusted


def forecast_ordinal_size(train, validation):
    """Получить согласованные оценки часов и размера из вероятностей превышения порогов."""
    thresholds = np.array([16, 40, 80, 160, 320])
    train_known = train.loc[train[STREAM].ne("")]
    known = validation[STREAM].isin(train_known[STREAM])
    out = np.full(len(validation), float(train.y_true.median()))
    if not known.any():
        return out
    fields = [STREAM, LEAD, SYSTEM_COUNT, MISSING_SYSTEMS]
    preprocess = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), [STREAM, LEAD]),
        ("count", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), [SYSTEM_COUNT]),
        ("missing", "passthrough", [MISSING_SYSTEMS]),
    ])
    before = preprocess.fit_transform(train_known[fields])
    after = preprocess.transform(validation.loc[known, fields])
    cumulative = []
    for limit in thresholds:
        target = train_known.y_true.ge(limit)
        if target.nunique() == 1:
            cumulative.append(np.full(known.sum(), float(target.iloc[0])))
            continue
        model = LogisticRegression(C=1, max_iter=500).fit(before, target)
        cumulative.append(model.predict_proba(after)[:, 1])
    above = np.minimum.accumulate(np.column_stack(cumulative), axis=1)
    class_probability = -np.diff(np.column_stack((np.ones(len(above)), above, np.zeros(len(above)))),
                                 axis=1)
    train_classes = np.searchsorted(thresholds, train_known.y_true, side="right")
    representatives = train_known.groupby(train_classes).y_true.median()
    out[known.to_numpy()] = representatives.reindex(class_probability.argmax(axis=1)).to_numpy()
    return out


def run(path, out):
    history, control = load_history(path)
    history = add_early_features(history)
    history[EXTRA_TEAM_BAND] = [
        extra_team_band(executors, leaders) for executors, leaders in
        zip(normalize_stream(history[EXECUTORS]), history[LEAD])
    ]
    history["historical_size"] = normalize_stream(history["Размер итоговый"]).str.lower()
    history["historical_size"] = history["historical_size"].replace("extremel", "extreme l")
    fields = [KEY, LEAD, SYSTEMS, SYSTEM_COUNT, MISSING_SYSTEMS, EXTRA_TEAM_BAND, "finish",
              "historical_size"]
    periods = [("main", MAIN, history, 587, 155),
               ("early", EARLY, history.loc[history["finish"].lt(MAIN)], 355, 157)]
    metrics, predictions = [], []
    for period, cutoff, source, expected_train, expected_validation in periods:
        split = make_splits(source, cutoff)
        actual = split.loc[split["target"].eq("hours")].merge(
            source[fields], on=KEY, validate="one_to_one")
        train = actual.loc[actual["split"].eq("train")]
        validation = actual.loc[actual["split"].eq("validation")]
        assert (len(train), len(validation)) == (expected_train, expected_validation)
        assert set(actual[KEY]).isdisjoint(control[KEY])
        facts = validation.y_true.to_numpy()
        recorded_size = validation.historical_size
        size_by_hours = np.char.lower(sizes(facts).astype(str))
        large_cutoff = float(train.y_true.quantile(.9))
        recent_baseline, recent_groups = forecast_recent_medians(train, validation, cutoff)
        forecasts = {
            "median": np.full(len(validation), float(train.y_true.median())),
            "group_median_shrunk": predict_group_median(train, validation),
            "group_median_extra_teams": forecast_group_median_extra_teams(train, validation),
            "recent_median": recent_baseline,
            "recent_stream_systems_median": recent_groups,
            "ordinal_size": forecast_ordinal_size(train, validation),
        }
        for name, categories in [
            ("median_regression", [STREAM, LEAD]),
            ("median_regression_extra_teams", [STREAM, LEAD, EXTRA_TEAM_BAND]),
        ]:
            median_regression = QuantileRegressor(quantile=.5, alpha=.01, solver="highs")
            forecasts[name] = fit_predict(
                train, validation, categories, True, median_regression, False, scale_count=True)
        for name, result in forecasts.items():
            assert len(result) == len(validation) and np.isfinite(result).all()
            scores = summarize(facts, result, size_by_hours, recorded_size, large_cutoff)
            scores["extreme_hits_by_hours"] = int(((facts >= 320) & (result >= 320)).sum())
            scores["extreme_false_by_hours"] = int(((facts < 320) & (result >= 320)).sum())
            metrics.append({"period": period, "cutoff": cutoff, "model": name, **scores})
            predictions.append(pd.DataFrame({
                KEY: validation[KEY], "period": period, "model": name, "actual_hours": facts,
                "predicted_hours": result, "actual_size": recorded_size,
                "predicted_size": sizes(result), "large": facts >= large_cutoff,
            }))
    summary = pd.DataFrame(metrics)
    out.mkdir(parents=True, exist_ok=True)
    save_csv(summary, out / "metrics.csv")
    save_csv(pd.concat(predictions, ignore_index=True), out / "predictions.csv")
    columns = ["period", "model", "N", "MAE", "large_MAE", "large_under_N", "size_correct"]
    print(summary[columns].round(3).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("xls", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.xls, args.output)
