"""Воспроизводимая табличная модель оценки инициатив Петрович-ТЕХ."""

import argparse
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeRegressor

REASON = "Причина оценки часов"
from core import TARGETS, sizes

STREAM = "Stream инициатор"
SYSTEMS = "Information System"
LEAD = "Лидирующая команда"
SYSTEM_COUNT = "system_count"
MISSING_SYSTEMS = "systems_missing"
KEY = "Key"
FORECAST_MODES = ("baseline", "group-median", "hybrid")  # Табличные режимы экспорта A9.
ALL_MODES = FORECAST_MODES
DEFAULT_MODE = "hybrid"
JOIN = [KEY, "target", "split"]
PRED = [KEY, "target", "model", "split", "y_pred"]
MAIN = pd.Timestamp("2026-03-16 14:29")
EARLY = pd.Timestamp("2025-07-01")
MODEL_GROUPS = {
    "A": ("ridge", "ridge_log"),
    "B": ("stream_median", "stream_median_guard5"),
    "C": ("median",),
    "D": ("tree", "forest"),
}
MODELS = ("median", *MODEL_GROUPS["B"], *MODEL_GROUPS["A"], *MODEL_GROUPS["D"])


def parse_date(series):
    months = dict(zip("Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split(),
                      [f"{i:02}" for i in range(1, 13)]))
    text = series.str.strip().str.replace(
        r"/([A-Za-z]{3})/", lambda m: f"/{months[m[1]]}/", regex=True)
    return pd.to_datetime(text, format="%d/%m/%y %H:%M", errors="raise")


def normalize_stream(series):
    return series.fillna("").astype(str).map(lambda value: " ".join(value.split()))


def system_count(value):
    if pd.isna(value):
        return np.nan
    names = {name.strip().casefold() for name in value.split(",") if name.strip()}
    return len(names) if names else np.nan


def add_early_features(rows):
    features = rows.assign(**{
        STREAM: normalize_stream(rows[STREAM]),
        LEAD: normalize_stream(rows[LEAD]),
        SYSTEM_COUNT: rows[SYSTEMS].map(system_count),
    })
    return features.assign(**{MISSING_SYSTEMS: features[SYSTEM_COUNT].isna().astype(int)})


def hours_group_keys(rows):
    band = pd.cut(rows[SYSTEM_COUNT], [0, 1, 3, np.inf], labels=["1", "2–3", "4+"])
    return pd.MultiIndex.from_arrays(
        [rows[STREAM], rows[LEAD], band.astype("string").fillna("unknown")])


def fit_group_median(train):
    """Keep only training medians and group sizes in the inference bundle."""
    groups = train["y_true"].groupby(hours_group_keys(train)).agg(["median", "size"])
    return {"median": float(train["y_true"].median()), "groups": groups}


def group_forecast_and_match(model, rows):
    median = model["median"]
    stats = model["groups"].reindex(hours_group_keys(rows))
    count = stats["size"].fillna(0).to_numpy()
    weight = count / (count + 10)
    forecast = median + weight * (stats["median"].fillna(median).to_numpy() - median)
    return forecast, count > 0


def forecast_group_median(model, rows):
    return group_forecast_and_match(model, rows)[0]


def forecast_hours(rows, group_model, mode):
    """Вернуть неокруглённые часы и причину выбора для каждой строки."""
    median = group_model["median"]
    if mode == "baseline":
        return np.full(len(rows), median), np.repeat("Общая медиана обучения", len(rows))
    if mode not in ("group-median", "hybrid"):
        raise ValueError(f"Неизвестный режим: {mode}.")
    features = add_early_features(rows)
    grouped, known = group_forecast_and_match(group_model, features)
    reason = np.where(known, "Сглаженная медиана группы", "Общая медиана: новая группа")
    if mode == "group-median":
        return grouped, reason

    missing = (features[STREAM].eq("") | features[LEAD].eq("") |
               features[SYSTEM_COUNT].isna()).to_numpy()
    large = features[SYSTEM_COUNT].ge(4).to_numpy()
    reason = np.where(large, "Общая медиана: 4 и более систем", reason)
    reason = np.where(missing, "Общая медиана: неполные входные данные", reason)
    return np.where(known & ~missing & ~large, grouped, median), reason


def load_history(path, *, include_early_context=False):
    raw = pd.read_excel(path, sheet_name="инициативы 2024-2026", dtype=str, engine="xlrd")
    raw.columns = raw.columns.str.strip()
    raw = raw.dropna(how="all").copy()
    raw[KEY] = raw[KEY].fillna("").str.strip()
    flag = raw["выборка для финала"].fillna("").str.strip().str.lower()
    if not raw[KEY].is_unique or raw[KEY].eq("").any() or not flag.isin(["", "да"]).all():
        raise ValueError("Проверить Key и флаг контрольной выборки.")
    history = raw.loc[flag.eq("")].copy()
    control_columns = [KEY, STREAM]
    if include_early_context:
        control_columns.extend([SYSTEMS, LEAD])
    control = raw.loc[flag.eq("да"), control_columns].copy()
    if (len(history), len(control)) != (893, 47):
        raise ValueError("Ожидается исходная выгрузка с 893 историческими и 47 контрольными строками.")
    history[STREAM] = normalize_stream(history[STREAM])
    history["start"] = parse_date(history["Дата взятия в работу"])
    history["finish"] = parse_date(history["Дата выкладки"])
    if not history["start"].le(history["finish"]).all():
        raise ValueError("Проверить даты истории.")
    for target, label in TARGETS.items():
        text = history[label].str.strip().str.replace(chr(160), "", regex=False)
        history[target] = pd.to_numeric(text.str.replace(",", ".", regex=False), errors="raise")
        observed = history[target].dropna()
        if not np.isfinite(observed).all() or observed.lt(0).any():
            raise ValueError(f"Недопустимые значения в столбце {label}.")
    return history, control


def make_splits(history, cutoff):
    split = np.select([history["finish"].lt(cutoff), history["start"].ge(cutoff)],
                      ["train", "validation"], default="diagnostic")
    rows = history[[KEY, STREAM, *TARGETS]].assign(split=split)
    parts = []
    for target in TARGETS:
        eligible = rows[target].gt(0) if target == "hours" else rows[target].ge(0)
        part = rows.loc[eligible, [KEY, STREAM, "split", target]]
        parts.append(part.rename(columns={target: "y_true"}).assign(target=target))
    return pd.concat(parts, ignore_index=True)


def fit_candidates(train):
    median = float(train["y_true"].median())
    groups = train.groupby(STREAM)["y_true"].agg(["median", "size"])
    group_medians = groups["median"]
    models = {
        "median": median,
        "stream_median": group_medians.to_dict(),
        "stream_median_guard5": group_medians[groups["size"].ge(5)].to_dict(),
    }
    known = train.loc[train[STREAM].ne("")]
    estimators = {
        "ridge": Ridge(alpha=1, solver="svd"),
        "ridge_log": Ridge(alpha=1, solver="svd"),
        "tree": DecisionTreeRegressor(max_depth=3, random_state=42),
        "forest": RandomForestRegressor(n_estimators=100, min_samples_leaf=5, random_state=42),
    }
    for name, estimator in estimators.items():
        pipeline = make_pipeline(OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                                 estimator)
        y = np.log1p(known["y_true"]) if name == "ridge_log" else known["y_true"]
        models[name] = pipeline.fit(known[[STREAM]], y)
    return {"models": models, "known": known[STREAM].unique().tolist(), "median": median}


def predict(bundle, streams, name):
    result = np.full(len(streams), bundle["median"])
    known = streams.isin(bundle["known"])
    model = bundle["models"][name]
    if name == "median":
        return result
    if name in MODEL_GROUPS["B"]:
        return streams.where(known).map(model).fillna(bundle["median"]).to_numpy(dtype=float)
    if known.any():
        values = model.predict(streams.loc[known].to_frame(name=STREAM))
        if name == "ridge_log":
            values = np.expm1(values)
        result[known.to_numpy()] = np.maximum(0, values)
    return result


def evaluate_predictions(actual, predictions):
    expected = actual.loc[actual["split"].ne("train"), JOIN + ["y_true"]]
    if predictions.duplicated(PRED[:-1]).any() or not np.isfinite(predictions["y_pred"]).all():
        raise ValueError("Повторы ключей или некорректные прогнозы.")
    rows = []
    for model, subset in predictions.groupby("model"):
        paired = expected.merge(subset, on=JOIN, how="outer", validate="one_to_one", indicator=True)
        if not paired["_merge"].eq("both").all():
            raise ValueError(f"У модели {model} отличается набор ключей.")
        for (target, split), part in paired.groupby(["target", "split"]):
            errors = part["y_pred"] - part["y_true"]
            absolute = errors.abs()
            rows.append([target, model, split, len(part), absolute.mean(), absolute.median(),
                         absolute.quantile(.9), errors.mean(), 100 * errors.lt(0).mean()])
    return pd.DataFrame(rows, columns=["target", "model", "split", "N", "MAE", "MedAE",
                                       "P90", "bias", "under_pct"])


def run_comparison(actual):
    bundles = {}
    predictions = []
    for target, group in actual.groupby("target", sort=False):
        model = fit_candidates(group.loc[group["split"].eq("train")])
        bundles[target] = model
        holdout = group.loc[group["split"].ne("train")]
        for name in MODELS:
            values = predict(model, holdout[STREAM], name)
            predictions.append(holdout[JOIN].assign(model=name, y_pred=values)[PRED])
    predictions = pd.concat(predictions, ignore_index=True)
    return bundles, predictions, evaluate_predictions(actual, predictions)


def forecast(rows, bundle, *, mode=DEFAULT_MODE, explain=False):
    if mode not in ALL_MODES:
        raise ValueError(f"Неизвестный режим: {mode}.")
    required = {KEY, STREAM}
    if mode == "group-median":
        required.update((SYSTEMS, LEAD))
    missing_columns = required - set(rows.columns)
    if missing_columns:
        raise ValueError(f"В файле отсутствуют столбцы: {', '.join(sorted(missing_columns))}.")
    keys = rows[KEY].fillna("").astype(str).str.strip()
    if rows.empty or keys.eq("").any() or not keys.is_unique:
        raise ValueError("Заполнить уникальные Key без повторов.")
    streams = normalize_stream(rows[STREAM])
    out = pd.DataFrame({KEY: keys})
    reason = np.repeat("Базовый прогноз по часам", len(rows))
    for target in TARGETS:
        if target == "hours" and (mode == "baseline" or (
                mode == "hybrid" and not {LEAD, SYSTEMS}.issubset(rows.columns))):
            # A minimal Key + stream input remains usable even with a legacy bundle.
            out[target] = bundle["models"]["hours"]["median"]
            if mode == "hybrid":
                reason = np.repeat("Общая медиана: неполные входные данные", len(rows))
        elif target == "hours":
            group_model = bundle.get("group_median_hours")
            if group_model is None:
                raise ValueError(f"Для режима {mode} пересобрать файл модели командой build.")
            out[target], reason = forecast_hours(rows, group_model, mode)
        else:
            out[target] = predict(bundle["models"][target], streams, bundle["selected"][target])
    if explain:
        if mode == "baseline":
            reason = np.repeat("Общая медиана обучения", len(rows))
        out[REASON] = reason
    out["Размер"] = pd.Series(sizes(out["hours"]), index=out.index).replace("extreme L", "Extreme L")
    extreme = out["Размер"].eq("Extreme L")
    out["Плановый срок"] = out["days"].map(lambda days: f"{days:.1f} дн.").mask(
        extreme, "Требует отдельной оценки")
    out["days"] = out["days"].mask(extreme)
    out[["hours", "days"]] = out[["hours", "days"]].round(2)
    return out.rename(columns={"hours": "Трудозатраты, ч", "days": "Длительность, дни"})


def save_csv(frame, path):
    frame.to_csv(path, encoding="utf-8-sig", index=False)


def run_batch(model, input_path, output_path, *, mode=DEFAULT_MODE, explain=False):
    """Forecast a new list using the saved model without retraining."""
    if input_path.resolve() == output_path.resolve():
        raise ValueError("Указать отдельный путь для прогноза, чтобы сохранить исходный файл.")
    input_type, output_type = input_path.suffix.lower(), output_path.suffix.lower()
    if output_type not in {".csv", ".xlsx"}:
        raise ValueError("Для выгрузки указать .csv или .xlsx.")
    if input_type == ".csv":
        rows = pd.read_csv(input_path, dtype=str, encoding="utf-8-sig", keep_default_na=False)
    elif input_type in {".xls", ".xlsx"}:
        engine = "xlrd" if input_type == ".xls" else "openpyxl"
        rows = pd.read_excel(input_path, dtype=str, engine=engine, keep_default_na=False)
    else:
        raise ValueError("Список инициатив должен быть в .csv, .xls или .xlsx.")
    rows.columns = rows.columns.str.strip()
    if rows.columns.duplicated().any():
        raise ValueError("В списке инициатив повторяются названия столбцов.")
    result = forecast(rows, model, mode=mode, explain=explain)
    if output_type == ".csv":
        save_csv(result, output_path)
    else:
        result.to_excel(output_path, index=False)


def evaluate_default(actual, history, metrics, day_model, period):
    """Fit the hybrid only on completed work and score validation and carryovers separately."""
    hours = actual.loc[actual["target"].eq("hours")].merge(
        history[[KEY, LEAD, SYSTEMS]], on=KEY, validate="one_to_one")
    model = fit_group_median(add_early_features(hours.loc[hours["split"].eq("train")]))
    rows = hours.loc[hours["split"].ne("train")]
    estimate, _ = forecast_hours(rows, model, DEFAULT_MODE)
    predictions = rows[JOIN].assign(model=DEFAULT_MODE, y_pred=estimate)[PRED]
    scores = evaluate_predictions(hours, predictions)
    days = metrics.loc[metrics["target"].eq("days") & metrics["model"].eq(day_model)]
    return model, pd.concat([scores, days], ignore_index=True).assign(period=period)


def build(path, output):
    history, control = load_history(path, include_early_context=True)
    actual = make_splits(history, MAIN)
    counts = pd.crosstab(actual["target"], actual["split"]).loc[
        ["hours", "days"], ["train", "validation", "diagnostic"]]
    assert counts.values.tolist() == [[587, 155, 78], [629, 179, 85]]
    assert not actual.duplicated([KEY, "target"]).any()
    assert set(actual[KEY]).isdisjoint(control[KEY])
    bundles, predictions, metrics = run_comparison(actual)
    validation = metrics.loc[metrics["split"].eq("validation")]
    stream_best = validation.loc[validation.groupby("target")["MAE"].idxmin()].set_index("target")["model"].to_dict()
    # Hybrid was chosen in the separate comparison of four hours modes.
    selected = {"hours": DEFAULT_MODE, "days": stream_best["days"]}

    # Дополнительная проверка внутри основного train. Выбор кандидата делается по основной валидации.
    early_actual = make_splits(history.loc[history["finish"].lt(MAIN)], EARLY)
    _, _, early_metrics = run_comparison(early_actual)

    size_truth = history.set_index(KEY)["Размер итоговый"].str.strip().str.lower()
    size_truth = size_truth.replace("extremel", "extreme l")
    size_rows = predictions.loc[predictions["target"].eq("hours") &
                                predictions["split"].eq("validation")].copy()
    size_rows["actual_size"] = size_rows[KEY].map(size_truth)
    size_rows["predicted_size"] = sizes(size_rows["y_pred"])
    size_rows = size_rows.loc[size_rows["actual_size"].isin(["xs", "s", "m", "l", "xl", "extreme l"])]
    size_metrics = []
    for name, part in size_rows.groupby("model"):
        correct = part["actual_size"].eq(part["predicted_size"].str.lower())
        size_metrics.append([name, len(part), int(correct.sum()), float(100 * correct.mean()),
                             int(part["actual_size"].eq("extreme l").sum()),
                             int(part["predicted_size"].eq("extreme L").sum())])
    output.mkdir(parents=True, exist_ok=True)
    save_csv(actual[[KEY, "target", "split"]], output / "splits.csv")
    for participant, names in MODEL_GROUPS.items():
        save_csv(predictions.loc[predictions["model"].isin(names)],
                 output / f"predictions_{participant}.csv")
    save_csv(metrics, output / "metrics.csv")
    save_csv(early_metrics, output / "metrics_early.csv")
    save_csv(pd.DataFrame(size_metrics, columns=["model", "N", "correct", "accuracy_pct",
                                                "actual_extreme", "predicted_extreme"]),
             output / "size_metrics.csv")

    group_model, main_scores = evaluate_default(actual, history, metrics, selected["days"], "main")
    _, early_scores = evaluate_default(early_actual, history, early_metrics, selected["days"], "early")
    default_scores = pd.concat([early_scores, main_scores], ignore_index=True)
    save_csv(default_scores, output / "selected_metrics.csv")
    bundle = {"models": bundles, "selected": selected, "sklearn": sklearn.__version__,
              "group_median_hours": group_model, "default_mode": DEFAULT_MODE}
    joblib.dump(bundle, output / "models.joblib", compress=3)
    release = forecast(control, bundle)
    assert len(release) == 47 and release[KEY].tolist() == control[KEY].tolist()
    save_csv(release, output / "control_predictions.csv")
    baseline = forecast(control, bundle, mode="baseline")
    save_csv(baseline, output / "control_predictions_baseline.csv")
    explained = forecast(control, bundle, explain=True)
    save_csv(explained, output / "control_hybrid_explained.csv")
    group_release = forecast(control, bundle, mode="group-median")
    save_csv(group_release, output / "control_predictions_group_median.csv")
    paired = baseline.merge(release, on=KEY, suffixes=(" (база)", " (гибрид)"), validate="one_to_one")
    paired["Разница часов"] = (paired["Трудозатраты, ч (гибрид)"] - paired["Трудозатраты, ч (база)"]).round(2)
    paired["Размер изменился"] = paired["Размер (гибрид)"].ne(paired["Размер (база)"])
    save_csv(paired, output / "control_comparison.csv")
    demo = pd.DataFrame({KEY: ["DEMO-01", "DEMO-02", "DEMO-03"],
                         STREAM: ["WMS", "WMS", "Новый стрим"], LEAD: ["WMS", "WMS", ""],
                         SYSTEMS: ["A", "A, B, C, D", ""]})
    demo.to_excel(output / "demo_input.xlsx", index=False)
    forecast(demo, bundle).to_excel(output / "demo_output.xlsx", index=False)
    metadata = {"cutoff": str(MAIN), "early_cutoff": str(EARLY),
                "xls_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "selected": selected, "default_mode": DEFAULT_MODE, "stream_only_best": stream_best,
                "available_modes": list(FORECAST_MODES),
                "control_count": len(release), "sklearn": sklearn.__version__}
    metadata["inference_features"] = [STREAM, LEAD, SYSTEM_COUNT]
    metadata["documents_used"] = False
    (output / "run.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    print(validation.pivot(index="model", columns="target", values="MAE").round(3).to_string())
    print("Основной режим. Ошибки на новых инициативах")
    print(default_scores.loc[default_scores.split.eq("validation"),
                             ["period", "target", "model", "N", "MAE"]].round(3).to_string(index=False))
    print(f"Выбрано {selected}. Контрольных прогнозов {len(release)}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    assembly = commands.add_parser("build")
    assembly.add_argument("xls", type=Path)
    assembly.add_argument("output", type=Path)
    one = commands.add_parser("one")
    one.add_argument("model", type=Path)
    one.add_argument("key")
    one.add_argument("stream")
    one.add_argument("--lead-team")
    one.add_argument("--systems")
    batch = commands.add_parser("batch")
    batch.add_argument("model", type=Path)
    batch.add_argument("input", type=Path)
    batch.add_argument("output", type=Path)
    for command in (one, batch):
        command.add_argument("--mode", choices=ALL_MODES, default=DEFAULT_MODE,
                             help="По умолчанию hybrid. Без команды или систем берём общую медиану.")
        command.add_argument("--explain", action="store_true", help="Показать причину оценки часов.")
    args = parser.parse_args()
    if args.command == "build":
        build(args.xls, args.output)
        return
    model = joblib.load(args.model)
    if args.command == "one":
        rows = pd.DataFrame({KEY: [args.key], STREAM: [args.stream]})
        if args.mode != "baseline":
            if args.mode == "group-median" and (args.lead_team is None or args.systems is None):
                one.error(f"Для {args.mode} указать --lead-team и --systems.")
            rows[LEAD], rows[SYSTEMS] = args.lead_team, args.systems
        print(forecast(rows, model, mode=args.mode, explain=args.explain).to_string(index=False))
    else:
        run_batch(model, args.input, args.output, mode=args.mode, explain=args.explain)


if __name__ == "__main__":
    main()
