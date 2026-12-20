"""Проверить и объединить локальные прогнозы по периодам и инициативам."""

import _paths  # Подключаем общие модули модели.

import argparse
from itertools import product
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from core import sizes
from team_assembly import EARLY, KEY, MAIN, load_history, make_splits, save_csv

GROUP = ["period", "target", "model", "split"]
FACT_KEY = ["period", KEY, "target", "split"]
ROW_KEY = [*GROUP, KEY]
COLUMNS = ["period", KEY, "target", "model", "split", "y_pred"]
CLASSES = ["xs", "s", "m", "l", "xl", "extreme l"]


def build_facts(history, windows):
    """Использовать то же правило обучения и диагностики, что и командная сборка."""
    periods = {"main": {"cutoff": MAIN},
               "early": {"cutoff": EARLY, "completed_before": MAIN}}
    if periods.keys() & windows.keys():
        raise ValueError("main и early уже определены командной методикой.")
    periods.update(windows)
    parts = []
    for period, window in periods.items():
        cutoff = pd.Timestamp(window["cutoff"])
        source = history
        if "completed_before" in window:
            source = source.loc[source.finish.lt(pd.Timestamp(window["completed_before"]))]
        actual = make_splits(source, cutoff)
        actual = actual.loc[actual.split.ne("train")].copy()
        if "start_days" in window:
            horizon = window["start_days"]
            if not isinstance(horizon, int) or isinstance(horizon, bool) or horizon <= 0:
                raise ValueError(f"{period}: start_days должно быть положительным целым.")
            start = actual[KEY].map(source.set_index(KEY).start)
            actual = actual.loc[actual.split.ne("validation") |
                                start.lt(cutoff + pd.Timedelta(days=horizon))]
        parts.append(actual.assign(period=period))
    return pd.concat(parts, ignore_index=True)[[*FACT_KEY, "y_true"]]


def read_source(spec, root):
    path = (root / spec["path"]).resolve()
    frame = pd.read_csv(path, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    frame = frame.rename(columns=spec.get("rename", {}))
    if not frame.columns.is_unique:
        raise ValueError(f"{path.name}: повтор столбца после переименования.")
    for col, value in spec.get("defaults", {}).items():
        if col not in ("period", "target", "split"):
            raise ValueError(f"{path.name}: для {col} нельзя задать значение по умолчанию.")
        if col not in frame:
            frame[col] = value
        elif not frame[col].str.strip().eq(value).all():
            raise ValueError(f"{path.name}: {col} конфликтует со значением {value}.")
    missing = set(COLUMNS) - set(frame)
    if missing:
        raise ValueError(f"{path.name}: отсутствуют столбцы {sorted(missing)}.")
    frame = frame[COLUMNS].apply(lambda col: col.str.strip())
    if frame.empty or frame.eq("").any().any():
        raise ValueError(f"{path.name}: пустой файл или пустое обязательное значение.")
    forecast = pd.to_numeric(frame.y_pred.str.replace(",", ".", regex=False), errors="coerce")
    invalid = ~np.isfinite(forecast) | forecast.lt(0)
    if invalid.any():
        raise ValueError(f"{path.name}: некорректный y_pred у {frame.loc[invalid, KEY].head().tolist()}.")
    frame["y_pred"] = forecast
    expected = set()
    for scope in spec["groups"]:
        if any(not isinstance(scope[col], list) or not scope[col] for col in GROUP):
            raise ValueError(f"{path.name}: для каждой оси группы нужен непустой список.")
        expected.update(product(*(scope[col] for col in GROUP)))
    got = set(frame[GROUP].itertuples(index=False, name=None))
    if got != expected:
        raise ValueError(f"{path.name}: отсутствуют группы {sorted(expected - got)}. "
                         f"Лишние группы {sorted(got - expected)}.")
    if spec.get("model_prefix"):
        frame["model"] = spec["model_prefix"] + frame["model"]
    return frame.assign(source=spec["path"])


def merge_predictions(predictions, facts, control_keys):
    leaked = predictions.loc[predictions[KEY].isin(control_keys), KEY].unique()
    if len(leaked):
        raise ValueError(f"Контрольные Key в прогнозах для оценки: {leaked[:5].tolist()}.")
    duplicated = predictions.loc[predictions.duplicated(ROW_KEY, keep=False), ROW_KEY + ["source"]]
    if not duplicated.empty:
        raise ValueError(f"Повтор period/target/model/split/Key: {duplicated.head().to_dict('records')}.")
    by_cohort = {(p, t, s): set(rows[KEY])
                 for (p, t, s), rows in facts.groupby(["period", "target", "split"])}
    problems = []
    for (period, target, model, split), part in predictions.groupby(GROUP):
        expected = by_cohort.get((period, target, split), set())
        got = set(part[KEY])
        missing, extra = expected - got, got - expected
        if missing or extra:
            problems.append(f"{period}/{target}/{model}/{split}: "
                            f"пропущено {len(missing)} {sorted(missing)[:4]}, "
                            f"лишних {len(extra)} {sorted(extra)[:4]}")
    if problems:
        raise ValueError("Наборы Key не совпали с разбиением:\n" + "\n".join(problems))
    return predictions.merge(facts, on=FACT_KEY, validate="many_to_one").sort_values(ROW_KEY)


def score(paired, history):
    recorded = history.set_index(KEY)["Размер итоговый"].str.strip().str.lower()
    recorded = recorded.replace("extremel", "extreme l")
    class_index = {name: index for index, name in enumerate(CLASSES)}
    records = []
    for group, part in paired.groupby(GROUP):
        error = part.y_pred - part.y_true
        absolute = error.abs()
        record = dict(zip(GROUP, group), N=len(part), MAE=absolute.mean(),
                      MedAE=absolute.median(), P90=absolute.quantile(.9), bias=error.mean(),
                      under_pct=100 * error.lt(0).mean())
        if group[1] == "hours":
            actual_class = part[KEY].map(recorded).map(class_index)
            predicted_class = pd.Series(sizes(part.y_pred.to_numpy()), index=part.index)
            difference = actual_class - predicted_class.str.lower().map(class_index)
            n_size = difference.notna().sum()
            large = part.y_true.ge(160)
            record.update(N_size=n_size, size_correct=difference.eq(0).sum(),
                          size_accuracy_pct=100 * difference.eq(0).sum() / n_size if n_size else np.nan,
                          size_under_2plus=difference.ge(2).sum(), N_hours_ge_160=large.sum(),
                          MAE_hours_ge_160=absolute[large].mean())
        records.append(record)
    return pd.DataFrame(records)


def run(xls, manifest, output):
    if output.exists():
        raise FileExistsError(f"Выбрать новую папку результата: {output}")
    config = json.loads(manifest.read_text(encoding="utf-8-sig"))
    if not config["sources"]:
        raise ValueError("В списке источников нет файлов.")
    history, control = load_history(xls)
    facts = build_facts(history, config.get("windows", {}))
    predictions = pd.concat([read_source(spec, manifest.parent) for spec in config["sources"]],
                            ignore_index=True)
    paired = merge_predictions(predictions, facts, set(control[KEY]))
    metrics = score(paired, history)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        ready = Path(temp) / "ready"
        ready.mkdir()
        save_csv(paired, ready / "predictions_merged.csv")
        save_csv(metrics, ready / "metrics_by_period.csv")
        save_csv(facts[FACT_KEY].sort_values(FACT_KEY), ready / "expected_keys.csv")
        ready.rename(output)
    return len(paired), len(metrics)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("xls", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    try:
        n_rows, n_groups = run(args.xls, args.manifest, args.output)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(2, f"Сборка остановлена. {error}\n")
    print(f"Проверено {n_rows} прогнозов в {n_groups} группах. Результат: {args.output}")


if __name__ == "__main__":
    main()
