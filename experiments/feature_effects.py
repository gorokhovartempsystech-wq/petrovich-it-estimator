"""Сравнение числа информационных систем с их фактическим составом."""

import _paths  # Подключаем общие модули модели.

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from core import sizes
from hours_experiment import summarize
from team_assembly import (EARLY, KEY, LEAD, MAIN, MISSING_SYSTEMS, STREAM, SYSTEMS, SYSTEM_COUNT,
                           add_early_features, load_history, make_splits, normalize_stream, save_csv)


def system_tokens(value):
    if pd.isna(value):
        return set()
    return {entry.strip().casefold() for entry in value.split(",") if entry.strip()}


def composition_features(rows, names):
    tokens = rows[SYSTEMS].map(system_tokens)
    columns = {f"system_{i}": tokens.map(lambda items: int(name in items))
               for i, name in enumerate(names)}
    return rows.assign(**columns, other_system_count=tokens.map(lambda items: len(items - set(names))))


def compare_ridge(train, val):
    known_train = train.loc[train[STREAM].ne("")]
    known = val[STREAM].isin(known_train[STREAM])
    frequency = Counter(name for tokens in known_train[SYSTEMS].map(system_tokens) for name in tokens)
    vocab = sorted(name for name, count in frequency.items() if count >= 10)
    predictors = {}
    for model, rows_train, rows_val, extra in [
        ("ridge_counts", known_train, val, []),
        ("ridge_system_names", composition_features(known_train, vocab),
         composition_features(val, vocab), [f"system_{i}" for i in range(len(vocab))] + ["other_system_count"]),
    ]:
        shape = [
            ("category", OneHotEncoder(handle_unknown="ignore", sparse_output=False), [STREAM, LEAD]),
            ("system_count", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()),
             [SYSTEM_COUNT]),
            ("indicators", "passthrough", [MISSING_SYSTEMS, *extra]),
        ]
        ridge = make_pipeline(ColumnTransformer(shape), Ridge(alpha=1, solver="svd"))
        ridge.fit(rows_train, np.log1p(known_train.y_true))
        forecast = np.full(len(val), float(train.y_true.median()))
        if known.any():
            forecast[known.to_numpy()] = np.maximum(0, np.expm1(ridge.predict(rows_val.loc[known])))
        predictors[model] = forecast
    predictors["median"] = np.full(len(val), float(train.y_true.median()))
    return predictors, len(vocab)


def run(path, out):
    history, control = load_history(path)
    history = add_early_features(history)
    history["historical_size"] = normalize_stream(history["Размер итоговый"]).str.lower()
    history["historical_size"] = history["historical_size"].replace("extremel", "extreme l")
    fields = [KEY, LEAD, SYSTEMS, SYSTEM_COUNT, MISSING_SYSTEMS, "historical_size"]
    periods = [("main", MAIN, history), ("early", EARLY, history.loc[history["finish"].lt(MAIN)])]
    metrics, predictions = [], []
    for period, cutoff, source in periods:
        actual = make_splits(source, cutoff).merge(source[fields], on=KEY, validate="many_to_one")
        assert set(actual[KEY]).isdisjoint(control[KEY])
        for target, part in actual.groupby("target", sort=False):
            train = part.loc[part["split"].eq("train")]
            validation = part.loc[part["split"].eq("validation")]
            facts = validation.y_true.to_numpy()
            forecasts, vocab_size = compare_ridge(train, validation)
            for name, values in forecasts.items():
                assert np.isfinite(values).all() and len(values) == len(validation)
                result = {"period": period, "target": target, "model": name, "N": len(values),
                          "MAE": np.abs(values - facts).mean(), "vocab_size_train": vocab_size}
                if target == "hours":
                    size_by_hours = np.char.lower(sizes(facts).astype(str))
                    result.update(summarize(facts, values, size_by_hours, validation.historical_size,
                                            float(train.y_true.quantile(.9))))
                metrics.append(result)
                predictions.append(validation[[KEY, "target"]].assign(
                    period=period, model=name, fact=facts, prediction=values))
    summary = pd.DataFrame(metrics)
    out.mkdir(parents=True, exist_ok=True)
    save_csv(summary, out / "metrics.csv")
    save_csv(pd.concat(predictions, ignore_index=True), out / "predictions.csv")
    cols = ["period", "target", "model", "N", "MAE", "size_correct", "vocab_size_train"]
    print(summary[cols].round(3).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("xls", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.xls, args.output)
