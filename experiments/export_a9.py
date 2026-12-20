"""Подготовить прогнозы A9 для локального сравнения по периодам."""

import _paths  # Подключаем общие модули модели.

import argparse
import json
from pathlib import Path

import pandas as pd

from merge_predictions import COLUMNS, build_facts, merge_predictions, score
from team_assembly import (EARLY, FORECAST_MODES, KEY, LEAD, MAIN, SYSTEMS,
                           add_early_features, fit_group_median, forecast_hours,
                           load_history, make_splits, save_csv)


def export_predictions(xls, output):
    history, control = load_history(xls)
    periods = [("main", MAIN, history), ("early", EARLY, history[history.finish.lt(MAIN)])]
    parts = []
    for period, cutoff, source in periods:
        actual = make_splits(source, cutoff)
        hours = actual.loc[actual.target.eq("hours")].merge(
            source[[KEY, LEAD, SYSTEMS]], on=KEY, validate="one_to_one")
        train = hours.loc[hours.split.eq("train")]
        heldout = hours.loc[hours.split.ne("train")]
        params = fit_group_median(add_early_features(train))
        for mode in FORECAST_MODES:
            values, reasons = forecast_hours(heldout, params, mode)
            parts.append(heldout.assign(period=period, model=f"a9_{mode}", y_pred=values,
                                        reason=reasons)[[*COLUMNS, "reason"]])

    predictions = pd.concat(parts, ignore_index=True)
    paired = merge_predictions(predictions.assign(source="A9"), build_facts(history, {}),
                               set(control[KEY]))
    metrics = score(paired, history)
    source_config = {"sources": [{"path": "predictions_A_stage3.csv", "groups": [{
        "period": ["early", "main"], "target": ["hours"],
        "model": [f"a9_{mode}" for mode in FORECAST_MODES],
        "split": ["validation", "diagnostic"],
    }]}]}
    output.mkdir(parents=True, exist_ok=False)
    save_csv(predictions[COLUMNS], output / "predictions_A_stage3.csv")
    save_csv(predictions[[*COLUMNS, "reason"]], output / "A9_reasons.csv")
    save_csv(metrics, output / "A9_metrics.csv")
    (output / "prediction_sources_A9.json").write_text(
        json.dumps(source_config, ensure_ascii=False, indent=2), encoding="utf-8")
    return len(predictions)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("xls", type=Path)
    parser.add_argument("output", type=Path, help="Новая папка для результатов.")
    args = parser.parse_args()
    print(f"Выгружено прогнозов A9: {export_predictions(args.xls, args.output)}.")
