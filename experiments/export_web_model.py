"""Экспорт параметров прогноза для прежней версии браузерного калькулятора.

Исходные строки, документы, контрольные записи и приватная разметка исключены.
Риск рассчитывается для конечного множества категориальных входов.
"""

import _paths  # Подключаем общие модули модели.
import json
from datetime import date
from itertools import product
from pathlib import Path

from demo.server import Estimator, QUESTIONS, RISK_KEYS, SCORES


def export():
    estimator = Estimator()
    baseline = estimator.bundle["baseline"]
    scaler = estimator.bundle["correction"].named_steps["standardscaler"]
    correction = estimator.bundle["correction"].named_steps["ridge"]
    ridge = baseline["day_ridge_log"].named_steps["ridge"]
    encoder = baseline["day_ridge_log"].named_steps["onehotencoder"]
    directions = sorted(set(baseline["hours_by_stream"]) | set(baseline["day_known"]))
    day_coefficients = dict(zip(encoder.categories_[0], ridge.coef_))
    model = {
        "version": "final-direction-2026-12-20",
        "directions": directions,
        "hours": {key: float(value) for key, value in baseline["hours_by_stream"].items()},
        "hour_median": float(baseline["hour_median"]),
        "prior": baseline["prior"],
        "days": {key: float(day_coefficients[key]) for key in baseline["day_known"]},
        "day_intercept": float(ridge.intercept_),
        "day_median": float(baseline["day_median"]),
        "correction": {"mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist(),
                       "coef": correction.coef_.tolist(), "intercept": float(correction.intercept_)},
        "questions": QUESTIONS,
        "risk_keys": list(RISK_KEYS),
        "risk_thresholds": [float(estimator.risk_reference[k]["threshold"]) for k in RISK_KEYS],
        "risk": [],
    }
    # Для неизвестного направления используем специальное синтетическое имя.
    fallback = "__unseen_direction__"
    assert fallback not in directions
    cases = [None, *product(range(3), repeat=len(SCORES))]
    reference = []
    for direction in [*directions, fallback]:
        group = []
        for scores in cases:
            payload = {"stream": direction, "mode": "basic"}
            if scores is not None:
                payload.update(mode="extended", confirmed=True, context="new",
                               assessment_date=date.today().isoformat(), scores=dict(zip(SCORES, scores)))
            result = estimator.calculate(payload)
            assert result["applied"] == (scores is not None)
            risk = result["risk"]
            priority = risk["priority"]
            guard = risk["guard"]
            group.append([*[priority[k]["score"] for k in RISK_KEYS],
                          guard["applied"], guard["old_score"]])
            reference.append({"direction": direction, "scores": scores,
                              "hours": result["hours"], "days": result["days"], "size": result["size"],
                              "base_hours": result["base_hours"], "delta": result["delta"],
                              "review": [priority[k]["review"] for k in RISK_KEYS],
                              "risk_scores": [priority[k]["score"] for k in RISK_KEYS]})
        model["risk"].append(group)
    output = Path(__file__).resolve().parents[1] / "docs" / "model.js"
    output.write_text("// Параметры обученной модели. Исходные наблюдения исключены.\n"
                      "const PETROVICH_MODEL = " + json.dumps(model, ensure_ascii=False,
                      sort_keys=True, separators=(",", ":"), allow_nan=False) + ";\n"
                      "if (typeof module !== 'undefined') module.exports = PETROVICH_MODEL;\n", encoding="utf-8")
    return reference


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, help="Optional local verification data; do not commit")
    args = parser.parse_args()
    reference = export()
    if args.reference:
        args.reference.write_text(json.dumps(reference, ensure_ascii=False), encoding="utf-8")
    print(f"Exported and checked {len(reference)} possible input states.")
