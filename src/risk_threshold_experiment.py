"""Выбор порогов риска по предыдущим временным прогнозам без контрольных фактов."""
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from study import EARLY, MAIN, KEY, STREAM, load_history, prepare, subsets, eligible, save
from gpt_semantic_eval import SCORES
from risk_classifier import THRESHOLDS, rates_fit, rates_predict, fit_scored_logistic, select_budget
from survival_risk import risk_fit
from selected_risk_model import predict_risk


QUANTILES = np.arange(.05, 1.0, .05).round(2)
ABSOLUTE = np.r_[np.arange(.01, .10, .01), np.arange(.10, 1.01, .05)].round(2)
POLICIES = ("precision_f05", "balanced_f1", "recall50", "fpr10", "fpr20", "fpr30")


def fit_bundle(data, cut):
    past = data[data.finish.lt(cut)]
    survival, models = {}, {}
    for name, (target, bound, _) in THRESHOLDS.items():
        train = eligible(past, target)
        if target == "days":
            rare = risk_fit(data, cut, bound - .5)
            survival[name] = {"survival_pooled40": rare}
            if bound == 180:
                broad = rates_fit(train, 90, cut)
                survival[name].update(broader_completed_risk=broad,
                    rank_reference_rare=rates_predict(rare, train),
                    rank_reference_broad=rates_predict(broad, train))
        else:
            model = rates_fit(train, bound, cut)
            labeled = train[train[SCORES].notna().all(axis=1)]
            models[name] = {"base_models": {"stream_prior40": model},
                            "gpt_logistic": fit_scored_logistic(labeled, bound) if bound == 80 else None}
    return {"models": models, "survival": survival}


def candidates():
    return [("quantile", float(q)) for q in QUANTILES] + [("absolute", float(q)) for q in ABSOLUTE]


def cutoff(spec, reference):
    kind, value = spec
    return float(np.quantile(reference, value, method="higher")) if kind == "quantile" else value


def counts(y, flag):
    y, flag = np.asarray(y, bool), np.asarray(flag, bool)
    tp, fp, fn = int((y & flag).sum()), int((~y & flag).sum()), int((y & ~flag).sum())
    p = tp / (tp + fp) if tp + fp else 0.
    r = tp / (tp + fn) if tp + fn else 0.
    return dict(N=len(y), positive=int(y.sum()), flags=tp+fp, tp=tp, fp=fp, fn=fn,
                precision=p, recall=r, fpr=fp/(len(y)-y.sum()) if (~y).any() else 0.,
                f05=1.25*p*r/(.25*p+r) if p+r else 0.,
                f1=2*p*r/(p+r) if p+r else 0.)


def known_labels(rows, target, bound, asof):
    # Для дней используем заявки, для которых на дату оценки наблюдаем факт превышения порога,
    # в том числе незавершённые. Для часов берём завершённые работы с положительными часами.
    if target == "days":
        horizon = pd.Timedelta(days=bound-.5)
        rows = rows[rows.start.le(asof-horizon)].copy()
        completed = rows.finish.lt(asof)
        rows = rows[~completed | rows.days.ge(0)].copy()
        y = np.where(rows.finish.lt(asof), rows.days.ge(bound), True)
    else:
        rows = rows[rows.finish.lt(asof) & rows.hours.gt(0)].copy()
        y = rows.hours.ge(bound).to_numpy()
    return rows, np.asarray(y, bool)


def fit_references(data, cut, bundle):
    past = data[data.finish.lt(cut)]
    return {name: predict_risk(bundle, eligible(past, target))[name]
            for name, (target, _, _) in THRESHOLDS.items()}


def choose(frame, policy):
    useful = frame[frame.tp.gt(0)].copy()
    if useful.empty:
        return None
    if policy.startswith("fpr"):
        feasible = useful[useful.fpr.le(int(policy[3:])/100)]
        if feasible.empty:
            return None
        return feasible.sort_values(["recall", "fp", "precision", "value"], ascending=[False, True, False, False]).iloc[0]
    if policy == "recall50":
        feasible = useful[useful.recall.ge(.5)]
        if feasible.empty:
            return None
        return feasible.sort_values(["fp", "recall", "precision", "value"], ascending=[True, False, False, False]).iloc[0]
    metric = "f05" if policy == "precision_f05" else "f1"
    return useful.sort_values([metric, "fp", "recall", "value"], ascending=[False, True, False, False]).iloc[0]


def run(xls, labels_path, out, saved_model):
    history, control = load_history(xls, include_early_context=True)
    labels = pd.read_csv(labels_path).fillna({"excluded_reason": ""})
    labels = labels[labels.excluded_reason.eq("")]
    assert len(labels) == 173 and labels.Key.is_unique
    data = prepare(history).merge(labels[[KEY, *SCORES]], on=KEY, how="left", validate="one_to_one")
    data["verified_early_concept"] = data[SCORES].notna().all(axis=1)
    out.mkdir(parents=True, exist_ok=True)
    calibration, results, picks, diagnostic, control_policies = [], [], [], [], []
    for period, asof, cap in [("early", EARLY, MAIN), ("main", MAIN, None)]:
        # Строим прогнозы по непересекающимся историческим кварталам и обучаемся
        # на каждой границе с использованием только известных на этот момент исходов.
        folds = []
        for cut in pd.date_range("2024-04-01", asof, freq="QS"):
            if cut >= asof or data.finish.lt(cut).sum() < 50:
                continue
            end = min(cut + pd.DateOffset(months=3), asof)
            model = fit_bundle(data, cut)
            refs = fit_references(data, cut, model)
            cohort = data[data.start.ge(cut) & data.start.lt(end)]
            for name, (target, bound, _) in THRESHOLDS.items():
                rows, y = known_labels(cohort, target, bound, asof)
                if len(rows):
                    score = predict_risk(model, rows)[name]
                    folds.append((name, cut, rows.Key.to_numpy(), y, score, refs[name]))
                    diagnostic.append(dict(period=period, indicator=name, fold=str(cut), N=len(y), positive=int(y.sum())))
        model = fit_bundle(data, asof)
        refs = fit_references(data, asof, model)
        _, val = subsets(data, asof, cap, None)
        for idx, (name, (target, bound, _)) in enumerate(THRESHOLDS.items()):
            parts = [f for f in folds if f[0] == name]
            keys = np.concatenate([f[2] for f in parts]); y_cal = np.concatenate([f[3] for f in parts])
            assert len(set(keys)) == len(keys) and not set(keys).intersection(val.Key)
            val_rows = eligible(val, target)
            y_val = val_rows.y_true.ge(bound).to_numpy()
            scores = predict_risk(model, val_rows)[name]
            # Сравниваем одинаковые оценки и ключи при прежней очереди 40%.
            flag, t = select_budget(scores, .4, 20261222 + (100 if period=="main" else 0) + idx)
            results.append(dict(period=period, indicator=name, policy="budget40", threshold=t, **counts(y_val, flag)))
            # Прежняя политика включала все равные оценки на уровне 60-го перцентиля.
            t = float(np.sort(refs[name])[-int(np.ceil(.4*len(refs[name])) )])
            results.append(dict(period=period, indicator=name, policy="old_single", threshold=t, **counts(y_val, scores>=t)))
            grid = []
            for spec in candidates():
                flag_cal = np.concatenate([f[4]>=cutoff(spec, f[5]) for f in parts])
                record = dict(period=period, indicator=name, kind=spec[0], value=spec[1], **counts(y_cal,flag_cal))
                grid.append(record)
            frame = pd.DataFrame(grid); calibration.extend(grid)
            for policy in POLICIES:
                pick = choose(frame, policy)
                if pick is None:
                    continue
                spec = (pick.kind, float(pick.value)); t = cutoff(spec, refs[name])
                picks.append(dict(period=period, indicator=name, policy=policy, **{k:pick[k] for k in ("kind","value","N","positive","flags","tp","fp","fn","precision","recall","fpr")}, threshold=t))
                results.append(dict(period=period, indicator=name, policy=policy, threshold=t, **counts(y_val,scores>=t)))
                if period == "main":
                    public_scores = predict_risk(model, control)[name]
                    for key, score in zip(control.Key, public_scores):
                        control_policies.append(dict(Key=key, indicator=name, policy=policy, score=score, threshold=t, review=score>=t))
        if period == "main":
            old = joblib.load(saved_model)
            for name in THRESHOLDS:
                np.testing.assert_allclose(predict_risk(model, control)[name],predict_risk(old,control)[name],atol=1e-12)
    save(calibration,out/"calibration_grid.csv"); save(results,out/"historical_comparison.csv")
    save(picks,out/"selected_thresholds.csv"); save(diagnostic,out/"calibration_folds.csv")
    save(control_policies,out/"control_threshold_scenarios_private.csv")
    print(pd.DataFrame(results)[["period","indicator","policy","threshold","positive","flags","tp","fp","fn","precision","recall"]].round(3).to_string(index=False))
    print("\nPrior calibration selections:")
    print(pd.DataFrame(picks)[["period","indicator","policy","kind","value","N","positive","tp","fp","recall"]].round(3).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("xls", "labels", "out", "saved_model"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    run(args.xls, args.labels, args.out, args.saved_model)
