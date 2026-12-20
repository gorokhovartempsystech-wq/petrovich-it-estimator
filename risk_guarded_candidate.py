"""Conservative 90-day risk correction and strictly separated control scenario."""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.special import expit, logit

from study import EARLY, MAIN, KEY, STREAM, load_history, prepare, subsets, eligible, save
from gpt_semantic_eval import SCORES
from risk_complexity_experiment import fit_pair, pair_delta, combine
from risk_threshold_experiment import known_labels, fit_bundle, counts
from risk_classifier import clipped, select_budget, THRESHOLDS
from selected_risk_model import predict_risk


WEIGHT = .25
CONCEPT_REASONS = {
    "assessment_date_missing": "Подтвердить дату оценки и раннюю версию",
    "no_unique_dated_confluence_version": "Уточнить однозначную дату версии",
    "duplicate_allowed_prose": "Проверить соответствие текста инициативе",
    "insufficient_allowed_prose": "Уточнить описание работ",
    "no_concept": "Запросить концепцию",
}


def fit_guard(data, cut):
    pairs = {}
    for bound in (45, 90):
        rows, y = known_labels(data, "days", bound, cut)
        pairs[bound] = fit_pair(rows, y, SCORES)
    return {"pairs": pairs, "weight": WEIGHT, "cutoff": str(cut), "features": SCORES}


def predict_guarded(bundle, guard, rows):
    original = predict_risk(bundle, rows)
    changed = {k: v.copy() for k, v in original.items()}
    applied = np.zeros(len(rows), dtype=bool)
    if not set(SCORES).issubset(rows.columns) or "verified_early_concept" not in rows:
        return original, changed, applied
    valid = rows[SCORES].isin([0,1,2]).all(axis=1) & rows.verified_early_concept.eq(True)
    if not valid.any():
        return original, changed, applied
    delta, active = combine([pair_delta(pair,rows,SCORES) for pair in guard["pairs"].values()])
    applied = valid.to_numpy() & active
    old = original["days_90"][applied]
    semantic = expit(logit(clipped(old))+delta[applied])
    changed["days_90"][applied] = (1-guard["weight"])*old+guard["weight"]*semantic
    return original, changed, applied


def queues(scores):
    return {name: select_budget(scores[name],.4,20261222+i)[0] for i,name in enumerate(THRESHOLDS)}


def run(xls, labels_file, audit_dir, model_path, out):
    h,c=load_history(xls,include_early_context=True)
    labels=pd.read_csv(labels_file).fillna({"excluded_reason":""})
    labels=labels.loc[labels.excluded_reason.eq(""),[KEY,*SCORES]]
    assert len(labels)==173 and labels.Key.is_unique
    data=prepare(h).merge(labels,on=KEY,how="left",validate="one_to_one")
    data["verified_early_concept"]=data[SCORES].notna().all(axis=1)
    validation=[]
    for period,cut,cap in [("early",EARLY,MAIN),("main",MAIN,None)]:
        guard=fit_guard(data,cut); bundle=fit_bundle(data,cut)
        _,val=subsets(data,cut,cap,None); rows=eligible(val,"days")
        old,new,applied=predict_guarded(bundle,guard,rows)
        y=rows.y_true.ge(90).to_numpy(); seed=20261222+(100 if period=="main" else 0)
        for name,p in [("old",old["days_90"]),("guarded",new["days_90"])]:
            flag,_=select_budget(p,.4,seed)
            validation.append(dict(period=period,model=name,concept_applied=int(applied.sum()),**counts(y,flag)))
    guard=fit_guard(data,MAIN); bundle=joblib.load(model_path)
    out.mkdir(parents=True,exist_ok=True)
    joblib.dump(guard,out/"guarded_days90.joblib",compress=3)
    guard=joblib.load(out/"guarded_days90.joblib")
    audit=pd.read_csv(audit_dir/"control_concept_eligibility_private.csv",keep_default_na=False)
    ratings=pd.DataFrame(json.loads((audit_dir/"control_gpt_labels_private.json").read_text(encoding="utf-8")))
    assert len(audit)==47 and audit.Key.is_unique and not audit.strict_eligible.any()
    assert ratings.id.is_unique and ratings[SCORES].isin([0,1,2]).all().all()
    assert set(ratings.id)==set(audit.loc[audit.eligible_if_version_confirmed,"id"])
    control=c[[KEY,STREAM]].merge(audit,on=KEY,validate="one_to_one").merge(ratings[["id",*SCORES]],on="id",how="left",validate="one_to_one")
    strict=control.assign(verified_early_concept=control.strict_eligible)
    old,new,applied=predict_guarded(bundle,guard,strict)
    before,after=queues(old),queues(new)
    assert not applied.any()
    for k in THRESHOLDS:
        np.testing.assert_array_equal(old[k],new[k]); np.testing.assert_array_equal(before[k],after[k])
    # Counterfactual only: assume the 26 conditional dates are confirmed. The
    # prior and new classifier both receive identical inputs, isolating the new correction.
    conditional=control.assign(verified_early_concept=control.eligible_if_version_confirmed)
    scenario_old,scenario_new,scenario_applied=predict_guarded(bundle,guard,conditional)
    scenario_before,scenario_after=queues(scenario_old),queues(scenario_new)
    for k in THRESHOLDS:
        if k!="days_90":np.testing.assert_array_equal(scenario_before[k],scenario_after[k])
    result=control[[KEY,STREAM,"reason","eligible_if_version_confirmed","strict_eligible"]].copy()
    result["concept_action"]=result.reason.map(CONCEPT_REASONS).fillna(result.reason)
    result["guard_applied"]=applied
    result["guard_applied_if_confirmed"]=scenario_applied
    for k in THRESHOLDS:
        result[k+"_old_score"]=old[k]
        result[k+"_new_score"]=new[k]
        result[k+"_old_review"]=before[k]
        result[k+"_new_review"]=after[k]
    result["expert_review"]=np.logical_or.reduce(list(after.values()))
    result["scenario_days90_old_score"]=scenario_old["days_90"]
    result["scenario_days90_new_score"]=scenario_new["days_90"]
    result["scenario_days90_old_review"]=scenario_before["days_90"]
    result["scenario_days90_new_review"]=scenario_after["days_90"]
    result["scenario_days90_delta"]=scenario_new["days_90"]-scenario_old["days_90"]
    save(result,out/"control_guarded_risk_comparison_private.csv"); save(validation,out/"historical_guarded_validation.csv")
    print(pd.DataFrame(validation).to_string(index=False))
    print("Strict applied / alerts changed:",int(applied.sum()),int(sum((before[k]!=after[k]).sum() for k in THRESHOLDS)))
    print("Problem cases:",int(result.expert_review.sum()),"; conditional applied:",int(scenario_applied.sum()))
    print("Conditional 90-day queue changes:")
    print(result.loc[result.scenario_days90_old_review.ne(result.scenario_days90_new_review),[KEY,STREAM,"scenario_days90_old_score","scenario_days90_new_score","scenario_days90_old_review","scenario_days90_new_review"]].to_string(index=False))


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("xls","labels","audit_dir","model","out"):parser.add_argument(name,type=Path)
    a=parser.parse_args();run(a.xls,a.labels,a.audit_dir,a.model,a.out)
