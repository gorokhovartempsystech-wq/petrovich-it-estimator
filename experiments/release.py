"""Обучение и применение предыдущей модели по направлению с дополнительными ранними оценками."""

import _paths  # Подключаем общие модули модели.
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from study import KEY, STREAM, MAIN, load_history, prepare, eligible, save
from core import sizes
from pooled_candidate import fit as fit_pooled
from gpt_candidate import forecast
from gpt_semantic_eval import SCORES
from final_model_recheck import point_fit
from risk_threshold_experiment import fit_bundle
from risk_guarded_candidate import fit_guard, predict_guarded, CONCEPT_REASONS
from duration_risk import train_risk, THRESHOLDS
from risk_classifier import select_budget


def build(xls, out, labels=None, control_audit=None):
    raw, control = load_history(xls, include_early_context=True)
    data = prepare(raw)
    if labels:
        annotations = pd.read_csv(labels).fillna({"excluded_reason": ""})
        annotations = annotations.loc[annotations.excluded_reason.eq(""), [KEY,*SCORES]]
        if not annotations.Key.is_unique or not annotations[SCORES].isin([0,1,2]).all().all():
            raise ValueError("Проверить ключи и оценки ранних концепций.")
        if not set(annotations.Key).issubset(data.Key):
            raise ValueError("Разметка должна относиться только к историческим инициативам.")
        data = data.merge(annotations,on=KEY,how="left",validate="one_to_one")
    else:
        data = data.assign(**{k: np.nan for k in SCORES})
    data["verified_early_concept"] = data[SCORES].notna().all(axis=1)
    train = data[data.finish.lt(MAIN)]
    ht,dt = eligible(train,"hours"),eligible(train,"days")
    assert (len(ht),len(dt))==(587,629)
    model = {"baseline":fit_pooled(ht,dt,MAIN,40),"correction":None}
    if labels and ht.verified_early_concept.sum()>=20:
        model,_=point_fit(data,MAIN)
    guard=fit_guard(data,MAIN); risk=fit_bundle(data,MAIN)
    out.mkdir(parents=True,exist_ok=True)
    for name,obj in [("point_model.joblib",model),("risk_model.joblib",risk),("guarded_days90.joblib",guard)]:
        joblib.dump(obj,out/name,compress=3)
    (out/"stream_risk.json").write_text(json.dumps(train_risk(dt,ht),ensure_ascii=False,indent=2),encoding="utf-8")
    references={}
    for name,(target,_,_) in THRESHOLDS.items():
        rows=eligible(train,target); old,_,_=predict_guarded(risk,guard,rows); s=old[name]
        references[name]={"threshold":float(np.sort(s)[-int(np.ceil(.4*len(s)))]),"training_N":len(s),"budget":.4}
    (out/"risk_reference.json").write_text(json.dumps(references,ensure_ascii=False,indent=2),encoding="utf-8")
    rows=control[[KEY,STREAM]]
    point=forecast_table(model,rows); save(point,out/"control_predictions.csv")
    original,updated,applied=predict_guarded(risk,guard,rows)
    review=rows.copy();review["guard_applied"]=applied
    for i,k in enumerate(THRESHOLDS):
        np.testing.assert_array_equal(original[k],updated[k]);review[k+"_score"]=updated[k]
        review[k+"_review"]=select_budget(updated[k],.4,20261222+i)[0]
    review["expert_review"]=review[[k+"_review" for k in THRESHOLDS]].any(axis=1)
    if control_audit:
        audit=pd.read_csv(control_audit)[[KEY,"reason","strict_eligible"]]
        assert len(audit)==47 and audit.Key.is_unique and not audit.strict_eligible.any()
        assert set(audit.Key)==set(rows.Key)
    else:
        audit=rows[[KEY]].assign(reason="assessment_date_missing",strict_eligible=False)
    review=review.merge(audit,on=KEY,validate="one_to_one")
    review["concept_action"]=review.reason.map(CONCEPT_REASONS).fillna(review.reason)
    save(audit,out/"control_concept_audit.csv");save(review,out/"control_risk.csv")
    assert len(point)==47 and point.Key.is_unique and not applied.any()
    print("47 контрольных прогнозов; экспертная очередь:",int(review.expert_review.sum()))


def forecast_table(model,rows):
    h,d=forecast(model,rows[[KEY,STREAM]])
    return pd.DataFrame({KEY:rows.Key,"Трудозатраты, ч":h.round(2),"Длительность, дни":d.round(2),"Размер":sizes(h)})


def main():
    p=argparse.ArgumentParser(description=__doc__);commands=p.add_subparsers(dest="command",required=True)
    b=commands.add_parser("build");b.add_argument("xls",type=Path);b.add_argument("out",type=Path)
    b.add_argument("--labels",type=Path);b.add_argument("--control-audit",type=Path)
    one=commands.add_parser("one");one.add_argument("model_dir",type=Path);one.add_argument("key");one.add_argument("stream")
    batch=commands.add_parser("batch");batch.add_argument("model_dir",type=Path);batch.add_argument("input",type=Path);batch.add_argument("output",type=Path)
    a=p.parse_args()
    if a.command=="build":build(a.xls,a.out,a.labels,a.control_audit);return
    model=joblib.load(a.model_dir/"point_model.joblib")
    if a.command=="one":
        print(forecast_table(model,pd.DataFrame({KEY:[a.key],STREAM:[a.stream]})).to_string(index=False));return
    rows=pd.read_csv(a.input,dtype=str)
    if not rows.Key.is_unique or rows.Key.isna().any():raise ValueError("Key должен быть уникальным и заполненным.")
    save(forecast_table(model,rows),a.output)


if __name__=="__main__":main()
