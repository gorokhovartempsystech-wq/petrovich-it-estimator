"""Фиксация экспериментального ранжирования рисков с дополнительными ранними оценками."""
import argparse
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from study import KEY,STREAM,MAIN,load_history,prepare,subsets,eligible,save
from gpt_semantic_eval import load_labels,SCORES
from risk_classifier import rates_predict,predict_scored,select_budget,empirical_rank,THRESHOLDS

SELECTED={"days_90":"survival_pooled40","days_180":"survival_broad_max_rank",
          "hours_80":"gpt_probability_blend","hours_320":"stream_prior40"}

def predict_risk(bundle,rows):
    # Подтверждённая ранняя концепция может уточнить риск трудозатрат ≥80 часов.
    s=rows[[KEY,STREAM]].copy()
    s[STREAM]=s[STREAM].fillna("").astype(str).map(lambda value:" ".join(value.split()))
    model=bundle["models"];survival=bundle["survival"]
    p90=rates_predict(survival["days_90"]["survival_pooled40"],s)
    tail=survival["days_180"]
    rare=rates_predict(tail["survival_pooled40"],s)
    broad=rates_predict(tail["broader_completed_risk"],s)
    p180=np.maximum(empirical_rank(rare,tail["rank_reference_rare"]),
                    empirical_rank(broad,tail["rank_reference_broad"]))
    h80=rates_predict(model["hours_80"]["base_models"]["stream_prior40"],s).copy()
    if set(SCORES).issubset(rows.columns):
        valid=rows[SCORES].isin([0,1,2]).all(axis=1)
        if "verified_early_concept" in rows:
            valid &= rows.verified_early_concept.eq(True)
        else:
            valid &= False
        if valid.any() and model["hours_80"]["gpt_logistic"] is not None:
            corrected=predict_scored(model["hours_80"]["gpt_logistic"],rows.loc[valid])
            h80[valid.to_numpy()]=.5*h80[valid.to_numpy()]+.5*corrected
    h320=rates_predict(model["hours_320"]["base_models"]["stream_prior40"],s)
    return {"days_90":p90,"days_180":p180,"hours_80":h80,"hours_320":h320}

def run(xls,label_dir,out):
    h,c=load_history(xls,include_early_context=True)
    h=prepare(h);labels=load_labels(label_dir)
    model=joblib.load(out/"risk_candidates.joblib")
    survival=json.loads((out/"survival_risk_models.json").read_text(encoding="utf-8"))
    bundle={"models":model,"survival":survival,"selected":SELECTED,"cutoff":str(MAIN),
       "review_budget":.4,"rare_duration_is_ranking":True}
    joblib.dump(bundle,out/"selected_risk_model.joblib",compress=3)
    bundle=joblib.load(out/"selected_risk_model.joblib")
    data=h.merge(labels[[KEY,*SCORES]],on=KEY,how="left",validate="one_to_one")
    _,val=subsets(data,MAIN,None,None)
    risk=pd.read_csv(out/"risk_review_budget.csv")
    surv=pd.read_csv(out/"survival_review_budget.csv")
    for i,(name,(target,bound,_)) in enumerate(THRESHOLDS.items()):
        held=eligible(val,target).copy()
        held["verified_early_concept"]=held[SCORES].notna().all(axis=1)
        p=predict_risk(bundle,held)[name]
        flag,_=select_budget(p,.4,20261222+100+i)
        tp=int((flag & held.y_true.ge(bound).to_numpy()).sum())
        ref=surv if name.startswith("days") else risk[risk.cohort.eq("all")]
        expected=ref[(ref.period=="main")&(ref.indicator==name)&(ref.method==SELECTED[name])&(ref.budget==.4)].tp.item()
        assert tp==expected,(name,tp,expected)
    scores=predict_risk(bundle,c[[KEY,STREAM]])
    output=c[[KEY,STREAM]].copy()
    output["gpt_applied"]=False
    for i,(name,p) in enumerate(scores.items()):
        output[name+"_score"]=np.round(p,6)
        flag,_=select_budget(p,.4,20261222+i)
        output[name+"_review"]=flag
    assert len(output)==47 and output.Key.is_unique
    save(output,out/"control_risk_priority_private.csv")
    print("Selected models reproduce the main review counts. 47 control inputs ranked with no GPT applied.")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("xls",type=Path);p.add_argument("labels",type=Path);p.add_argument("out",type=Path);a=p.parse_args()
    run(a.xls,a.labels,a.out)

