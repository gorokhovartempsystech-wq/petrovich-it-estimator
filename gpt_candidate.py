"""Save a local experimental hours correction learned from blinded GPT scores."""
import argparse
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from study import KEY,STREAM,MAIN,load_history,prepare,eligible,save
from pooled_candidate import fit
from gpt_semantic_eval import SCORES,load_labels,centered_correction
from concept_signal_followup import prior_residual
from concept_process_study import base_model
from core import sizes

def forecast(bundle,rows):
    s=rows[STREAM].fillna("").astype(str).map(lambda value:" ".join(value.split()))
    base=bundle["baseline"]
    h=s.map(base["hours_by_stream"]).fillna(base["hour_median"]).to_numpy(copy=True)
    # Optional scores are supplied only for concepts whose early version has been confirmed.
    if set(SCORES).issubset(rows.columns):
        x=rows[SCORES].apply(pd.to_numeric,errors="coerce")
        known=x.isin([0,1,2]).all(axis=1).to_numpy()
        if known.any():
            shift=np.clip(bundle["correction"].predict(x.loc[known]),-np.log(1.7),np.log(1.7))
            h[known]=np.maximum(0,np.expm1(np.log1p(h[known])+shift))
    d=np.full(len(s),base["day_median"])
    known=s.isin(base["day_known"])
    if known.any():
        d[known.to_numpy()]=np.maximum(0,np.expm1(base["day_ridge_log"].predict(s[known].to_frame(name=STREAM))))
    return h,d

def run(xls,out):
    hist,control=load_history(xls,include_early_context=True)
    h=prepare(hist);labels=load_labels(out)
    approved=h.merge(labels[[KEY,*SCORES]],on=KEY,validate="one_to_one")
    t=h[h.finish.lt(MAIN)]
    th=eligible(t,"hours");td=eligible(t,"days")
    train=eligible(approved[approved.finish.lt(MAIN)],"hours").reset_index(drop=True)
    val=eligible(approved[approved.start.ge(MAIN)],"hours").reset_index(drop=True)
    residual=prior_residual(th,train,"hours")
    model=make_pipeline(StandardScaler(),Ridge(alpha=30,fit_intercept=False))
    model.fit(residual[SCORES],residual.log_residual-residual.log_residual.mean())
    bundle={"baseline":fit(th,td,MAIN,40),"correction":model,"features":SCORES,
           "validated_early_concept_required":True,"method":"centered GPT hours correction"}
    path=out/"gpt_centered_candidate.joblib"
    joblib.dump(bundle,path,compress=3)
    actual,_=forecast(joblib.load(path),val)
    expected=centered_correction(base_model(th,val,"hours",MAIN),residual,val,SCORES)
    np.testing.assert_allclose(actual,expected,rtol=0,atol=1e-10)
    # No control dates -> no semantic scores applied. The model falls back to stream.
    hours,days=forecast(bundle,control[[KEY,STREAM]])
    np.testing.assert_allclose(hours,base_model(th,control,"hours",MAIN))
    assert len(hours)==47
    print("Saved and checked",len(val),"matched hours cases;",len(control),"control fallbacks; training residuals",len(residual))

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("xls",type=Path);p.add_argument("out",type=Path);a=p.parse_args()
    run(a.xls,a.out)

