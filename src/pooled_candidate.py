"""Фиксация взвешенной эмпирической медианы по направлению и проверка чувствительности к весу общей истории."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder
from study import KEY,STREAM,ROUNDS,load_history,prepare,subsets,eligible,save
from stream_improve import pooled,weighted_median
from core import sizes


def fit(train_hours,train_days,cut,prior=40):
    values=train_hours.y_true.to_numpy()
    base=weighted_median(values,np.ones(len(values)))
    distinct=train_hours[[STREAM]].drop_duplicates()
    hours=pooled(train_hours,distinct,cut,prior)
    pipeline=make_pipeline(OneHotEncoder(handle_unknown="ignore",sparse_output=False),Ridge(alpha=1,solver="svd"))
    pipeline.fit(train_days[[STREAM]],np.log1p(train_days.y_true))
    return {"feature":STREAM,"prior":prior,"cutoff":str(cut),
        "hours_by_stream":dict(zip(distinct[STREAM],hours)),"hour_median":base,
        "day_ridge_log":pipeline,"day_median":float(train_days.y_true.median()),
        "day_known":set(train_days[STREAM])}


def forecast(bundle,rows):
    data=rows[[KEY,STREAM]].copy()
    s=data[STREAM].fillna("").astype(str).map(lambda value:" ".join(value.split()))
    h=s.map(bundle["hours_by_stream"]).fillna(bundle["hour_median"]).to_numpy()
    known=s.isin(bundle["day_known"])
    d=np.full(len(s),bundle["day_median"])
    if known.any():
        d[known.to_numpy()]=np.maximum(0,np.expm1(bundle["day_ridge_log"].predict(s[known].to_frame(name=STREAM))))
    return pd.DataFrame({KEY:data.Key,"Трудозатраты, ч":h.round(2),
        "Длительность, дни":d.round(2),"Размер":sizes(h)})


def run(h,control,out):
    sensitivity=[]; output=None
    for period,cut,cap,end in ROUNDS:
        t,v=subsets(h,cut,cap,end)
        tr,va=eligible(t,"hours"),eligible(v,"hours")
        y=va.y_true.to_numpy();base=tr.y_true.median()
        for prior in [0,10,20,30,40,50,60,80,100,150]:
            p=pooled(tr,va,cut,prior)
            sensitivity.append(dict(period=period,prior=prior,N=len(y),
                MAE=np.abs(p-y).mean(),baseline_MAE=np.abs(base-y).mean()))
        if period=="main":
            dtr=eligible(t,"days")
            b=fit(tr,dtr,cut,40)
            joblib.dump(b,out/"pooled40_stream_model.joblib",compress=3)
            output=forecast(joblib.load(out/"pooled40_stream_model.joblib"),control)
            expected=pooled(tr,control,cut,40)
            np.testing.assert_array_equal(output["Трудозатраты, ч"].to_numpy(),expected.round(2))
            assert output.Key.is_unique and len(output)==47
            save(output,out/"pooled40_control_predictions_private.csv")
            (out/"pooled40_model_summary.json").write_text(json.dumps({
                "hours_method":"pooled empirical median","prior_pseudo_count":40,"feature":STREAM,
                "distinct_hours":output["Трудозатраты, ч"].nunique(),"unknown_fallback":b["hour_median"],
                "size_distribution":output["Размер"].value_counts().to_dict()},ensure_ascii=False,indent=2),encoding="utf-8")
    d=pd.DataFrame(sensitivity);save(d,out/"pooled_prior_sensitivity.csv")
    p=d[d.period.isin(["early","main"])].pivot(index="prior",columns="period",values="MAE")
    r=d[~d.period.isin(["early","main"])].copy()
    p["rolling_mean"]=r.groupby("prior").MAE.mean()
    p["rolling_wins"]=r.assign(win=r.MAE.lt(r.baseline_MAE)).groupby("prior").win.sum()
    print(p.round(2).to_string())

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("xls",type=Path);p.add_argument("out",type=Path);a=p.parse_args()
    h,c=load_history(a.xls,include_early_context=True)
    run(prepare(h),c,a.out)

