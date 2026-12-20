from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score
from team_assembly import (load_history,make_splits,add_early_features,hours_group_keys,
                           fit_group_median,forecast_hours,MAIN,EARLY,KEY,STREAM,LEAD,SYSTEMS,SYSTEM_COUNT)
from core import sizes
from audit import period_eval

def risk_table(frame,columns,prior):
    s=frame.assign(large=frame.y_true.ge(80).astype(int))
    g=s.groupby(columns,dropna=False,observed=True).large.agg(["sum","size"])
    return ((g["sum"]+10*prior)/(g["size"]+10)).to_dict()

def run(xls,out):
    h,_=load_history(xls,include_early_context=True)
    records=[]; workload=[]; effects=[]
    periods=[("early",EARLY,h[h.finish.lt(MAIN)],None),("main",MAIN,h,None)]
    for date in ["2025-01-01","2025-04-01","2025-07-01","2025-10-01","2026-01-01","2026-04-01","2026-05-01"]:
        cut=pd.Timestamp(date);periods.append((date,cut,h,cut+pd.Timedelta(days=90)))
    for name,cut,source,end in periods:
        x=make_splits(source,cut);x=x[x.target.eq("hours")].merge(source[[KEY,LEAD,SYSTEMS,"start"]],on=KEY,validate="one_to_one")
        x=add_early_features(x)
        x["band"]=pd.cut(x[SYSTEM_COUNT],[0,1,3,np.inf],labels=["1","2–3","4+"]).astype("string").fillna("unknown")
        t=x[x.split.eq("train")];v=x[x.split.eq("validation")]
        if end is not None:v=v[v.start.lt(end)]
        prior=float(t.y_true.ge(80).mean())
        band=risk_table(t,["band"],prior)
        stream=risk_table(t,[STREAM],prior)
        both=risk_table(t,[STREAM,"band"],prior)
        group=risk_table(t,[STREAM,LEAD,"band"],prior)
        # Comparison only: cutoff 0.3 fixed before scoring all windows.
        y=v.y_true.ge(80).to_numpy()
        if not (y.any() and (~y).any()):continue
        probs={"systems":np.array([band.get(a,prior) for a in v.band]),
           "stream":np.array([stream.get(a,prior) for a in v[STREAM]]),
           "stream_systems":np.array([both.get((a,b),stream.get(a,prior)) for a,b in zip(v[STREAM],v.band)]),
           "group":np.array([group.get((a,b,c),both.get((a,c),prior)) for a,b,c in zip(v[STREAM],v[LEAD],v.band)])}
        for method,score in probs.items():
            flagged=score>=.3
            records.append(dict(period=name,method=method,N=len(y),actual_large=int(y.sum()),
                        train_prior=prior,auc=roc_auc_score(y,score),average_precision=average_precision_score(y,score),
                        flagged=int(flagged.sum()),large_flagged=int((flagged & y).sum()),
                        precision=float(y[flagged].mean()) if flagged.any() else 0,
                        recall=float(flagged[y].mean())))
        if name in ("early","main"):
            df,*_=period_eval(h,name,cut,source)
            large=df.actual.ge(80)
            workload.append(dict(period=name,N=len(df),large_N=int(large.sum()),actual_total=df.actual.sum(),
                 large_total=df.loc[large,"actual"].sum(),large_forecast=df.loc[large,"hybrid"].sum(),
                 large_gap=(df.loc[large,"actual"]-df.loc[large,"hybrid"]).sum(),
                 large_workload_share=df.loc[large,"actual"].sum()/df.actual.sum(),
                 predicted_L_plus=int(df.hybrid.ge(80).sum()),
                 total_hybrid=df.hybrid.sum(),total_median=df.baseline.sum()))
            for label,mask in [('without_WMS',df.team.ne("WMS")),('all',df.team.notna())]:
                part=df.loc[mask]
                effects.append(dict(period=name,subset=label,N=len(part),baseline_MAE=part.baseline_error.mean(),hybrid_MAE=part.hybrid_error.mean()))
    out.mkdir(exist_ok=True,parents=True)
    pd.DataFrame(records).to_csv(out/"risk_study.csv",index=False,encoding="utf-8-sig")
    pd.DataFrame(workload).to_csv(out/"capacity_risk.csv",index=False,encoding="utf-8-sig")
    pd.DataFrame(effects).to_csv(out/"wms_sensitivity.csv",index=False,encoding="utf-8-sig")
    print(pd.DataFrame(records).round(3).to_string(index=False))
    print(pd.DataFrame(workload).round(2).to_string(index=False))
    print(pd.DataFrame(effects).round(3).to_string(index=False))
if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser(description="Explore a large-initiative triage score")
    p.add_argument("xls",type=Path); p.add_argument("output",type=Path)
    args=p.parse_args(); run(args.xls,args.output)
