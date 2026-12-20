from pathlib import Path
import numpy as np
import pandas as pd
from team_assembly import (load_history,make_splits,add_early_features,hours_group_keys,
    fit_group_median,forecast_hours,MAIN,EARLY,KEY,STREAM,LEAD,SYSTEMS,SYSTEM_COUNT)
from core import sizes
from audit import size_codes

def candidate(train,val,q,alpha=10,use_all=False):
    tr=add_early_features(train);va=add_early_features(val)
    overall=float(tr.y_true.quantile(q))
    groups=tr.groupby(hours_group_keys(tr)).y_true.agg(n="size",value=lambda x:x.quantile(q))
    group=groups.reindex(hours_group_keys(va))
    n=group.n.fillna(0).to_numpy()
    g=group.value.fillna(overall).to_numpy()
    allow=n>0
    allow &= (va[STREAM].ne("") & va[LEAD].ne("") & va[SYSTEM_COUNT].notna()).to_numpy()
    if not use_all:allow &= va[SYSTEM_COUNT].lt(4).to_numpy()
    return np.where(allow,overall+n/(n+alpha)*(g-overall),overall)

def run(xls,output):
    output.mkdir(parents=True,exist_ok=True)
    h,_=load_history(xls,include_early_context=True)
    records=[]
    periods=[("early",EARLY,h[h.finish.lt(MAIN)],None),("main",MAIN,h,None)]
    for start in ["2025-01-01","2025-04-01","2025-07-01","2025-10-01","2026-01-01","2026-04-01","2026-05-01"]:
        cut=pd.Timestamp(start);periods.append((start,cut,h,cut+pd.Timedelta(days=90)))
    for name,cut,source,end in periods:
        x=make_splits(source,cut);x=x[x.target.eq("hours")].merge(source[[KEY,LEAD,SYSTEMS,"Размер итоговый","start"]],on=KEY,validate="one_to_one")
        t=x[x.split.eq("train")];v=x[x.split.eq("validation")]
        if end is not None:v=v[v.start.lt(end)]
        y=v.y_true.to_numpy();truth=size_codes(v["Размер итоговый"]);large=y>=80
        config={"baseline":np.full(len(y),float(t.y_true.median())),"hybrid":candidate(t,v,.5)}
        for alpha in [5,20,40]:config[f"hybrid_alpha_{alpha}"]=candidate(t,v,.5,alpha)
        for q in [.55,.60,.65,.70,.80]:config[f"hybrid_q{q:.2f}"]=candidate(t,v,q)
        for method,forecast in config.items():
            error=forecast-y
            diff=truth-size_codes(sizes(forecast))
            records.append(dict(period=name,method=method,N=len(y),MAE=np.abs(error).mean(),bias=error.mean(),
              correct=int((diff==0).sum()),under2=int((diff>=2).sum()),large_N=int(large.sum()),
              large_MAE=np.abs(error[large]).mean(),large_under=int((forecast[large]<y[large]).sum()),
              total_forecast=forecast.sum(),actual_total=y.sum()))
    df=pd.DataFrame(records);df.to_csv(output/"alternative_study.csv",index=False,encoding="utf-8-sig")
    print(df[df.period.isin(["early","main"])].round(2).to_string(index=False))
    rolls=df[~df.period.isin(["early","main"])]
    print(rolls.groupby("method")[["MAE","bias","large_MAE","under2"]].mean().round(2).to_string())
if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser(description="Compare shrinkage and quantile alternatives")
    p.add_argument("xls",type=Path); p.add_argument("output",type=Path)
    args=p.parse_args(); run(args.xls,args.output)
