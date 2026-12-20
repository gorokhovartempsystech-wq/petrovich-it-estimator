"""Обучение интерпретируемого показателя риска длительных работ по направлению."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score
from study import KEY,STREAM,EARLY,MAIN,ROUNDS,load_history,prepare,subsets,eligible,save

PRIOR=40
THRESHOLDS={"days_90":("days",90,.25),"days_180":("days",180,.10),
            "hours_80":("hours",80,.25),"hours_320":("hours",320,.05)}

def quantile(values,weights,q):
    order=np.argsort(values,kind="stable")
    x=np.asarray(values,dtype=float)[order];w=np.asarray(weights,dtype=float)[order]
    return float(x[np.searchsorted(np.cumsum(w),q*w.sum(),side="left")])

def train_risk(days,hours):
    out={}
    for target,data in [("days",days),("hours",hours)]:
        y=data.y_true.to_numpy()
        total=len(data)
        base={"n":total,"p90":quantile(y,np.ones(total),.9)}
        for name,(field,bound,_) in THRESHOLDS.items():
            if field==target:base[name]=float(np.mean(y>=bound))
        groups={}
        for stream,part in data.groupby(STREAM):
            n=len(part)
            values=np.r_[y,part.y_true.to_numpy()]
            weights=np.r_[np.full(total,PRIOR/total),np.ones(n)]
            entry={"n":n,"p90":quantile(values,weights,.9)}
            for name,(field,bound,_) in THRESHOLDS.items():
                if field==target:
                    entry[name]=float((part.y_true.ge(bound).sum()+PRIOR*base[name])/(n+PRIOR))
            groups[stream]=entry
        out[target]={"global":base,"groups":groups}
    return out

def risk_for(model,stream):
    return {t:model[t]["groups"].get(stream,model[t]["global"]) for t in ("hours","days")}

def evaluate(h,out):
    records=[]
    for period,cut,cap,end in ROUNDS:
        train,val=subsets(h,cut,cap,end)
        model=train_risk(eligible(train,"days"),eligible(train,"hours"))
        if period=="main":(out/"stream_risk.json").write_text(json.dumps(model,ensure_ascii=False,indent=2),encoding="utf-8")
        for name,(target,threshold,flag_threshold) in THRESHOLDS.items():
            held=eligible(val,target)
            y=held.y_true.ge(threshold).to_numpy()
            scores=np.array([risk_for(model,s)[target][name] for s in held[STREAM]])
            flags=scores>=flag_threshold
            true=int((flags&y).sum())
            p90=np.array([risk_for(model,s)[target]["p90"] for s in held[STREAM]])
            records.append(dict(period=period,indicator=name,N=len(y),actual_positive=int(y.sum()),
                prevalence=y.mean(),auc=roc_auc_score(y,scores) if y.any() and (~y).any() else np.nan,
                AP=average_precision_score(y,scores) if y.any() else np.nan,
                threshold=flag_threshold,flags=int(flags.sum()),true_positive=true,
                recall=true/y.sum() if y.any() else np.nan,precision=true/flags.sum() if flags.any() else np.nan,
                historical_p90_coverage=float(np.mean(held.y_true.to_numpy()<=p90))))
    save(records,out/"duration_risk_validation.csv")
    d=pd.DataFrame(records)
    print(d[d.period.isin(["early","main"])].round(3).to_string(index=False))

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("xls",type=Path);p.add_argument("out",type=Path);a=p.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    h,_=load_history(a.xls,include_early_context=True)
    evaluate(prepare(h),a.out)

