"""Independent stream-only variants; dates are used only for training weights/validation."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from study import (STREAM,KEY,ROUNDS,load_history,prepare,subsets,
    eligible,final_predict,metrics,save,size_codes)
from stream_only import predict_shrunk,fit_temporal_gate,predict_gate,predict_stream_models


def weighted_median(values,weights):
    values=np.asarray(values,dtype=float);weights=np.asarray(weights,dtype=float)
    if not len(values) or weights.sum()<=0:return np.nan
    order=np.argsort(values,kind="stable")
    x=values[order];w=weights[order]
    return float(x[np.searchsorted(np.cumsum(w),w.sum()/2,side="left")])


def pooled(train,val,cut,prior=15,half_life=None):
    """Mix the empirical stream distribution with the global distribution, then take median."""
    t=train[["y_true",STREAM,"finish"]].copy()
    weights=np.ones(len(t)) if half_life is None else np.exp2(-(cut-t.finish).dt.total_seconds().to_numpy()/86400/half_life)
    t["weight"]=weights
    base=weighted_median(t.y_true,t.weight)
    priors=prior*t.weight.to_numpy()/t.weight.sum()
    estimates={}
    for stream,p in t.groupby(STREAM):
        estimates[stream]=weighted_median(np.r_[t.y_true,p.y_true],np.r_[priors,p.weight])
    return val[STREAM].map(estimates).fillna(base).to_numpy()


def recency_shrink(train,val,cut,half_life):
    weight=np.exp2(-(cut-train.finish).dt.total_seconds().to_numpy()/86400/half_life)
    t=train.assign(weight=weight)
    base=weighted_median(t.y_true,t.weight)
    estimates={}
    for s,p in t.groupby(STREAM):
        n=p.weight.sum()
        estimates[s]=base+n/(n+10)*(weighted_median(p.y_true,p.weight)-base)
    return val[STREAM].map(estimates).fillna(base).to_numpy()


def trend_residual(train,val,cut,half_life=None,alpha=10):
    """Estimate stream effects on historical log residuals using only earlier completed work."""
    records=[]
    for _,r in train.sort_values("start").iterrows():
        past=train[train.finish.lt(r.start)]
        if len(past)<40:continue
        if half_life is None:
            base=past.y_true.median()
        else:
            w=np.exp2(-(r.start-past.finish).dt.total_seconds().to_numpy()/86400/half_life)
            base=weighted_median(past.y_true,w)
        records.append((r[STREAM],np.log1p(r.y_true)-np.log1p(base)))
    base=train.y_true.median() if half_life is None else weighted_median(train.y_true,np.exp2(-(cut-train.finish).dt.total_seconds().to_numpy()/86400/half_life))
    residual=pd.DataFrame(records,columns=[STREAM,"residual"])
    if residual.empty:return np.full(len(val),base)
    group=residual.groupby(STREAM).residual.agg(["median","size"])
    matched=group.reindex(val[STREAM])
    n=matched["size"].fillna(0).to_numpy()
    effect=matched["median"].fillna(0).to_numpy()*n/(n+alpha)
    return np.maximum(0,np.expm1(np.log1p(base)+effect))


def simple_candidates(train,val,cut):
    return {"median":np.full(len(val),train.y_true.median()),
        "shrunk10":predict_shrunk(train,val,10),
        "pooled15":pooled(train,val,cut,15),
        "pooled40":pooled(train,val,cut,40),
        "pooled15_decay365":pooled(train,val,cut,15,365),
        "pooled15_decay730":pooled(train,val,cut,15,730),
        "recency_shrink365":recency_shrink(train,val,cut,365),
        "recency_shrink730":recency_shrink(train,val,cut,730)}


def fit_inner_weights(train,cut):
    """Select direction-specific shrink weight using only older out-of-time residuals."""
    predictions=[]
    for offset in (360,270,180,90):
        inner=cut-pd.Timedelta(days=offset)
        tr=train[train.finish.lt(inner)]
        va=train[train.start.ge(inner)&train.start.lt(inner+pd.Timedelta(days=90))]
        if len(tr)<40 or va.empty:continue
        base=np.full(len(va),tr.y_true.median())
        group=predict_shrunk(tr,va,10)
        predictions.append(pd.DataFrame({STREAM:va[STREAM].to_numpy(),
            "actual":va.y_true.to_numpy(),"base":base,"group":group,"window":offset}))
    if not predictions:return {}, "median"
    d=pd.concat(predictions,ignore_index=True)
    weights={}
    grid=[0,.25,.5,.75,1]
    # Penalize direction-specific departures by an hour per full weight; require multi-window evidence.
    for s,p in d.groupby(STREAM):
        if len(p)<10 or p.window.nunique()<2:continue
        loss=[np.abs(p.actual-(p.base+w*(p.group-p.base))).mean()+w for w in grid]
        weights[s]=grid[int(np.argmin(loss))]
    # A globally regularized adaptive weight is also tested.
    global_loss=[np.abs(d.actual-(d.base+w*(d.group-d.base))).mean()+w for w in grid]
    return weights,grid[int(np.argmin(global_loss))]


def apply_weights(train,val,weights,global_weight):
    base=train.y_true.median()
    raw=predict_shrunk(train,val,10)
    factor=val[STREAM].map(weights).fillna(0).to_numpy()
    return base+factor*(raw-base),base+global_weight*(raw-base)


def fit_online_method(train,cut):
    """Choose one of fixed candidates entirely inside outer training."""
    losses=[]
    for offset in (360,270,180,90):
        inner=cut-pd.Timedelta(days=offset)
        tr=train[train.finish.lt(inner)]
        va=train[train.start.ge(inner)&train.start.lt(inner+pd.Timedelta(days=90))]
        if len(tr)<40 or va.empty:continue
        for method,p in simple_candidates(tr,va,inner).items():
            losses.append((method,len(va),np.abs(p-va.y_true.to_numpy()).sum()))
    if not losses:return "median"
    x=pd.DataFrame(losses,columns=["method","n","error"]).groupby("method").sum()
    return (x.error/x.n).idxmin()


def run(h,control,out):
    records=[]; pairs=[]; control_forecasts=[]; choices=[]
    rng=np.random.default_rng(20261221)
    for period,cut,cap,end in ROUNDS:
        t,v=subsets(h,cut,cap,end)
        train,val=eligible(t,"hours"),eligible(v,"hours")
        # No model receives systems or team; whitelist kept for all new methods.
        tr=train[[STREAM,"y_true","start","finish"]].copy()
        va=val[[KEY,STREAM]].copy()
        y=val.y_true.to_numpy();truth=size_codes(val["Размер итоговый"])
        pred=simple_candidates(tr,va,cut)
        pred["ridge_log"]=predict_stream_models(tr,va)[0]["ridge_log"]
        pred["previous_stream_gate"]=predict_gate(tr,va,fit_temporal_gate(tr,cut))
        pred["time_adjusted_stream"]=trend_residual(tr,va,cut)
        pred["time_adjusted_stream_decay365"]=trend_residual(tr,va,cut,365)
        weights,gw=fit_inner_weights(tr,cut)
        if gw=="median":gw=0
        pred["inner_stream_weight"],pred["inner_global_weight"]=apply_weights(tr,va,weights,gw)
        choice=fit_online_method(tr,cut)
        pred["inner_choose_method"]=pred[choice]
        pred["current_hybrid"]=final_predict(train,val,"hours")
        choices.append(dict(period=period,inner_method=choice,global_weight=gw,
            positive_stream_weights=sum(w>0 for w in weights.values())))
        for method,p in pred.items():
            assert len(p)==len(y) and np.isfinite(p).all()
            records.append(dict(period=period,method=method,train_N=len(tr),**metrics(y,p,truth,"hours")))
            if period in ("early","main"):
                gain=np.abs(pred["median"]-y)-np.abs(p-y)
                boot=rng.choice(gain,(4000,len(gain)),replace=True).mean(axis=1)
                pairs.append(dict(period=period,method=method,gain_vs_median=gain.mean(),
                    gain_low=np.quantile(boot,.025),gain_high=np.quantile(boot,.975)))
        if period=="main":
            c=control[[KEY,STREAM]]
            cp=simple_candidates(tr,c,cut)
            cp["ridge_log"]=predict_stream_models(tr,c)[0]["ridge_log"]
            cp["previous_stream_gate"]=predict_gate(tr,c,fit_temporal_gate(tr,cut))
            cp["time_adjusted_stream"]=trend_residual(tr,c,cut)
            cp["time_adjusted_stream_decay365"]=trend_residual(tr,c,cut,365)
            cp["inner_stream_weight"],cp["inner_global_weight"]=apply_weights(tr,c,weights,gw)
            cp["inner_choose_method"]=cp[choice]
            for method,p in cp.items():
                from core import sizes
                control_forecasts.append(pd.DataFrame({"Key":c.Key.to_numpy(),"method":method,
                    "hours":p,"size":sizes(p)}))
    df=pd.DataFrame(records)
    save(df,out/"stream_improve_metrics.csv");save(pd.DataFrame(pairs),out/"stream_improve_bootstrap.csv")
    save(pd.DataFrame(choices),out/"stream_improve_inner_choices.csv")
    save(pd.concat(control_forecasts),out/"stream_improve_control_private.csv")
    show=df[df.period.isin(["early","main"])].pivot(index="method",columns="period",values="MAE")
    roll=df[~df.period.isin(["early","main"])].pivot(index="period",columns="method",values="MAE")
    show["rolling_mean"]=roll.mean()
    show["rolling_wins"]=roll.lt(roll["median"],axis=0).sum()
    print(show.sort_values("main").round(2).to_string())


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("xls",type=Path);p.add_argument("out",type=Path);a=p.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    h,c=load_history(a.xls,include_early_context=True)
    run(prepare(h),c,a.out)

