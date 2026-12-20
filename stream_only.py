"""Rebuild and compare models using only the initiator's stream."""
import argparse
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from study import (KEY,STREAM,EARLY,MAIN,ROUNDS,load_history,prepare,subsets,
    eligible,final_predict,metrics,save,size_codes)
from team_assembly import fit_candidates,predict
from core import sizes


def predict_shrunk(train, val, alpha=10):
    stats=train.groupby(STREAM).y_true.agg(["median","size"])
    global_median=train.y_true.median()
    matched=stats.reindex(val[STREAM])
    count=matched["size"].fillna(0).to_numpy()
    center=matched["median"].fillna(global_median).to_numpy()
    return global_median+count/(count+alpha)*(center-global_median)


def predict_stream_models(train, val):
    # Fit receives an explicit whitelist: one feature and historical target.
    narrow=train[[STREAM,"y_true"]]
    result=fit_candidates(narrow)
    pred={name:predict(result,val[STREAM],name) for name in
          ["median","stream_median","stream_median_guard5","ridge","ridge_log","tree","forest"]}
    pred["stream_shrunk10"]=predict_shrunk(narrow,val[[STREAM]],10)
    return pred,result


def fit_temporal_gate(train,cutoff):
    # Gate data are restricted to completed outer-training initiatives.
    # The category effect must have support and positive average improvement
    # across three earlier, non-overlapping start windows.
    scores=[]
    for offset in (270,180,90):
        split=cutoff-pd.Timedelta(days=offset)
        inner_train=train[train.finish.lt(split)]
        inner_val=train[train.start.ge(split)&train.start.lt(split+pd.Timedelta(days=90))]
        if len(inner_train)<30 or inner_val.empty:
            continue
        base=inner_train.y_true.median()
        p=predict_shrunk(inner_train,inner_val)
        gain=np.abs(base-inner_val.y_true.to_numpy())-np.abs(p-inner_val.y_true.to_numpy())
        scores.append(pd.DataFrame({STREAM:inner_val[STREAM].to_numpy(),"gain":gain,"window":offset}))
    allowed=[]
    if scores:
        evidence=pd.concat(scores,ignore_index=True)
        for stream,part in evidence.groupby(STREAM):
            by_window=part.groupby("window").gain.mean()
            if len(part)>=10 and len(by_window)>=2 and part.gain.mean()>0 and (by_window>0).mean()>=2/3:
                allowed.append(stream)
    return allowed


def predict_gate(train,val,allowed):
    return np.where(val[STREAM].isin(allowed).to_numpy(),predict_shrunk(train,val),train.y_true.median())


def forecast_saved(bundle,rows):
    # Full inference can be performed with only Key and stream, without the XLS.
    stream=rows[STREAM].fillna("").astype(str).map(lambda value:" ".join(value.split()))
    method=bundle["hours_method"]
    if method in ("stream_temporal_gate","stream_shrunk10"):
        matched=bundle["hours_stream_stats"].reindex(stream)
        g=bundle["hour_median"]
        n=matched["size"].fillna(0).to_numpy()
        h=g+n/(n+10)*(matched["median"].fillna(g).to_numpy()-g)
        if method=="stream_temporal_gate":
            h=np.where(stream.isin(bundle["hours_gate"]),h,g)
    else:
        h=predict(bundle["hours_models"],stream,method)
    d=predict(bundle["days_models"],stream,bundle["days_method"])
    return pd.DataFrame({KEY:rows.Key.to_numpy(),"Трудозатраты, ч":h.round(2),
        "Длительность, дни":d.round(2),"Размер":sizes(h)})


def evaluate(h,control,out):
    results=[]; forecasts=[]; paired=[]; training={}
    rng=np.random.default_rng(20261220)
    for period,cut,cap,end in ROUNDS:
        t,v=subsets(h,cut,cap,end)
        for target in ["hours","days"]:
            train,val=eligible(t,target),eligible(v,target)
            y=val.y_true.to_numpy()
            truth=size_codes(val["Размер итоговый"])
            pred,models=predict_stream_models(train,val)
            allowed=fit_temporal_gate(train,cut)
            pred["stream_temporal_gate"]=predict_gate(train,val,allowed)
            pred["current_model"]=final_predict(train,val,target)
            assert all(len(p)==len(y) and np.isfinite(p).all() for p in pred.values())
            if period=="main":
                training[target]=(train[[STREAM,"y_true","start","finish"]].copy(),models,allowed)
            for name,p in pred.items():
                results.append(dict(period=period,target=target,method=name,
                    train_N=len(train),**metrics(y,p,truth,target)))
                delta=abs(pred["current_model"]-y)-abs(p-y)
                if period in ("early","main"):
                    draws=rng.choice(delta,(4000,len(delta)),replace=True).mean(axis=1)
                    paired.append(dict(period=period,target=target,method=name,
                        gain_vs_current=delta.mean(),low=np.quantile(draws,.025),
                        high=np.quantile(draws,.975)))
                    forecasts.append(pd.DataFrame(dict(period=period,target=target,method=name,
                        Key=val.Key,actual=y,forecast=p)))
    summary=pd.DataFrame(results)
    save(summary,out/"stream_only_metrics.csv")
    save(pd.DataFrame(paired),out/"stream_only_bootstrap.csv")
    save(pd.concat(forecasts,ignore_index=True),out/"stream_only_predictions_private.csv")
    main=summary[summary.period.eq("main")]
    candidates=main[(main.target=="hours")&~main.method.isin(["current_model","median"])]
    # Select the best contextual candidate by main MAE, then compare with the baseline.
    selected=candidates.loc[candidates.MAE.idxmin(),"method"]
    # Preserve the existing stream-only days model.
    selected_days="ridge_log"
    train_h,model_h,gate_h=training["hours"]; train_d,model_d,gate_d=training["days"]
    h_stats=train_h.groupby(STREAM).y_true.agg(["median","size"])
    local_bundle={"feature":STREAM,"cutoff":str(MAIN),"hours_method":selected,
        "days_method":selected_days,"hours_models":model_h,"days_models":model_d,
        "hours_stream_stats":h_stats,"hour_median":float(train_h.y_true.median()),"hours_gate":gate_h}
    joblib.dump(local_bundle,out/"stream_only_model.joblib",compress=3)
    # Forecast the 47 control inputs without reading their extra columns.
    c=control[[KEY,STREAM]].copy()
    hp,_=predict_stream_models(train_h,c)
    hp["stream_temporal_gate"]=predict_gate(train_h,c,gate_h)
    dp,_=predict_stream_models(train_d,c)
    rows=[]
    for name in hp:
        for i,k in enumerate(c.Key):
            rows.append(dict(Key=k,model_hours=name,hours=hp[name][i],
                days=dp[selected_days][i],size=sizes([hp[name][i]])[0]))
    save(rows,out/"stream_only_control_modes_private.csv")
    chosen=pd.DataFrame({KEY:c.Key.to_numpy(),"Трудозатраты, ч":hp[selected].round(2),
        "Длительность, дни":dp[selected_days].round(2),
        "Размер":sizes(hp[selected])})
    assert chosen.Key.is_unique and len(chosen)==47
    pd.testing.assert_frame_equal(chosen,forecast_saved(joblib.load(out/"stream_only_model.joblib"),c),check_dtype=False)
    unknown=pd.DataFrame({KEY:["NEW"],STREAM:["__unknown_stream__"]})
    assert forecast_saved(local_bundle,unknown)["Трудозатраты, ч"].item()==local_bundle["hour_median"]
    save(chosen,out/"stream_only_control_predictions_private.csv")
    (out/"stream_only_selection.json").write_text(json.dumps({"hours_candidate":selected,
        "days":selected_days,"feature":STREAM,"control_count":len(c),
        "hours_distinct":int(chosen["Трудозатраты, ч"].nunique()),"gated_streams_count":len(gate_h),
        "size_counts":chosen["Размер"].value_counts().to_dict()},ensure_ascii=False,indent=2),encoding="utf-8")
    print(summary[summary.period.isin(["early","main"])].pivot_table(index="method",columns=["target","period"],values="MAE").round(2).to_string())
    print("Selected stream-only candidate",selected,"days",selected_days)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("xls",type=Path);p.add_argument("out",type=Path);a=p.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    hist,control=load_history(a.xls,include_early_context=True)
    evaluate(prepare(hist),control,a.out)

