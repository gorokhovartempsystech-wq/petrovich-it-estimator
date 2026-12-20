"""Evaluate GPT semantic scores with labels assigned before any outcomes are joined."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from study import (KEY,STREAM,ROUNDS,load_history,prepare,subsets,eligible,
    final_predict,metrics,save,size_codes)
from concept_process_study import base_model,fit_direct,MARKERS
from concept_signal_followup import prior_residual

SCORES=["integration","dependencies","complexity"]

def load_labels(out):
    labels=pd.DataFrame(json.loads((out/"gpt_labels_private.json").read_text(encoding="utf-8")))
    mapping=pd.read_csv(out/"gpt_id_mapping_private.csv")
    assert len(labels)==len(mapping)==174 and labels.id.is_unique and mapping.id.is_unique
    assert set(labels.id)==set(mapping.id)
    assert labels[SCORES].isin([0,1,2]).all().all()
    # One early document contains an explicit stated initiative size in a constraint.
    # It was ignored when labelling and is removed from this study conservatively.
    joined=labels.merge(mapping,on="id",validate="one_to_one")
    joined["excluded_reason"]=np.where(joined.id.eq("C126"),"explicit initiative size in source","")
    save(joined,out/"gpt_annotations_with_keys_private.csv")
    return joined[joined.excluded_reason.eq("")].drop(columns="excluded_reason")

def fit_correction(base,residual,val,cols):
    if len(residual)<20:return base
    pipe=make_pipeline(StandardScaler(),Ridge(alpha=30))
    pipe.fit(residual[cols],residual.log_residual)
    correction=np.clip(pipe.predict(val[cols]),-np.log(1.7),np.log(1.7))
    return np.maximum(0,np.expm1(np.log1p(base)+correction))


def intercept_correction(base,residual):
    correction=np.clip(residual.log_residual.mean(),-np.log(1.7),np.log(1.7)) if len(residual)>=20 else 0
    return np.maximum(0,np.expm1(np.log1p(base)+correction))


def centered_correction(base,residual,val,cols):
    if len(residual)<20:return base
    pipe=make_pipeline(StandardScaler(),Ridge(alpha=30,fit_intercept=False))
    pipe.fit(residual[cols],residual.log_residual-residual.log_residual.mean())
    correction=np.clip(pipe.predict(val[cols]),-np.log(1.7),np.log(1.7))
    return np.maximum(0,np.expm1(np.log1p(base)+correction))

def median_correction(base,residual,val,col):
    # Nonlinear category-specific residual, shrunk toward no correction.
    g=residual.groupby(col).log_residual.agg(["median","size"])
    matched=g.reindex(val[col])
    n=matched["size"].fillna(0).to_numpy()
    correction=matched["median"].fillna(0).to_numpy()*n/(n+15)
    return np.maximum(0,np.expm1(np.log1p(base)+np.clip(correction,-np.log(1.7),np.log(1.7))))


def high_signal_correction(base,residual,val,signal):
    # Focused follow-up after the descriptive exploration: leave 0/1 cases unchanged,
    # estimate one regularized log residual for clearly positive cases.
    positive=residual[signal(residual)]
    n=len(positive)
    correction=positive.log_residual.median()*n/(n+15) if n else 0
    correction=np.clip(correction,-np.log(1.7),np.log(1.7))
    return np.maximum(0,np.expm1(np.log1p(base)+signal(val).astype(int).to_numpy()*correction))

def run(h,labels,regex,out):
    r=regex.rename(columns={"integration":"regex_integration"})
    regex_cols=["regex_integration" if c=="integration" else c for c in MARKERS]
    x=h.merge(labels[[KEY,*SCORES]],on=KEY,validate="one_to_one").merge(r[[KEY,*regex_cols]],on=KEY,validate="one_to_one")
    assert len(x)==173
    x["total_complexity"]=x[SCORES].sum(axis=1)
    diagnostics=[]
    for target in ("hours","days"):
        s=eligible(x,target)
        for f in SCORES+["total_complexity"]:
            rho=spearmanr(s[f],s.y_true).statistic
            for score,g in s.groupby(f):
                diagnostics.append(dict(target=target,feature=f,score=score,N=len(g),
                    median_actual=g.y_true.median(),mean_actual=g.y_true.mean(),spearman=rho))
    save(diagnostics,out/"gpt_feature_diagnostics.csv")
    records=[]; pairs=[]; full_impact=[]; rng=np.random.default_rng(20261222)
    for period,cut,cap,end in ROUNDS:
        t,v=subsets(h,cut,cap,end);tx,vx=subsets(x,cut,cap,end)
        for target in ("hours","days"):
            full=eligible(t,target)
            train=eligible(tx,target).reset_index(drop=True);val=eligible(vx,target).reset_index(drop=True)
            if len(train)<20 or len(val)<5:continue
            y=val.y_true.to_numpy();truth=size_codes(val["Размер итоговый"])
            reference=base_model(full,val,target,cut)
            residual=prior_residual(full,train,target)
            pred={"full_stream_only":reference,"full_median":np.full(len(y),full.y_true.median()),
                 "current_hybrid_or_ridge":final_predict(full,val,target),
                 "paired_stream":fit_direct(train,val,[]),
                 "paired_regex":fit_direct(train,val,regex_cols)}
            for name,cols in [("gpt_all",SCORES),("gpt_integration",["integration"]),
                ("gpt_dependencies",["dependencies"]),("gpt_complexity",["complexity"]),
                ("gpt_total",["total_complexity"])]:
                pred[f"paired_{name}"]=fit_direct(train,val,cols)
                pred[f"residual_{name}"]=fit_correction(reference,residual,val,cols)
            pred["residual_gpt_complexity_median"]=median_correction(reference,residual,val,"complexity")
            pred["residual_gpt_integration_median"]=median_correction(reference,residual,val,"integration")
            pred["residual_regex"]=fit_correction(reference,residual,val,regex_cols)
            pred["residual_gpt_high_integration"]=high_signal_correction(reference,residual,val,lambda f:f.integration.eq(2))
            pred["residual_gpt_high_dependency"]=high_signal_correction(reference,residual,val,lambda f:f.dependencies.eq(2))
            pred["residual_gpt_integration_and_dependency"]=high_signal_correction(reference,residual,val,
                lambda f:f.integration.eq(2)&f.dependencies.eq(2))
            pred["residual_intercept_only"]=intercept_correction(reference,residual)
            pred["residual_gpt_centered"]=centered_correction(reference,residual,val,SCORES)
            for name,p in pred.items():
                assert len(p)==len(y) and np.isfinite(p).all()
                records.append(dict(period=period,target=target,method=name,train_N=len(train),
                    full_train_N=len(full),residual_N=len(residual),**metrics(y,p,truth,target)))
                if period in ("early","main"):
                    ref=pred["paired_stream"] if name.startswith("paired") else reference
                    delta=np.abs(ref-y)-np.abs(p-y)
                    boot=rng.choice(delta,(4000,len(y)),replace=True).mean(axis=1)
                    pairs.append(dict(period=period,target=target,method=name,gain=delta.mean(),
                          gain_low=np.quantile(boot,.025),gain_high=np.quantile(boot,.975)))
            # Simulate the policy of using correction only when an eligible labelled document exists.
            # Unlabelled historical validation rows retain the same full stream model forecast.
            complete=eligible(v,target)
            complete_pred=base_model(full,complete,target,cut)
            cy=complete.y_true.to_numpy()
            key_positions=pd.Series(np.arange(len(complete)),index=complete.Key)
            positions=key_positions.loc[val.Key].to_numpy()
            np.testing.assert_allclose(complete_pred[positions],reference,atol=1e-10)
            options={"full_stream_only":reference,
                     **{k:p for k,p in pred.items() if k.startswith("residual_gpt") or k=="residual_intercept_only"}}
            for name,p in options.items():
                replaced=complete_pred.copy();replaced[positions]=p
                full_impact.append(dict(period=period,target=target,method=name,
                   full_N=len(cy),document_N=len(val),changed_predictions=int((abs(replaced-complete_pred)>1e-8).sum()),
                   MAE=np.abs(replaced-cy).mean()))
    d=pd.DataFrame(records)
    save(d,out/"gpt_semantic_metrics.csv")
    save(pd.DataFrame(pairs),out/"gpt_semantic_bootstrap.csv")
    save(pd.DataFrame(full_impact),out/"gpt_semantic_full_impact.csv")
    print("Scores:",labels[SCORES].apply(pd.Series.value_counts).fillna(0).to_string())
    print(d[d.period.isin(["early","main"])].pivot_table(index="method",columns=["target","period"],values="MAE").round(2).to_string())
    print("Cohort",d[d.period.isin(["early","main"])].groupby(["period","target"])[["train_N","N"]].first().to_string())

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("xls",type=Path);p.add_argument("regex",type=Path);p.add_argument("out",type=Path);a=p.parse_args()
    h,_=load_history(a.xls,include_early_context=True)
    run(prepare(h),load_labels(a.out),pd.read_csv(a.regex),a.out)

