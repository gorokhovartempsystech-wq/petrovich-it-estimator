"""Проверка отдельных признаков бизнес-процесса после обнаружения связи с интеграциями."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from study import (KEY,STREAM,ROUNDS,load_history,prepare,subsets,eligible,
       metrics,size_codes,save)
from concept_process_study import base_model,fit_direct
from scipy.stats import mannwhitneyu

def prior_residual(full,selected,target):
    indexes=[];res=[]
    for i,r in selected.iterrows():
        past=full[full.finish.lt(r.start)]
        if len(past)<40:continue
        guess=base_model(past,selected.loc[[i]],target,r.start)[0]
        indexes.append(i);res.append(np.log1p(r.y_true)-np.log1p(guess))
    return selected.loc[indexes].assign(log_residual=res)

def run(h,features,systems,out):
    x=h.merge(features[features.safe_words.ge(20)],on=KEY,validate="one_to_one")
    countable=systems[systems.section_status.isin(["canonical","count_only"])][[KEY,"early_count"]]
    x=x.merge(countable,on=KEY,how="left",validate="one_to_one")
    x["early_multi_system"]=x.early_count.ge(2).astype(int)
    # Масштаб определён явно, когда в раннем документе можно посчитать системы.
    results=[]; flags=[]; associations=[]
    for target in ("hours","days"):
        s=eligible(x,target)
        for f in ["integration","dependency","branching","report","automation","ui","has_to_be","early_multi_system"]:
            q=s[s.early_count.notna()] if f=="early_multi_system" else s
            a=q[q[f].eq(1)].y_true;b=q[q[f].eq(0)].y_true
            if len(a) and len(b):
                associations.append(dict(target=target,feature=f,n1=len(a),n0=len(b),median1=a.median(),median0=b.median(),
                   mann_whitney_p=mannwhitneyu(a,b,alternative="two-sided").pvalue))
    for period,cut,cap,end in ROUNDS:
        t,v=subsets(h,cut,cap,end);tx,vx=subsets(x,cut,cap,end)
        for target in ("hours","days"):
            full=eligible(t,target)
            train=eligible(tx,target).reset_index(drop=True);val=eligible(vx,target).reset_index(drop=True)
            if len(train)<20 or len(val)<5:continue
            base=base_model(full,val,target,cut)
            residual=prior_residual(full,train,target)
            y=val.y_true.to_numpy();truth=size_codes(val["Размер итоговый"])
            pred={"full_stream_only":base,"paired_stream":fit_direct(train,val,[])}
            for feature in ("integration","branching","report","dependency"):
                pred[f"paired_{feature}"]=fit_direct(train,val,[feature])
                flag_train=residual[residual[feature].eq(1)]
                n=len(flag_train)
                correction=float(flag_train.log_residual.median()*n/(n+10)) if n else 0
                correction=np.clip(correction,-np.log(1.7),np.log(1.7))
                pred[f"residual_{feature}"]=np.maximum(0,np.expm1(np.log1p(base)+val[feature].to_numpy()*correction))
                flag=val[feature].eq(1).to_numpy()
                flags.append(dict(period=period,target=target,feature=feature,train_positive=n,
                    val_positive=flag.sum(),correction=correction,
                    flagged_base_MAE=np.abs(base[flag]-y[flag]).mean() if flag.any() else np.nan,
                    flagged_corrected_MAE=np.abs(pred[f"residual_{feature}"][flag]-y[flag]).mean() if flag.any() else np.nan))
            for method,p in pred.items():
                results.append(dict(period=period,target=target,method=method,train_N=len(train),**metrics(y,p,truth,target)))
            # Сопоставимая выборка с явным ранним перечнем систем, учитываем только набор из концепции.
            tc=train[train.early_count.notna()].copy();vc=val[val.early_count.notna()].copy()
            if len(tc)>=15 and len(vc)>=5:
                for method,features in [("paired_base_known_systems",[]),
                 ("paired_early_count",["early_count"]),
                 ("paired_early_count_integration",["early_count","integration"])]:
                    p=fit_direct(tc,vc,features)
                    results.append(dict(period=period,target=target,method=method,train_N=len(tc),
                        **metrics(vc.y_true.to_numpy(),p,size_codes(vc["Размер итоговый"]),target)))
    save(associations,out/"concept_signal_associations.csv")
    save(flags,out/"concept_signal_flagged.csv");save(results,out/"concept_signal_metrics.csv")
    df=pd.DataFrame(results)
    print(df[df.period.isin(["early","main"])].pivot_table(index="method",columns=["target","period"],values="MAE").round(2).to_string())

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("xls",type=Path);p.add_argument("features",type=Path)
    p.add_argument("systems",type=Path);p.add_argument("out",type=Path);a=p.parse_args()
    h,_=load_history(a.xls,include_early_context=True)
    run(prepare(h),pd.read_csv(a.features),pd.read_csv(a.systems),a.out)

