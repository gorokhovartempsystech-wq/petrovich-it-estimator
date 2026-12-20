"""Оценка риска календарной длительности с правым цензурированием на дату среза."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score,average_precision_score
from study import STREAM,ROUNDS,load_history,prepare,subsets,eligible,save
from risk_classifier import REVIEW_BUDGETS,select_budget,flags_record,rates_fit,rates_predict

def snapshot(source,cut):
    # Имитация сведений, доступных на дату среза: работа завершена или продолжается.
    # Будущие даты завершения и фактические сроки исключены из оценки.
    started=source.loc[source.start.lt(cut),[STREAM,"start","finish"]].copy()
    started["event"]=started.finish.lt(cut)
    observed=started.finish.where(started.event,cut)
    started["elapsed"]=(observed-started.start).dt.total_seconds()/86400
    assert started.elapsed.ge(0).all()
    return started[[STREAM,"start","event","elapsed"]]

def km_survival(times,event,weights,horizon):
    # P(T ≥ горизонт) — произведение 1 − d_t/n_t по наблюдаемым завершениям до горизонта.
    order=np.argsort(times,kind="stable")
    t=np.asarray(times)[order];e=np.asarray(event,dtype=bool)[order];w=np.asarray(weights,dtype=float)[order]
    at_risk=np.cumsum(w[::-1])[::-1]
    result=1.
    for value in np.unique(t[e & (t<horizon)]):
        first=np.searchsorted(t,value,side="left")
        last=np.searchsorted(t,value,side="right")
        deaths=w[first:last][e[first:last]].sum()
        if at_risk[first]>0:result*=max(0.,1-deaths/at_risk[first])
    return float(result)

def risk_fit(source,cut,horizon,prior=40,half_life=None):
    s=snapshot(source,cut)
    weights=np.ones(len(s)) if half_life is None else np.exp2(-(cut-s.start).dt.total_seconds().to_numpy()/86400/half_life)
    s=s.assign(weight=weights)
    times=s.elapsed.to_numpy();events=s.event.to_numpy()
    base=km_survival(times,events,weights,horizon)
    stats={}
    pseudo=prior*weights/weights.sum()
    for stream,p in s.groupby(STREAM):
        stats[stream]=km_survival(np.r_[times,p.elapsed.to_numpy()],np.r_[events,p.event.to_numpy()],
            np.r_[pseudo,p.weight.to_numpy()],horizon)
    return {"base":base,"groups":stats,"observed":len(s),"completed":int(s.event.sum()),
            "right_censored":int((~s.event).sum()),"censored_beyond_horizon":int((~s.event&s.elapsed.ge(horizon)).sum())}

def matured_fit(source,cut,horizon,prior=40):
    # Для зрелых выборок статус на горизонте известен на дату среза.
    s=snapshot(source,cut)
    t=s[s.start.le(cut-pd.Timedelta(days=horizon))].copy()
    positive=t.elapsed.ge(horizon)
    base=float(positive.mean())
    stats={}
    for stream,p in t.assign(y=positive).groupby(STREAM):
        stats[stream]=float((p.y.sum()+prior*base)/(len(p)+prior))
    return {"base":base,"groups":stats,"matured_N":len(t)}


def empirical_rank(values,reference):
    ordered=np.sort(np.asarray(reference))
    return (np.searchsorted(ordered,values,side="left")+np.searchsorted(ordered,values,side="right"))/(2*len(ordered))

def run(h,out):
    records=[];scores=[];splits=[];model_main={}
    for pi,(period,cut,cap,end) in enumerate(ROUNDS):
        source=h if cap is None else h[h.finish.lt(cap)]
        t,v=subsets(h,cut,cap,end)
        tr,va=eligible(t,"days"),eligible(v,"days")
        for i,bound in enumerate((90,180)):
            y=va.y_true.ge(bound).to_numpy()
            horizon=bound-.5 # Сохранённая целевая величина округлена до календарных дней.
            mods={"previous_stream_risk":rates_fit(tr,bound,cut),
                  "survival_pooled40":risk_fit(source,cut,horizon),
                  "survival_decay365":risk_fit(source,cut,horizon,40,365),
                  "survival_decay730":risk_fit(source,cut,horizon,40,730),
                  "matured_start_cohort":matured_fit(source,cut,horizon)}
            # Проверяем инвариантность модели к будущим датам завершения.
            changed=source.copy()
            changed.loc[changed.finish.ge(cut),"finish"]=cut+pd.Timedelta(days=999)
            test=risk_fit(changed,cut,horizon)
            assert test==mods["survival_pooled40"]
            s=mods["survival_pooled40"]
            splits.append(dict(period=period,indicator=f"days_{bound}",observed=s["observed"],
                 completed=s["completed"],right_censored=s["right_censored"],
                 censored_beyond_horizon=s["censored_beyond_horizon"],
                 survival_global=s["base"],completed_only_global=mods["previous_stream_risk"]["base"]))
            pred={name:rates_predict(model,va) for name,model in mods.items()}
            if bound==180:
                # Объединяем распространённый риск и цензурированный редкий риск по рангу.
                broad=rates_fit(tr,90,cut)
                rare=mods["survival_pooled40"]
                rrank=empirical_rank(pred["survival_pooled40"],rates_predict(rare,tr))
                brank=empirical_rank(rates_predict(broad,va),rates_predict(broad,tr))
                pred["survival_broad_mean_rank"]=.5*(rrank+brank)
                pred["survival_broad_max_rank"]=np.maximum(rrank,brank)
                mods["broader_completed_risk"]=broad
                mods["rank_reference_rare"]=rates_predict(rare,tr).tolist()
                mods["rank_reference_broad"]=rates_predict(broad,tr).tolist()
            if period=="main":model_main[f"days_{bound}"]=mods
            for method,p in pred.items():
                base=dict(period=period,indicator=f"days_{bound}",method=method,cohort="all")
                scores.append({**base,"N":len(y),"actual_positive":int(y.sum()),
                    "auc":roc_auc_score(y,p) if y.any() and (~y).any() else np.nan,
                    "AP":average_precision_score(y,p) if y.any() else np.nan})
                for budget in REVIEW_BUDGETS:
                    flag,threshold=select_budget(p,budget,20261222+pi*100+i)
                    records.append(flags_record(y,p,flag,threshold,{**base,"budget":budget}))
    save(records,out/"survival_review_budget.csv")
    save(scores,out/"survival_metrics.csv")
    save(splits,out/"survival_asof_counts.csv")
    (out/"survival_risk_models.json").write_text(json.dumps(model_main,ensure_ascii=False,indent=2),encoding="utf-8")
    d=pd.DataFrame(records);s=d[(d.period.isin(["early","main"]))&(d.budget==.4)]
    print(s.pivot_table(index=["indicator","method"],columns="period",values="tp").to_string())
    print(pd.DataFrame(scores).query("period in ['early','main']").pivot_table(index=["indicator","method"],columns="period",values="auc").round(3).to_string())

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("xls",type=Path);p.add_argument("out",type=Path);a=p.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    h,_=load_history(a.xls,include_early_context=True)
    run(prepare(h),a.out)

