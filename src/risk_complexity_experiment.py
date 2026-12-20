"""Временное исследование поправок риска по независимо извлечённым ранним концепциям."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from study import EARLY, MAIN, KEY, STREAM, load_history, prepare, subsets, eligible, save
from gpt_semantic_eval import SCORES
from risk_threshold_experiment import fit_bundle, known_labels, counts
from risk_classifier import THRESHOLDS, clipped, select_budget, flags_record
from selected_risk_model import predict_risk


MARKERS = ["marker_"+k for k in ("integration", "dependency", "branching", "security", "rollout",
                                "automation", "data", "validation", "report", "ui")]
BUDGETS = (.20, .25, .30, .35, .40)


def load_inputs(xls, labels_file, markers_file):
    h, c = load_history(xls, include_early_context=True)
    labels = pd.read_csv(labels_file).fillna({"excluded_reason": ""})
    excluded = set(labels.loc[labels.excluded_reason.ne(""),KEY])
    labels = labels.loc[~labels.Key.isin(excluded), [KEY,*SCORES]]
    marks = pd.read_csv(markers_file)
    marks = marks.loc[marks.safe_words.ge(20) & ~marks.Key.isin(excluded)]
    marks = marks.rename(columns={k.removeprefix("marker_"):k for k in MARKERS})[[KEY,*MARKERS]]
    x = prepare(h).merge(labels,on=KEY,how="left",validate="one_to_one").merge(marks,on=KEY,how="left",validate="one_to_one")
    x["verified_early_concept"] = x[SCORES].notna().all(axis=1)
    return x, c


def pipe(columns, regression=False):
    transform = [("stream", OneHotEncoder(handle_unknown="ignore"), [STREAM])]
    if columns:
        transform.append(("concept", StandardScaler(), columns))
    estimator = Ridge(alpha=30) if regression else LogisticRegression(C=.25,max_iter=500)
    return make_pipeline(ColumnTransformer(transform), estimator)


def fit_pair(rows, y, cols, regression=False):
    mask = rows[cols].notna().all(axis=1).to_numpy()
    x, y = rows.loc[mask], np.asarray(y)[mask]
    if len(x)<20 or (not regression and (y.sum()<3 or (~y.astype(bool)).sum()<3)):
        return None
    return (pipe([],regression).fit(x,y), pipe(cols,regression).fit(x,y), len(x))


def pair_delta(pair, rows, cols, regression=False):
    delta=np.zeros(len(rows)); active=rows[cols].notna().all(axis=1).to_numpy()
    if pair is None or not active.any():
        return delta, np.zeros(len(rows),bool)
    baseline, extended, _ = pair
    x=rows.loc[active]
    if regression:
        delta[active]=2*(extended.predict(x)-baseline.predict(x))
    else:
        delta[active]=extended.decision_function(x)-baseline.decision_function(x)
    return np.clip(delta,-2,2), active


def fit_corrections(data, cut):
    work={}
    for target, bounds in [("days",(45,90,180)),("hours",(40,80,160,320))]:
        work[target]={}
        for label, cols in [("semantic",SCORES),("markers",MARKERS)]:
            pairs={}
            for bound in bounds:
                rows,y=known_labels(data,target,bound,cut)
                pairs[bound]=fit_pair(rows,y,cols)
            completed = eligible(data[data.finish.lt(cut)],target)
            severity = fit_pair(completed,np.log1p(completed.y_true),cols,True)
            work[target][label]=(pairs,severity,cols)
    return work


def combine(parts):
    total=np.sum([p[0] for p in parts],axis=0); n=np.sum([p[1] for p in parts],axis=0)
    return np.divide(total,n,out=np.zeros_like(total),where=n>0), n>0


def score_candidates(bundle, corrections, rows, name):
    target,bound,_=THRESHOLDS[name]
    current=predict_risk(bundle,rows)[name]
    base=predict_risk(bundle,rows.assign(verified_early_concept=False))[name]
    sig={}
    for label,(pairs,severity,cols) in corrections[target].items():
        sig[label+"_direct"]=pair_delta(pairs[bound],rows,cols)
        # Связанные меньшие пороги объединяют информацию.
        # Для 320 часов и 180 дней это позволяет использовать более частые события.
        relevant=[pair_delta(p,rows,cols) for b,p in pairs.items() if b<=bound]
        sig[label+"_ordinal"]=combine(relevant)
        sig[label+"_severity"]=pair_delta(severity,rows,cols,True)

    def corrected(signal):
        delta,mask=signal
        result=current.copy()
        result[mask]=expit(logit(clipped(base[mask]))+delta[mask])
        return result

    out={"current":current,"direction_only":base,
            "semantic_direct":corrected(sig["semantic_direct"]),
            "semantic_ordinal":corrected(sig["semantic_ordinal"]),
            "markers_ordinal":corrected(sig["markers_ordinal"]),
            "combined_ordinal":corrected(combine([sig["semantic_ordinal"],sig["markers_ordinal"]])),
            "combined_severity":corrected(combine([sig["semantic_severity"],sig["markers_severity"]]))}
    # Сохраняем существующую смысловую комбинацию для 80 часов и сглаживаем новую поправку.
    out["guarded_semantic"]=.75*current+.25*out["semantic_ordinal"]
    out["guarded_severity"]=.75*current+.25*out["combined_severity"]
    return out


def measure(y,p,budget,seed):
    flag,t=select_budget(p,budget,seed)
    return flags_record(y,p,flag,t,{})


def run(data,out):
    results=[];calibration=[];selected=[];scores=[];coverage=[];frontier=[]
    for period,cut,cap in [("early",EARLY,MAIN),("main",MAIN,None)]:
        # Модель и объём проверки выбираются исключительно по предыдущим временным окнам.
        fold_results=[]
        for fold in pd.date_range("2024-04-01",cut,freq="QS"):
            if fold>=cut or data.finish.lt(fold).sum()<50:continue
            bundle=fit_bundle(data,fold); corrections=fit_corrections(data,fold)
            cohort=data[data.start.ge(fold)&data.start.lt(min(fold+pd.DateOffset(months=3),cut))]
            for idx,(name,(target,bound,_)) in enumerate(THRESHOLDS.items()):
                rows,y=known_labels(cohort,target,bound,cut)
                if not len(rows):continue
                for method,p in score_candidates(bundle,corrections,rows,name).items():
                    for budget in BUDGETS:
                        r=measure(y,p,budget,20261222+idx)
                        fold_results.append(dict(period=period,fold=str(fold),indicator=name,method=method,budget=budget,**r))
        calibration.extend(fold_results)
        aggregate=pd.DataFrame(fold_results).groupby(["indicator","method","budget"],as_index=False)[["expected_tp_at_tie","flags"]].sum()
        bundle=fit_bundle(data,cut); corrections=fit_corrections(data,cut)
        _,val=subsets(data,cut,cap,None)
        for idx,(name,(target,bound,_)) in enumerate(THRESHOLDS.items()):
            rows=eligible(val,target); y=rows.y_true.ge(bound).to_numpy()
            pred=score_candidates(bundle,corrections,rows,name)
            seed=20261222+(100 if period=="main" else 0)+idx
            baseline=measure(y,pred["current"],.4,seed)
            # При одинаковом ожидаемом числе попаданий выбираем меньше предупреждений.
            prior=aggregate[aggregate.indicator.eq(name)].copy()
            old=prior[(prior.method=="current")&(prior.budget==.4)].iloc[0]
            choices=prior[prior.expected_tp_at_tie.ge(old.expected_tp_at_tie-1e-9)]
            # Нулевой результат исходного метода не подтверждает сохранение способности выявлять риск.
            pick=old if old.expected_tp_at_tie<=0 else choices.sort_values(
                ["flags","expected_tp_at_tie","method"],ascending=[True,False,True]).iloc[0]
            selected.append(dict(period=period,indicator=name,method=pick.method,budget=pick.budget,
                prior_old_expected_tp=old.expected_tp_at_tie,prior_selected_expected_tp=pick.expected_tp_at_tie,
                prior_old_flags=int(old["flags"]),prior_selected_flags=int(pick["flags"]),
                **measure(y,pred[pick.method],pick.budget,seed)))
            masks={"all":np.ones(len(rows),bool),"semantic":rows[SCORES].notna().all(axis=1).to_numpy(),
                  "any_concept":(rows[SCORES].notna().all(axis=1)|rows[MARKERS].notna().all(axis=1)).to_numpy()}
            for cohort,mask in masks.items():
                if not mask.any():continue
                yy=y[mask]
                previous,_=select_budget(pred["current"][mask],.4,seed)
                coverage.append(dict(period=period,indicator=name,cohort=cohort,N=len(yy),positive=int(yy.sum())))
                for method,p in pred.items():
                    pp=p[mask]
                    scores.append(dict(period=period,indicator=name,cohort=cohort,method=method,
                        auc=roc_auc_score(yy,pp) if yy.any() and (~yy).any() else np.nan,
                        ap=average_precision_score(yy,pp) if yy.any() else np.nan))
                    for budget in BUDGETS:
                        current_flags,_=select_budget(pp,budget,seed)
                        results.append(dict(period=period,indicator=name,cohort=cohort,method=method,budget=budget,
                            retained_tp=int((yy&previous&current_flags).sum()),
                            lost_tp=int((yy&previous&~current_flags).sum()),
                            new_tp=int((yy&~previous&current_flags).sum()),
                            **measure(yy,pp,budget,seed)))
                    if cohort=="all":
                        # Границу возможностей рассчитываем по фактам проверочной выборки.
                        # Выбор порогов эксплуатации выполняется отдельно.
                        candidates=[counts(yy,pp>=t) for t in np.unique(pp)]
                        matched=[r for r in candidates if r["tp"]>=baseline["tp"]]
                        if baseline["tp"]==0: matched.append(counts(yy,np.zeros(len(yy),bool)))
                        r=min(matched,key=lambda q:(q["fp"],-q["tp"]))
                        frontier.append(dict(period=period,indicator=name,method=method,required_tp=baseline["tp"],**r))
    out.mkdir(parents=True,exist_ok=True)
    for name,rows in [("budget_comparison",results),("calibration_folds",calibration),("selected_policy",selected),
                      ("ranking_metrics",scores),("concept_coverage",coverage),("matched_recall_frontier",frontier)]:
        save(rows,out/(name+".csv"))
    df=pd.DataFrame(results)
    print("Fixed 40% review budget, whole portfolio:")
    print(df.query("cohort=='all' and budget==.4")[["period","indicator","method","tp","fp","expected_tp_at_tie"]].round(2).to_string(index=False))
    print("\nPrior-only selected policy:\n",pd.DataFrame(selected)[["period","indicator","method","budget","tp","fp","expected_tp_at_tie"]].round(2).to_string(index=False))
    print("\nFeature coverage:\n",pd.DataFrame(coverage).to_string(index=False))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ("xls","labels","markers","out"):p.add_argument(arg,type=Path)
    a=p.parse_args(); data,_=load_inputs(a.xls,a.labels,a.markers);run(data,a.out)
