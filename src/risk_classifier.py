"""Временная классификация длительных и трудоёмких работ по направлению и ранним оценкам."""
import argparse
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from scipy.special import expit,logit
from scipy.optimize import minimize
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score,average_precision_score,brier_score_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from study import KEY,STREAM,ROUNDS,MAIN,load_history,prepare,subsets,eligible,save
from gpt_semantic_eval import SCORES,load_labels
from duration_risk import THRESHOLDS
from stream_improve import weighted_median

REVIEW_BUDGETS=(.25,.40,.60)
EPS=1e-4

def clipped(p):
    return np.clip(np.asarray(p,dtype=float),EPS,1-EPS)

def rates_fit(train,bound,cut,prior=40,half_life=None):
    weights=np.ones(len(train)) if half_life is None else np.exp2(-(cut-train.finish).dt.total_seconds().to_numpy()/86400/half_life)
    y=train.y_true.ge(bound).to_numpy(dtype=float)
    rate=(y@weights)/weights.sum()
    groups={}
    for stream,part in train.assign(w=weights,positive=y).groupby(STREAM):
        n=part.w.sum()
        groups[stream]=float((np.dot(part.w,part.positive)+prior*rate)/(n+prior))
    return {"base":float(rate),"groups":groups}

def rates_predict(model,rows):
    return rows[STREAM].map(model["groups"]).fillna(model["base"]).to_numpy()

def stream_logistic_fit(train,bound,balanced=False):
    y=train.y_true.ge(bound).astype(int)
    if y.nunique()!=2:return {"base":float(y.mean())}
    pipe=make_pipeline(OneHotEncoder(handle_unknown="ignore"),LogisticRegression(C=.5,
        class_weight="balanced" if balanced else None,max_iter=500))
    pipe.fit(train[[STREAM]],y)
    return {"pipeline":pipe,"base":float(y.mean()),"known":train[STREAM].unique().tolist()}

def stream_logistic_predict(model,rows):
    p=np.full(len(rows),model["base"])
    if "pipeline" in model:
        mask=rows[STREAM].isin(model["known"])
        if mask.any():p[mask.to_numpy()]=model["pipeline"].predict_proba(rows.loc[mask,[STREAM]])[:,1]
    return p

def risk_base_models(train,bound,cut,target):
    # Для редкой цели используем связанный более частый порог как дополнительный сигнал.
    # Результат используется как ранг риска редкого события.
    lower=90 if target=="days" else 80
    return {"stream_prior40":rates_fit(train,bound,cut),
        "stream_decay180":rates_fit(train,bound,cut,40,180),
        "stream_decay365":rates_fit(train,bound,cut,40,365),
        "stream_decay730":rates_fit(train,bound,cut,40,730),
        "stream_prior10":rates_fit(train,bound,cut,10),
        "stream_logistic":stream_logistic_fit(train,bound,False),
        "stream_logistic_balanced":stream_logistic_fit(train,bound,True),
        "stream_broader_tail":rates_fit(train,lower,cut)}

def base_predict(models,rows):
    return {name:(stream_logistic_predict(model,rows) if name.startswith("stream_logistic")
       else rates_predict(model,rows)) for name,model in models.items()}


def empirical_rank(values,reference):
    ordered=np.sort(np.asarray(reference))
    return (np.searchsorted(ordered,values,side="left")+np.searchsorted(ordered,values,side="right"))/(2*len(ordered))

def fit_scored_logistic(train,bound,include_stream=True,balanced=False):
    y=train.y_true.ge(bound).astype(int)
    if len(train)<20 or y.nunique()!=2:return None
    cols=[("gpt",StandardScaler(),SCORES)]
    if include_stream:cols.insert(0,("stream",OneHotEncoder(handle_unknown="ignore"),[STREAM]))
    pipe=make_pipeline(ColumnTransformer(cols),LogisticRegression(C=.5,max_iter=500,
        class_weight="balanced" if balanced else None))
    pipe.fit(train,y)
    return {"pipeline":pipe,"prevalence":float(y.mean()),"balanced":balanced}


def predict_scored(model,val):
    p=model["pipeline"].predict_proba(val)[:,1]
    if model["balanced"]:
        # После обучения сбалансированного классификатора восстанавливаем исходное соотношение классов.
        p=expit(logit(clipped(p))+logit(clipped([model["prevalence"]]))[0])
    return p


def semantic_odds_fit(train,bound):
    if len(train)<20:return None
    y=train.y_true.ge(bound).astype(int)
    if y.nunique()!=2:return None
    z=train.assign(total=train[SCORES].sum(axis=1),positive=y)
    base=float(y.mean());stats=z.groupby("total").positive.agg(["sum","size"])
    rates=(stats["sum"]+15*base)/(stats["size"]+15)
    return {"base":base,"groups":rates.to_dict()}


def semantic_odds_predict(model,rows,baseline):
    p=np.asarray(baseline,dtype=float).copy()
    if model is not None:
        mask=rows[SCORES].notna().all(axis=1).to_numpy()
        if mask.any():
            total=rows.loc[mask,SCORES].sum(axis=1)
            q=total.map(model["groups"]).fillna(model["base"]).to_numpy()
            shift=logit(clipped(q))-logit(clipped([model["base"]]))[0]
            p[mask]=expit(logit(clipped(p[mask]))+np.clip(shift,-2,2))
    return p

def offset_train(full,labeled,cut,bound):
    """Обучить регуляризованную поправку логарифма шансов на прошлых оценках по направлению."""
    rows=[];targets=[];offset=[]
    for _,r in labeled.iterrows():
        past=full[full.finish.lt(r.start)]
        if len(past)<40:continue
        model=rates_fit(past,bound,r.start)
        p=model["groups"].get(r[STREAM],model["base"])
        rows.append(r[SCORES].to_numpy(dtype=float))
        targets.append(float(r.y_true>=bound));offset.append(logit(clipped([p]))[0])
    if len(rows)<20 or len(set(targets))<2:return None
    x=np.array(rows);y=np.array(targets);z=np.array(offset)
    scaler=StandardScaler().fit(x);x=scaler.transform(x)
    # Свободный член отключён, чтобы выделить вклад смысловых признаков.
    def objective(beta):
        pred=z+x@beta
        value=np.logaddexp(0,pred).sum()-y@pred+10*(beta@beta)/2
        grad=x.T@(expit(pred)-y)+10*beta
        return float(value),grad
    opt=minimize(objective,np.zeros(3),jac=True,method="BFGS")
    if not opt.success and np.linalg.norm(opt.jac)>1e-4:raise RuntimeError(opt.message)
    return {"scaler":scaler,"coef":opt.x,"n":len(rows)}

def offset_predict(model,rows,baseline):
    p=np.asarray(baseline,dtype=float).copy()
    if model is not None:
        mask=rows[SCORES].notna().all(axis=1).to_numpy()
        if mask.any():
            shift=model["scaler"].transform(rows.loc[mask,SCORES])@model["coef"]
            p[mask]=expit(logit(clipped(p[mask]))+np.clip(shift,-2,2))
    return p

def select_budget(scores,budget,seed):
    """Отобрать ровно K заявок по оценке. При равенстве использовать фиксированный случайный порядок.
    Ожидаемое, минимальное и максимальное число попаданий оценить отдельно.
    """
    k=int(np.ceil(len(scores)*budget))
    rng=np.random.default_rng(seed)
    tie=rng.random(len(scores))
    order=np.lexsort((tie,-np.asarray(scores)))
    flag=np.zeros(len(scores),dtype=bool)
    flag[order[:k]]=True
    threshold=float(scores[order[k-1]])
    return flag,threshold

def flags_record(y,p,flag,threshold,base):
    n=len(y);pos=int(y.sum());k=int(flag.sum());tp=int((flag&y).sum())
    above=p>threshold
    tied=np.isclose(p,threshold,rtol=0,atol=1e-12)
    slots=k-int(above.sum())
    # Равные оценки вблизи порога дают диапазон возможных результатов.
    # Ожидаемое число попаданий вычисляется независимо от ключей и порядка строк.
    within=int((tied&y).sum());ties=int(tied.sum());fixed=int((above&y).sum())
    expected=fixed+slots*within/ties if ties and 0<=slots<=ties else tp
    lower=fixed+max(0,slots-(ties-within)) if ties and 0<=slots<=ties else tp
    upper=fixed+min(slots,within) if ties and 0<=slots<=ties else tp
    return {**base,"N":n,"positive":pos,"flags":k,"tp":tp,"fp":k-tp,"fn":pos-tp,
            "recall":tp/pos if pos else np.nan,"precision":tp/k if k else np.nan,
            "expected_tp_at_tie":expected,"min_tp_at_tie":lower,"max_tp_at_tie":upper,
            "cutoff_score":threshold,"tie_count":ties}

def run(h,labels,out):
    x=h.merge(labels[[KEY,*SCORES]],on=KEY,how="left",validate="one_to_one")
    summary=[];budget_rows=[];thresholds=[];model_artifacts={}
    for pindex,(period,cut,cap,end) in enumerate(ROUNDS):
        t,v=subsets(x,cut,cap,end)
        for i,(name,(target,bound,operating_threshold)) in enumerate(THRESHOLDS.items()):
            train,val=eligible(t,target),eligible(v,target)
            y=val.y_true.ge(bound).to_numpy()
            tr_scores=train[train[SCORES].notna().all(axis=1)]
            va_mask=val[SCORES].notna().all(axis=1).to_numpy()
            models=risk_base_models(train,bound,cut,target)
            pred=base_predict(models,val)
            baseline=pred["stream_prior40"]
            pred["global_prior"]=np.full(len(val),models["stream_prior40"]["base"])
            sem=fit_scored_logistic(tr_scores,bound)
            sem_no_stream=fit_scored_logistic(tr_scores,bound,include_stream=False)
            sem_bal=fit_scored_logistic(tr_scores,bound,include_stream=True,balanced=True)
            for label,model in [("gpt_probability_blend",sem),("gpt_only_blend",sem_no_stream),
                                ("gpt_balanced_blend",sem_bal)]:
                blended=baseline.copy()
                if model is not None and va_mask.any():
                    blended[va_mask]=.5*baseline[va_mask]+.5*predict_scored(model,val.loc[va_mask])
                pred[label]=blended
            semoffset=offset_train(train,tr_scores,cut,bound)
            pred["gpt_logodds_adjustment"]=offset_predict(semoffset,val,baseline)
            odds=semantic_odds_fit(tr_scores,bound)
            pred["gpt_total_odds"]=semantic_odds_predict(odds,val,baseline)
            # Объединяем распространённый и редкий пороговые ранги для исследования редких событий.
            if bound in (180,320):
                # Масштабирование по минимуму и максимуму оценок на обучении.
                br_train=rates_predict(models["stream_broader_tail"],train)
                rare_train=rates_predict(models["stream_prior40"],train)
                def scale(values,reference):
                    lo,hi=np.min(reference),np.max(reference)
                    return np.clip((values-lo)/(hi-lo),0,1) if hi>lo else np.zeros(len(values))
                pred["rare_and_broad_rank"]=.5*scale(baseline,rare_train)+.5*scale(pred["stream_broader_tail"],br_train)
                lower=90 if target=="days" else 80
                broad_model=fit_scored_logistic(tr_scores,lower)
                broad=pred["stream_broader_tail"].copy()
                if broad_model is not None and va_mask.any():
                    broad[va_mask]=.5*broad[va_mask]+.5*predict_scored(broad_model,val.loc[va_mask])
                pred["gpt_broader_tail"]=broad
                broad_odds=semantic_odds_fit(tr_scores,lower)
                broad_with_gpt=semantic_odds_predict(broad_odds,val,pred["stream_broader_tail"])
                rr=empirical_rank(baseline,rare_train)
                br=empirical_rank(broad_with_gpt,br_train)
                pred["rare_gpt_broad_mean_rank"]=.5*(rr+br)
                pred["rare_gpt_broad_max_rank"]=np.maximum(rr,br)
            if period=="main":model_artifacts[name]={"base_models":models,"gpt_logistic":sem,
                "gpt_offset":semoffset,"gpt_only_logistic":sem_no_stream,"gpt_balanced":sem_bal,
                "gpt_total_odds":odds,"cutoff":str(cut),"threshold":bound,"target":target}
            if period=="main" and bound in (180,320):
                model_artifacts[name].update({"broad_gpt_odds":broad_odds,"broad_gpt_model":broad_model,
                    "rare_rank_reference":rare_train,"broad_rank_reference":br_train})
            for cohort,mask in [("all",np.ones(len(val),dtype=bool)),("early_concept",va_mask)]:
                if not mask.any():continue
                yy=y[mask]
                for method,score in pred.items():
                    p=np.asarray(score)[mask];assert np.isfinite(p).all()
                    xbase=dict(period=period,indicator=name,cohort=cohort,method=method)
                    summary.append({**xbase,"N":len(yy),"actual_positive":int(yy.sum()),
                        "train_N":len(train),"gpt_train_N":len(tr_scores),"gpt_val_N":int(va_mask.sum()),
                        "prevalence":yy.mean(),"auc":roc_auc_score(yy,p) if yy.any() and (~yy).any() else np.nan,
                        "AP":average_precision_score(yy,p) if yy.any() else np.nan})
                    for budget in REVIEW_BUDGETS:
                        flag,threshold=select_budget(p,budget,20261222+pindex*100+i)
                        budget_rows.append(flags_record(yy,p,flag,threshold,{**xbase,"budget":budget}))
                    # Прежний фиксированный порог применяем только к оценкам, подобным вероятностям.
                    # Для остальных рангов сравниваем одинаковый объём экспертной проверки.
                    if method not in ("stream_logistic_balanced","rare_and_broad_rank","stream_broader_tail","gpt_broader_tail","rare_gpt_broad_mean_rank","rare_gpt_broad_max_rank"):
                        flag=p>=operating_threshold
                        tp=int((flag&yy).sum());k=int(flag.sum());pos=int(yy.sum())
                        thresholds.append({**xbase,"N":len(yy),"positive":pos,"threshold":operating_threshold,
                            "flags":k,"tp":tp,"fp":k-tp,"fn":pos-tp,"recall":tp/pos if pos else np.nan,
                            "precision":tp/k if k else np.nan})
    save(summary,out/"risk_classification_metrics.csv")
    save(budget_rows,out/"risk_review_budget.csv")
    save(thresholds,out/"risk_fixed_threshold.csv")
    joblib.dump(model_artifacts,out/"risk_candidates.joblib",compress=3)
    print("Fixed 40% review budget (all historical validation rows):")
    d=pd.DataFrame(budget_rows)
    shown=d[(d.period.isin(["early","main"]))&(d.cohort=="all")&(d.budget==.4)]
    print(shown.pivot_table(index=["indicator","method"],columns="period",values="tp").to_string())

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("xls",type=Path);p.add_argument("labels",type=Path);p.add_argument("out",type=Path);a=p.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    h,_=load_history(a.xls,include_early_context=True)
    run(prepare(h),load_labels(a.labels),a.out)

