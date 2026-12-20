"""Build and use a local, audited direction + early concept candidate.

The historical assessment date is not in the dataset. Strict control predictions
do not enable concept features. Conditional scenarios remain explicitly separate.
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from datetime import date
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import HuberRegressor, QuantileRegressor, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from study import KEY, STREAM, EARLY, MAIN, eligible
from pooled_candidate import fit as fit_base
from gpt_candidate import forecast as legacy_forecast
from concept_signal_followup import prior_residual
from clean_features import WORK_FEATURES, NEW, SCORES
from risk_threshold_experiment import fit_bundle
from risk_guarded_candidate import fit_guard
from clean_risk import fit_new, model_scores
from risk_classifier import THRESHOLDS, select_budget
from core import sizes
JOINED=SCORES+WORK_FEATURES
ALLOWED=[KEY,STREAM,*SCORES,*NEW,"verified_early_concept","plan_eligible"]
def fit_correction(residual,columns,kind):
    rows=residual.dropna(subset=columns)
    if len(rows)<20:return None
    y=rows.log_residual.to_numpy()
    if kind=="ridge":
        reg=Ridge(alpha=30,fit_intercept=False)
        center=y.mean()
    elif kind=="median":
        reg=QuantileRegressor(quantile=.5,alpha=.1,fit_intercept=False,solver="highs")
        center=np.median(y)
    elif kind=="huber":
        reg=HuberRegressor(epsilon=1.35,alpha=10,fit_intercept=False,max_iter=1000)
        center=np.median(y)
    else:raise ValueError(kind)
    pipe=make_pipeline(StandardScaler(),reg)
    with warnings.catch_warnings():
        warnings.filterwarnings("error",category=ConvergenceWarning)
        pipe.fit(rows[columns],y-center)
    return {"pipeline":pipe,"columns":columns,"n":len(rows),"kind":kind}


def fit_points(data,cut):
    past=data[data.finish.lt(cut)].copy()
    trains={target:eligible(past,target).reset_index(drop=True) for target in ("hours","days")}
    assert all(tr.finish.lt(cut).all() for tr in trains.values())
    base=fit_base(trains["hours"],trains["days"],cut,40)
    corrections={}
    for target,train in trains.items():
        relevant=train.verified_early_concept|train.plan_eligible
        res=prior_residual(train,train.loc[relevant],target)
        sem=res[res.verified_early_concept]
        plan=res[res.plan_eligible]
        joint=plan[plan.verified_early_concept]
        corrections[target]={
            "semantics":fit_correction(sem,SCORES,"ridge") if target=="hours" else None,
            "joint":fit_correction(joint,JOINED,"median" if target=="hours" else "huber"),
            "plan_only":fit_correction(plan,NEW,"ridge"),
        }
    return {"baseline":base,"corrections":corrections,
            "train_counts":{k:len(v) for k,v in trains.items()}}


def fit_candidate(data,cut):
    bundle={"version":"clean-candidate-2026-12-20","cutoff":str(cut),
            "point":fit_points(data,cut),"risk":fit_bundle(data,cut),
            "guard":fit_guard(data,cut),"risk_pairs":fit_new(data,cut),
            "review_budget":.4,"risk_strategy":"joint_ordinal50"}
    # Single-initiative alerts use the historical training-score percentile.
    # Batch inference instead recomputes an exact 40% expert-review queue.
    bundle["single_risk_thresholds"]={}
    past=data[data.finish.lt(cut)]
    for idx,(indicator,(target,_,_)) in enumerate(THRESHOLDS.items()):
        rows=eligible(past,target)
        bundle["single_risk_thresholds"][indicator]={
            name:select_budget(p,.4,20261222+idx)[1]
            for name,(p,_) in risk_predictions(bundle,rows,indicator).items()}
    return bundle


def normalize_boolean(values):
    return values.astype("string").str.strip().str.lower().isin(["true","1","да","yes"])


def inference_frame(rows):
    if STREAM not in rows:raise ValueError("Missing initiator direction")
    x=rows.reindex(columns=ALLOWED).copy()
    if KEY not in rows:x[KEY]=[f"LOCAL-{i+1:03d}" for i in range(len(x))]
    if x[KEY].isna().any() or not x[KEY].is_unique:raise ValueError("Missing or repeated Key")
    x[STREAM]=x[STREAM].fillna("").astype(str).map(lambda value:" ".join(value.split()))
    for col in SCORES+NEW:
        x[col]=pd.to_numeric(x[col],errors="coerce")
    valid_scores=x[SCORES].isin([0,1,2]).all(axis=1)
    x["verified_early_concept"]=normalize_boolean(x["verified_early_concept"])&valid_scores
    x.loc[~x.verified_early_concept,SCORES]=np.nan
    bounds={"entity_breadth":(0,8),"work_breadth":(0,11),"new_vs_existing":(-1,1),
            "actor_breadth":(0,5),"flow_breadth":(0,5)}
    valid_plan=np.ones(len(x),bool)
    for col in NEW:
        low,high=bounds.get(col,(0,1))
        v=x[col]
        valid_plan&=(v.notna()&v.between(low,high)&v.mod(1).eq(0)).to_numpy()
    x["plan_eligible"]=normalize_boolean(x.plan_eligible)&valid_plan
    x.loc[~x.plan_eligible,NEW]=np.nan
    return x


def apply_correction(model,base,rows,eligible_mask):
    p=base.copy()
    mask=np.asarray(eligible_mask,dtype=bool).copy()
    if model is None:return p,np.zeros(len(rows),bool)
    mask&=rows[model["columns"]].notna().all(axis=1).to_numpy()
    if mask.any():
        shift=np.clip(model["pipeline"].predict(rows.loc[mask,model["columns"]]),-np.log(1.7),np.log(1.7))
        p[mask]=np.maximum(0,np.expm1(np.log1p(base[mask])+shift))
    return p,mask


def point_predictions(bundle,rows):
    x=inference_frame(rows)
    h,d=legacy_forecast({"baseline":bundle["point"]["baseline"],"correction":None},x[[KEY,STREAM]])
    output={}
    semantic_mask=x.verified_early_concept.to_numpy()
    plan_mask=x.plan_eligible.to_numpy()
    for target,base in (("hours",h),("days",d)):
        fit=bundle["point"]["corrections"][target]
        current,sem_mask=apply_correction(fit["semantics"],base,x,semantic_mask)
        plan,plan_applied=apply_correction(fit["plan_only"],base,x,plan_mask)
        combined,joint_mask=apply_correction(fit["joint"],base,x,semantic_mask&plan_mask)
        joint=current.copy()
        joint[joint_mask]=combined[joint_mask]
        # Independent experimental route: if no semantic ratings exist, the
        # type-only correction can be applied on a verified early plan.
        routed=joint.copy()
        route_mask=plan_applied&~semantic_mask
        routed[route_mask]=plan[route_mask]
        output[target]={"direction":(base,np.ones(len(x),bool)),
                        "clean_semantics":(current,sem_mask),"clean_joint":(joint,joint_mask),
                        "clean_routed":(routed,joint_mask|route_mask),
                        "plan_only":(plan,plan_applied)}
    return output


def risk_predictions(bundle,rows,indicator):
    x=inference_frame(rows)
    scores=model_scores(bundle["risk"],bundle["guard"],bundle["risk_pairs"],x,indicator)
    prior=scores["current"][0]
    joint,mask=scores["joint_ordinal50"]
    plan,plan_mask=scores["plan_ordinal25"]
    routed=joint.copy()
    route_mask=plan_mask&~x.verified_early_concept.to_numpy()
    routed[route_mask]=plan[route_mask]
    return {"clean_semantics":(prior,np.zeros(len(x),bool)),
            "clean_joint":(joint,mask),"clean_routed":(routed,mask|route_mask)}



def load_clean_history(xls, features_file):
    from study import load_history, prepare
    history, control = load_history(xls, include_early_context=True)
    data = prepare(history)
    features = pd.read_csv(features_file, dtype={KEY:str})
    allowed = [KEY,"version_date","semantic_version_date","verified_early_concept","plan_eligible",*SCORES,*NEW]
    features = features[allowed]
    if not features[KEY].is_unique or not set(features[KEY]).issubset(data[KEY]):
        raise ValueError("Feature records must be unique historical keys")
    data = data.merge(features,on=KEY,how="left",validate="one_to_one")
    start = data.start.dt.normalize()
    semantic_date = pd.to_datetime(data.semantic_version_date,errors="coerce")
    plan_date = pd.to_datetime(data.version_date,errors="coerce")
    semantic = normalize_boolean(data.verified_early_concept)&semantic_date.lt(start)
    plan = normalize_boolean(data.plan_eligible)&(start-plan_date).dt.days.ge(7)
    data.loc[~semantic,SCORES] = np.nan
    data.loc[~plan,NEW] = np.nan
    data["verified_early_concept"] = semantic & data[SCORES].isin([0,1,2]).all(axis=1)
    data["plan_eligible"] = plan & data[NEW].notna().all(axis=1)
    return data, control


def predict_csv(bundle, source, destination, confirm_early=False):
    rows = pd.read_csv(source,dtype={KEY:str})
    if not confirm_early:
        rows = rows.assign(verified_early_concept=False,plan_eligible=False)
    else:
        assessment = pd.to_datetime(rows["assessment_date"],errors="coerce").dt.normalize()
        version = pd.to_datetime(rows["version_date"],errors="coerce").dt.normalize()
        known = assessment.notna() & version.notna() & version.le(assessment)
        semantic = normalize_boolean(rows.get("verified_early_concept",pd.Series(False,index=rows.index)))
        plan = normalize_boolean(rows.get("plan_eligible",pd.Series(False,index=rows.index)))
        rows = rows.assign(verified_early_concept=semantic&known,plan_eligible=plan&known&(assessment-version).dt.days.ge(7))
    points=point_predictions(bundle,rows)
    result=inference_frame(rows)[[KEY,STREAM]].copy()
    h,hm=points["hours"]["clean_routed"];d,dm=points["days"]["clean_routed"]
    result["Трудозатраты, ч"]=h.round(2)
    result["Длительность, дни"]=d.round(2)
    result["Размер"]=sizes(h)
    result["hours_correction"]=hm
    result["days_correction"]=dm
    for idx,indicator in enumerate(THRESHOLDS):
        scores,_=risk_predictions(bundle,rows,indicator)["clean_routed"]
        result[indicator+"_score"]=scores
        if len(result)>1:
            result[indicator+"_review"]=select_budget(scores,.4,20261222+idx)[0]
        else:
            result[indicator+"_review"]=scores>=bundle["single_risk_thresholds"][indicator]["clean_routed"]
    result.to_csv(destination,index=False,encoding="utf-8-sig")
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="command",required=True)
    build=sub.add_parser("build")
    build.add_argument("xls",type=Path);build.add_argument("features",type=Path);build.add_argument("model",type=Path)
    pred=sub.add_parser("predict")
    pred.add_argument("model",type=Path);pred.add_argument("input",type=Path);pred.add_argument("output",type=Path)
    pred.add_argument("--confirm-early",action="store_true")
    args=parser.parse_args()
    with threadpool_limits(limits=2):
        if args.command=="build":
            data,_=load_clean_history(args.xls,args.features)
            joblib.dump(fit_candidate(data,MAIN),args.model)
        else:
            predict_csv(joblib.load(args.model),args.input,args.output,args.confirm_early)
