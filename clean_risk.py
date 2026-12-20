"""Separate risk classification using verified early work-type and scope features."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import joblib
from scipy.special import expit,logit
from sklearn.metrics import average_precision_score,roc_auc_score
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import QuantileRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from threadpoolctl import threadpool_limits

from clean_features import SCORES, NEW, COMPACT
from study import STREAM, eligible
from risk_threshold_experiment import known_labels
from risk_guarded_candidate import predict_guarded
from risk_complexity_experiment import pipe, combine
from risk_classifier import THRESHOLDS, clipped
RELATED={"days":(45,90,180),"hours":(40,80,160,320)}
FEATURES={"type":NEW,"scope":COMPACT}
BUDGETS=(.30,.40)


def fit_pair_new(data,cut,target,bound,base_cols,extra_cols):
    # A mature outcome is used only if observable as of the fitting cut.
    rows,y=known_labels(data,target,bound,cut)
    cols=base_cols+extra_cols
    mask=rows[cols].notna().all(axis=1).to_numpy() & rows.plan_eligible.to_numpy()
    x=rows.loc[mask]
    z=np.asarray(y,dtype=bool)[mask]
    if len(x)<20 or z.sum()<3 or (~z).sum()<3:
        return None
    return {"base":pipe(base_cols).fit(x,z),"extended":pipe(cols).fit(x,z),"cols":cols,
            "n":len(x),"positives":int(z.sum()),"negatives":int((~z).sum())}


def fit_tail_pair(data,cut,target,base_cols,extra_cols):
    # A continuous upper-quantile proxy can learn work severity even when
    # the number of actual threshold crossings is too small for classification.
    rows=eligible(data[data.finish.lt(cut)],target)
    cols=base_cols+extra_cols
    x=rows.loc[rows[cols].notna().all(axis=1)&rows.plan_eligible]
    if len(x)<20:return None
    y=np.log1p(x.y_true)
    def model(columns):
        steps=[("stream",OneHotEncoder(handle_unknown="ignore"),[STREAM])]
        if columns:steps.append(("concept",StandardScaler(),columns))
        return make_pipeline(ColumnTransformer(steps),QuantileRegressor(quantile=.75,alpha=.1,solver="highs"))
    return {"base":model(base_cols).fit(x,y),"extended":model(cols).fit(x,y),"cols":cols,
            "n":len(x),"positives":0,"negatives":0,"kind":"tail"}


def fit_new(data,cut):
    pairs={}
    for target,bounds in RELATED.items():
        for variant,context,extra in [("plan_only",[],NEW),("joint_type",SCORES,NEW),("joint_scope",SCORES,COMPACT)]:
            pairs[(target,variant)]={b:fit_pair_new(data,cut,target,b,context,extra) for b in bounds}
            pairs[(target,variant)]["tail"]=fit_tail_pair(data,cut,target,context,extra)
    return pairs


def delta(pair,rows):
    change=np.zeros(len(rows))
    use=np.zeros(len(rows),bool)
    if pair is None:return change,use
    use=rows.plan_eligible.to_numpy()&rows[pair["cols"]].notna().all(axis=1).to_numpy()
    if use.any():
        subset=rows.loc[use]
        if pair.get("kind")=="tail":
            change[use]=2*(pair["extended"].predict(subset)-pair["base"].predict(subset))
        else:
            change[use]=pair["extended"].decision_function(subset)-pair["base"].decision_function(subset)
    return np.clip(change,-2,2),use


def adjust(current,signal,weight):
    difference,mask=signal
    result=current.copy()
    # For 180-day outcomes this is a bounded prioritization rank, not a probability.
    adjusted=expit(logit(clipped(current[mask]))+difference[mask])
    result[mask]=(1-weight)*current[mask]+weight*adjusted
    return result,mask


def model_scores(bundle,guard,pairs,rows,indicator):
    target,bound,_=THRESHOLDS[indicator]
    _,old,_=predict_guarded(bundle,guard,rows)
    base=old[indicator]
    signals={}
    for variant in ("plan_only","joint_type","joint_scope"):
        fitted=pairs[(target,variant)]
        signals[(variant,"direct")]=delta(fitted.get(bound),rows)
        related=[delta(p,rows) for b,p in fitted.items() if isinstance(b,int) and b<=bound]
        signals[(variant,"ordinal")]=combine(related)
        signals[(variant,"tail")]=delta(fitted.get("tail"),rows)
    plan_delta,plan_mask=signals[("plan_only","ordinal")]
    joint_delta,joint_mask=signals[("joint_type","ordinal")]
    # Use the joint incremental correction when possible; otherwise use the plan-only pair.
    router=(np.where(joint_mask,joint_delta,plan_delta),joint_mask|plan_mask)
    out={"current":(base,np.zeros(len(rows),bool)),
         "plan_ordinal25":adjust(base,signals[("plan_only","ordinal")],.25),
         "joint_direct25":adjust(base,signals[("joint_type","direct")],.25),
         "joint_ordinal25":adjust(base,signals[("joint_type","ordinal")],.25),
         "joint_ordinal50":adjust(base,signals[("joint_type","ordinal")],.50),
         "scope_ordinal25":adjust(base,signals[("joint_scope","ordinal")],.25),
         "router_ordinal25":adjust(base,router,.25),
         "joint_positive50":adjust(base,(np.maximum(joint_delta,0),joint_mask),.50),
         "joint_tail25":adjust(base,signals[("joint_type","tail")],.25),
         "joint_tail50":adjust(base,signals[("joint_type","tail")],.50),
         "joint_ordinal_tail50":adjust(base,combine([signals[("joint_type","ordinal")],signals[("joint_type","tail")]]),.50)}
    return out


