"""Independent, local exploration on the historical Excel; no final-target access."""
import argparse
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, mannwhitneyu
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits

SOURCE = Path(__file__).resolve().parent
sys.path.insert(0, str(SOURCE))
from team_assembly import (EARLY, MAIN, KEY, STREAM, LEAD, SYSTEMS, SYSTEM_COUNT,
    load_history, add_early_features, fit_group_median, forecast_hours,
    fit_candidates, predict, normalize_stream)
from core import sizes
from audit import size_codes

INITIAL = "Размер (заявленный на старте)"
FINAL = "Размер итоговый"
TEXT = "Summary"
CUSTOMER = "Заказчик"
ANALYST = "Аналитик ини / исполнитель задачи"
EXECUTOR = "Команда исполнитель"
GROUP = [STREAM, LEAD, "system_band"]
SIMPLE = [STREAM, LEAD, "system_band"]
NUMERIC = ["title_chars", "title_words", "title_digits"]
ROUNDS = [("early", EARLY, MAIN, None), ("main", MAIN, None, None)]
for start in ("2025-01-01","2025-04-01","2025-07-01","2025-10-01","2026-01-01","2026-04-01","2026-05-01"):
    cut = pd.Timestamp(start)
    ROUNDS.append((start, cut, None, cut + pd.Timedelta(days=90)))


def prepare(h):
    x = add_early_features(h)
    for col in [INITIAL, FINAL, CUSTOMER, ANALYST, EXECUTOR, TEXT]:
        x[col] = normalize_stream(x[col])
    x["system_band"] = pd.cut(x[SYSTEM_COUNT], [0,1,3,np.inf],
        labels=["1","2–3","4+"]).astype("string").fillna("unknown").astype(str)
    x["system_signature"] = x[SYSTEMS].fillna("").map(
        lambda v: "|".join(sorted({a.strip().casefold() for a in v.split(",") if a.strip()})))
    x["title_chars"] = x[TEXT].str.len()
    x["title_words"] = x[TEXT].str.split().str.len()
    x["title_digits"] = x[TEXT].str.count(r"\d")
    x["team_diff"] = x[STREAM].ne(x[LEAD])
    return x


def save(df, dest):
    pd.DataFrame(df).to_csv(dest, index=False, encoding="utf-8-sig")


def diagnostics(h, control, full_raw, out):
    pos = h[h.hours.gt(0)].copy()
    known = pos[pos[INITIAL].ne("")].copy()
    known["initial_code"] = size_codes(known[INITIAL])
    known["recorded_code"] = size_codes(known[FINAL])
    known["hours_code"] = size_codes(sizes(known.hours))
    def size_stats(df):
        return dict(n=len(df),
            equal_recorded=int((df.initial_code == df.recorded_code).sum()),
            initial_under_recorded=int((df.initial_code < df.recorded_code).sum()),
            initial_over_recorded=int((df.initial_code > df.recorded_code).sum()),
            equal_hours=int((df.initial_code == df.hours_code).sum()),
            initial_under_hours=int((df.initial_code < df.hours_code).sum()),
            initial_over_hours=int((df.initial_code > df.hours_code).sum()),
            median_hours=float(df.hours.median()))
    summaries = [{"subset":"all", **size_stats(known)}]
    for name,p in known.groupby(INITIAL):
        summaries.append({"subset":name, **size_stats(p)})
    save(summaries, out/"initial_size_quality.csv")
    pd.crosstab(known[INITIAL], known[FINAL]).to_csv(out/"initial_recorded_confusion.csv", encoding="utf-8-sig")
    pd.crosstab(known[INITIAL], sizes(known.hours)).to_csv(out/"initial_hours_confusion.csv", encoding="utf-8-sig")

    def signatures(columns, name):
        groups = [part for _,part in pos.groupby(columns) if len(part)>=2]
        n = len(pos)
        same = sum(map(len,groups))
        varying = [p for p in groups if p.hours.max() >= 3*p.hours.min()]
        mixed = [p for p in groups if p.hours.min()<80<=p.hours.max()]
        # Same-sample conditional optimum for the observed groups, not expected generalization.
        loss = sum(np.abs(p.hours-p.hours.median()).sum() for p in groups)
        deltas = [abs(float(p.hours.max()-p.hours.min())) for p in groups]
        r = [float(p.hours.max()/p.hours.min()) for p in groups]
        return dict(signature=name,group_count=len(groups),rows_repeated=same,total=n,
            groups_threefold=len(varying),rows_in_threefold=sum(map(len,varying)),
            groups_cross_80=len(mixed),rows_cross_80=sum(map(len,mixed)),
            same_input_oracle_mae=loss/same,median_group_range=float(np.median(deltas)),
            median_group_ratio=float(np.median(r)))
    result = [signatures([STREAM,LEAD,"system_band"],"model_group"),
              signatures([STREAM,LEAD,"system_signature"],"exact_system_set")]
    save(result,out/"signature_dispersion.csv")

    times = (h.finish-h.start).dt.total_seconds()/86400
    delta = h.days-times
    summary = dict(history_n=len(h),control_n=len(control),positive_hours=len(pos),
        control_initial_present=int(full_raw.loc[full_raw["выборка для финала"].notna(),INITIAL].notna().sum()),
        initial_present=int(h[INITIAL].ne("").sum()),positive_initial_present=len(known),
        lead_time_exact_floor=int(h.days.eq(np.floor(times)).sum()),
        lead_time_exact_round=int(h.days.eq(np.round(times)).sum()),
        lead_time_within_one_day=int(delta.abs().le(1).sum()),
        lead_time_max_abs_disagreement=float(delta.abs().max()),
        title_chars_median=float(h.title_chars.median()),
        title_hours_rho=float(spearmanr(pos.title_chars,pos.hours).statistic),
        title_days_rho=float(spearmanr(h.title_chars,h.days).statistic),
        stream_team_same=int((~h.team_diff).sum()),
        control_stream_team_same=int(control[STREAM].eq(control[LEAD]).sum()))
    (out/"diagnostics.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding="utf-8")
    quarters=[]
    for quarter, p in h.groupby(h.start.dt.to_period("Q")):
        ph = p[p.hours.gt(0)]
        quarters.append(dict(quarter=str(quarter),n=len(p),
            hours_missing=int(p.hours.isna().sum()),hours_zero=int(p.hours.eq(0).sum()),
            positive_hours=len(ph),hours_median=ph.hours.median(),hours_p90=ph.hours.quantile(.9),
            actual_80_share=ph.hours.ge(80).mean(),days_median=p.days.median(),
            days_p90=p.days.quantile(.9),systems_one_share=p[SYSTEM_COUNT].eq(1).mean(),
            initial_size_present=p[INITIAL].ne("").mean(),team_diff=p.team_diff.mean()))
    save(quarters,out/"quarterly_shift.csv")

    # Profile cases that have no positive hours without imputing their unknown targets.
    records=[]
    for name,part in h.groupby("system_band"):
        records.append(dict(band=name,n=len(part),missing=int(part.hours.isna().sum()),
             zero=int(part.hours.eq(0).sum()),median_days=part.days.median(),
             missing_rate=part.hours.isna().mean()))
    save(records,out/"missing_hours.csv")
    observed=h[h.hours.gt(0)].days
    missing=h[h.hours.isna()].days
    (out/"missing_test.json").write_text(json.dumps(dict(
        observed_n=len(observed),missing_n=len(missing),observed_days_median=float(observed.median()),
        missing_days_median=float(missing.median()),
        mann_whitney_p=float(mannwhitneyu(observed,missing,alternative="two-sided").pvalue)),
        indent=2),encoding="utf-8")
    # Within-direction compare one vs multiple systems, avoiding composition-only interpretation.
    by=[]
    for name,p in pos.groupby(STREAM):
        a,b=p[p[SYSTEM_COUNT].eq(1)],p[p[SYSTEM_COUNT].ge(2)]
        if min(len(a),len(b))>=10:
            by.append(dict(direction=name,n_one=len(a),n_multi=len(b),
              med_one=a.hours.median(),med_multi=b.hours.median(),ratio=b.hours.median()/a.hours.median(),
              large_one=a.hours.ge(80).mean(),large_multi=b.hours.ge(80).mean()))
    save(by,out/"within_stream_system_effect.csv")


def subsets(h, cutoff, maturity, window):
    source = h if maturity is None else h[h.finish.lt(maturity)]
    train = source[source.finish.lt(cutoff)]
    val = source[source.start.ge(cutoff)]
    if window is not None:
        val=val[val.start.lt(window)]
    assert len(set(train.Key)&set(val.Key))==0
    assert train.finish.max()<val.start.min()
    return train,val


def eligible(df, target):
    mask = df.hours.gt(0) if target=="hours" else df.days.ge(0)
    return df.loc[mask].assign(y_true=df.loc[mask,target])


def final_predict(train, val, target):
    if target=="hours":
        return forecast_hours(val, fit_group_median(train), "hybrid")[0]
    return predict(fit_candidates(train), val[STREAM], "ridge_log")


def regression(train,val,cat,num=(),text=False):
    tr=[]
    if cat:
        tr.append(("categorical",OneHotEncoder(handle_unknown="ignore"),list(cat)))
    if num:
        tr.append(("numeric",make_pipeline(SimpleImputer(strategy="median"),StandardScaler()),list(num)))
    if text:
        tr.append(("title_words",TfidfVectorizer(ngram_range=(1,2),min_df=3,max_features=1200,sublinear_tf=True),TEXT))
        tr.append(("title_chars",TfidfVectorizer(analyzer="char",ngram_range=(3,5),min_df=5,max_features=1600,sublinear_tf=True),TEXT))
    pipe=make_pipeline(ColumnTransformer(tr),Ridge(alpha=10,solver="lsqr"))
    pipe.fit(train,np.log1p(train.y_true))
    return np.maximum(0,np.expm1(pipe.predict(val)))


def metrics(y,p,truth,target):
    err=p-y
    row=dict(N=len(y),MAE=np.mean(abs(err)),MedAE=np.median(abs(err)),bias=np.mean(err),
        P90=np.quantile(abs(err),.9),under_2x=np.mean(p<y/2))
    if target=="hours":
        large=y>=80
        row.update(size_hits=int((size_codes(sizes(p))==truth).sum()),large_N=int(large.sum()),
           large_MAE=np.mean(abs(err[large])),large_under=int((err[large]<0).sum()))
    return row


METHODS={
    "ridge_tabular": (SIMPLE,(),False),
    "ridge_title_stats": (SIMPLE,NUMERIC,False),
    "ridge_title_tfidf": (SIMPLE,NUMERIC,True),
    "ridge_customer": (SIMPLE+[CUSTOMER],(),False),
    "ridge_initial_size": (SIMPLE+[INITIAL],(),False),
    "ridge_assignment": (SIMPLE+[ANALYST,EXECUTOR],(),False),
    "ridge_customer_title": (SIMPLE+[CUSTOMER],NUMERIC,True),
}


def experiment(h,out):
    records=[]; pairs=[]; missingness=[]; intervals=[]
    rng=np.random.default_rng(20261220)
    for period,cut,mat,window in ROUNDS:
        train0,val0=subsets(h,cut,mat,window)
        # Does absence of hours depend on known categorical features?
        train_y=train0.hours.isna().astype(int)
        val_y=val0.hours.isna().astype(int)
        if train_y.nunique()==2 and val_y.nunique()==2:
            clf=make_pipeline(OneHotEncoder(handle_unknown="ignore"),LogisticRegression(C=.5,max_iter=500))
            clf.fit(train0[SIMPLE],train_y)
            prob=clf.predict_proba(val0[SIMPLE])[:,1]
            missingness.append(dict(period=period,n=len(val_y),prevalence=val_y.mean(),
                 auc=roc_auc_score(val_y,prob),average_precision=average_precision_score(val_y,prob)))
        for target in ("hours","days"):
            train,val=eligible(train0,target),eligible(val0,target)
            y=val.y_true.to_numpy()
            truth=size_codes(val[FINAL])
            pred={"median":np.full(len(val),train.y_true.median()),
                  "current_final":final_predict(train,val,target)}
            for name,(cat,num,txt) in METHODS.items():
                pred[name]=regression(train,val,cat,num,txt)
            for months in (6,12):
                recent=train[train.finish.ge(cut-pd.DateOffset(months=months))]
                if len(recent)>=30:
                    pred[f"recent_{months}m_median"]=np.full(len(val),recent.y_true.median())
                    pred[f"recent_{months}m_final"]=final_predict(recent,val,target)
            for name,p in pred.items():
                assert len(p)==len(y) and np.isfinite(p).all()
                records.append(dict(period=period,target=target,method=name,train_N=len(train),
                    **metrics(y,p,truth,target)))
                if period in ("early","main"):
                    improvement=abs(pred["current_final"]-y)-abs(p-y)
                    sample=rng.choice(improvement,(4000,len(y)),replace=True).mean(axis=1)
                    pairs.append(dict(period=period,target=target,method=name,mean_gain=improvement.mean(),
                          lower=np.quantile(sample,.025),upper=np.quantile(sample,.975)))
            # Chronological split calibration: calibration initiatives start after its cutoff
            # and finish before evaluation cutoff. Point predictor frozen at calibration start.
            cal_cut=cut-pd.Timedelta(days=180)
            proper=train[train.finish.lt(cal_cut)]
            cal=train[train.start.ge(cal_cut) & train.finish.lt(cut)]
            if min(len(proper),len(cal))>=20:
                cp=final_predict(proper,cal,target)
                vp=final_predict(proper,val,target)
                scores=np.abs(cal.y_true.to_numpy()-cp)
                for coverage in (.8,.9):
                    rank=min(len(scores),int(np.ceil((len(scores)+1)*coverage)))
                    q=np.sort(scores)[rank-1]
                    lower=np.maximum(0,vp-q)
                    upper=vp+q
                    inside=(y>=lower)&(y<=upper)
                    large=y>=80 if target=="hours" else y>=90
                    intervals.append(dict(period=period,target=target,nominal=coverage,proper_N=len(proper),
                        calibration_N=len(cal),validation_N=len(val),halfwidth=q,coverage=inside.mean(),
                        mean_width=(upper-lower).mean(),large_N=large.sum(),
                        large_coverage=inside[large].mean() if large.any() else np.nan,
                        upper_miss=(y>upper).mean(),point_MAE=np.abs(vp-y).mean()))
    save(records,out/"model_comparison.csv")
    save(pairs,out/"paired_bootstrap.csv")
    save(missingness,out/"missingness_model.csv")
    save(intervals,out/"interval_calibration.csv")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("xls",type=Path)
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    history,control=load_history(args.xls,include_early_context=True)
    raw=pd.read_excel(args.xls,sheet_name="инициативы 2024-2026",engine="xlrd",dtype=str)
    h=prepare(history)
    diagnostics(h,control,raw,args.out)
    with threadpool_limits(limits=2):
        experiment(h,args.out)
    print("Completed local study for",len(h),"history and",len(control),"unlabeled control rows")

if __name__=="__main__":
    main()


