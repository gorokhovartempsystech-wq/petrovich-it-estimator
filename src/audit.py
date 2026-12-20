"""Агрегированная оценка качества и анализ данных. XLS остаётся локально. Файлы концепций не читаются."""
import argparse
from pathlib import Path
import json
import numpy as np
import pandas as pd
import joblib
from core import sizes
from team_assembly import (EARLY, MAIN, KEY, STREAM, LEAD, SYSTEMS, SYSTEM_COUNT,
                           add_early_features, hours_group_keys, normalize_stream,
                           fit_group_median, forecast_hours, load_history, make_splits,
                           fit_candidates, predict, forecast, save_csv)

ORDER = ["xs", "s", "m", "l", "xl", "extreme l"]


def size_codes(values):
    s = pd.Series(values).str.strip().str.lower().replace("extremel", "extreme l")
    return s.map({label: i for i, label in enumerate(ORDER)}).to_numpy()


def bootstrap_improvement(base, model, rng):
    gain = np.abs(base) - np.abs(model)
    sampled = rng.choice(gain, (6000, len(gain)), replace=True).mean(axis=1)
    return float(gain.mean()), float(np.quantile(sampled, .025)), float(np.quantile(sampled, .975))


def summarize_errors(frame, group, period):
    result = []
    for label, part in frame.groupby(group, dropna=False, observed=True):
        if part.empty:
            continue
        result.append(dict(period=period, dimension=group, category=str(label), N=len(part),
            median_actual=part.actual.median(), mean_actual=part.actual.mean(),
            baseline_MAE=part.baseline_error.mean(), hybrid_MAE=part.hybrid_error.mean(),
            hybrid_bias=(part.hybrid - part.actual).mean(),
            actual_80=int(part.actual.ge(80).sum()), actual_160=int(part.actual.ge(160).sum()),
            hybrid_under=int(part.hybrid.lt(part.actual).sum()),
            size_hits=int(part.size_hit.sum()), under2=int(part.under2.sum())))
    return result


def period_eval(history, name, cutoff, source, end=None):
    rows = make_splits(source, cutoff)
    hours = rows.loc[rows.target.eq("hours")].merge(
        source[[KEY, LEAD, SYSTEMS, "Размер итоговый", "start"]], on=KEY, validate="one_to_one")
    train = hours.loc[hours.split.eq("train")]
    val = hours.loc[hours.split.eq("validation")]
    if end is not None:
        val = val.loc[val.start.lt(end)]
    if not len(train) or not len(val):
        raise ValueError(f"No data in {name}")
    model = fit_group_median(add_early_features(train))
    features = add_early_features(val)
    h = {}
    for mode in ("baseline", "group-median", "hybrid"):
        h[mode], _ = forecast_hours(val, model, mode)
    actual = val.y_true.to_numpy()
    truth = size_codes(val["Размер итоговый"])
    predicted = size_codes(sizes(h["hybrid"]))
    df = pd.DataFrame(dict(Key=val[KEY], stream=normalize_stream(val[STREAM]),
         team=normalize_stream(val[LEAD]), count=features[SYSTEM_COUNT], actual=actual,
         baseline=h["baseline"], hybrid=h["hybrid"], group=h["group-median"],
         actual_size=truth, size_hit=predicted == truth, under2=truth-predicted >= 2))
    df["baseline_error"] = np.abs(df.baseline-df.actual)
    df["hybrid_error"] = np.abs(df.hybrid-df.actual)
    df["band"] = pd.cut(df["count"], [0,1,3,np.inf], labels=["1","2–3","4+"]).astype("string").fillna("unknown")
    df["actual_band"] = pd.cut(df.actual, [0,16,40,80,160,320,np.inf], right=False, labels=["XS","S","M","L","XL","Extreme L"])
    stats = model["groups"].reindex(hours_group_keys(features))
    df["group_n"] = stats["size"].fillna(0).to_numpy()
    df["support"] = pd.cut(df.group_n, [-1,0,4,9,24,np.inf], labels=["0","1–4","5–9","10–24","25+"])
    df["fallback"] = df["count"].isna() | df["count"].ge(4) | df.stream.eq("") | df.team.eq("") | df.group_n.eq(0)
    df["review"] = df["fallback"] | df.hybrid.ge(80)
    size_base = size_codes(sizes(df.baseline))
    large = df.actual.ge(80)
    hours_summary = dict(period=name,cutoff=str(cutoff),horizon_end=str(end or source.start.max()),
        n_train=len(train),n_val=len(df),baseline_MAE=df.baseline_error.mean(),group_MAE=np.abs(df.group-df.actual).mean(),
        hybrid_MAE=df.hybrid_error.mean(),size_base_hits=int((size_base==truth).sum()),size_hybrid_hits=int(df.size_hit.sum()),
        under2_base=int((truth-size_base>=2).sum()),under2_hybrid=int(df.under2.sum()),
        n80=int(large.sum()),large_under=int(df.loc[large,"hybrid"].lt(df.loc[large,"actual"]).sum()),
        large_MAE_base=df.loc[large,"baseline_error"].mean(),large_MAE_hybrid=df.loc[large,"hybrid_error"].mean(),
        review_count=int(df.review.sum()),review_large=int((df.review & large).sum()),
        review_missed_large=int((~df.review & large).sum()),
        group_applied=int((~df.fallback).sum()))
    days = rows.loc[rows.target.eq("days")].merge(source[[KEY,"start"]],on=KEY,validate="one_to_one")
    day_train = days.loc[days.split.eq("train")]
    day_val = days.loc[days.split.eq("validation")]
    if end is not None:
        day_val = day_val.loc[day_val.start.lt(end)]
    if len(day_train) and len(day_val):
        day_model=fit_candidates(day_train)
        y=day_val.y_true.to_numpy()
        d0=predict(day_model,day_val[STREAM],"median")
        d1=predict(day_model,day_val[STREAM],"ridge_log")
        day_summary=dict(period=name,cutoff=str(cutoff),n_train=len(day_train),n_val=len(day_val),
                         baseline_MAE=float(np.abs(d0-y).mean()),ridge_log_MAE=float(np.abs(d1-y).mean()))
        return df, hours_summary, day_summary, (d0-y,d1-y)
    return df, hours_summary, None, None


def run(xls, model_run, output, previous=None):
    output.mkdir(parents=True,exist_ok=True)
    history,control=load_history(xls,include_early_context=True)
    features=add_early_features(history)
    clean=features.loc[features.hours.gt(0)].copy()
    eda={"history":len(history),"control":len(control),"hours_missing":int(history.hours.isna().sum()),
         "hours_zero":int(history.hours.eq(0).sum()),"days_zero":int(history.days.eq(0).sum()),
         "hours_positive":len(clean),"hours_median_all":float(clean.hours.median()),"hours_mean":float(clean.hours.mean()),
         "hours_max":float(clean.hours.max()),"days_median":float(history.days.median()),"days_mean":float(history.days.mean()),
         "days_max":float(history.days.max()),"pearson_hours_days":float(clean[["hours","days"]].corr().iloc[0,1]),
         "spearman_hours_days":float(clean[["hours","days"]].corr(method="spearman").iloc[0,1]),
         "early_inputs_missing":{c:int((features[c].isna() | features[c].eq("")).sum()) for c in [STREAM,LEAD,SYSTEM_COUNT]}}
    eda["hours_quantiles"]={str(q):float(clean.hours.quantile(q)) for q in [.1,.25,.5,.75,.9,.95,.99]}
    eda["days_quantiles"]={str(q):float(history.days.quantile(q)) for q in [.1,.25,.5,.75,.9,.95,.99]}
    def bucket(f):
        return pd.cut(f[SYSTEM_COUNT],[0,1,3,np.inf],labels=["1","2–3","4+"]).astype("string").fillna("unknown")
    features["band"]=bucket(features)
    clean["band"]=bucket(clean)
    egroup=[]
    for field in [STREAM,LEAD,"band"]:
        for name,part in features.groupby(field,dropna=False):
            pos=part.loc[part.hours.gt(0)]
            egroup.append(dict(dimension=field,category=str(name),N=len(part),hours_unknown=int(part.hours.isna().sum()),
              hours_zero=int(part.hours.eq(0).sum()),hours_positive=len(pos),hours_median=pos.hours.median(),
              hours_p90=pos.hours.quantile(.9),days_median=part.days.median(),actual_80=int(pos.hours.ge(80).sum())))
    save_csv(pd.DataFrame(egroup),output/"eda_segments.csv")
    hist_labels=size_codes(clean["Размер итоговый"])
    calc_labels=size_codes(sizes(clean.hours))
    eda["size_label_mismatch"]=int(np.sum(hist_labels!=calc_labels))
    eda["size_label_count"]=int(np.isfinite(hist_labels).sum())
    raw=pd.read_excel(xls,sheet_name="инициативы 2024-2026",dtype=str,engine="xlrd")
    raw.columns=raw.columns.str.strip()
    flags=raw["выборка для финала"].fillna("").str.strip().str.lower()
    final=raw.loc[flags.eq("да")]
    eda["control_actual_fields"]={c:int(final[c].notna().sum()) for c in ["Трудозатраты (в часах)","Lead time","Размер итоговый"]}
    (output/"eda.json").write_text(json.dumps(eda,ensure_ascii=False,indent=2),encoding="utf-8")
    main_cases=[("early",EARLY,history.loc[history.finish.lt(MAIN)],None),("main",MAIN,history,None)]
    rolling=[]
    for start in ["2025-01-01","2025-04-01","2025-07-01","2025-10-01","2026-01-01","2026-04-01","2026-05-01"]:
        cut=pd.Timestamp(start)
        rolling.append((start,cut,history,cut+pd.Timedelta(days=90)))
    summaries=[]; days=[]; segments=[]; ci=[]
    rng=np.random.default_rng(42)
    for name,cut,source,end in main_cases+rolling:
        df,hs,ds,day_errors=period_eval(history,name,cut,source,end)
        summaries.append(hs)
        if ds:days.append(ds)
        if name in ("early","main"):
            for dimension in ["band","team","stream","actual_band","support","fallback"]:
                segments.extend(summarize_errors(df,dimension,name))
            gain,lo,hi=bootstrap_improvement(df.baseline-df.actual,df.hybrid-df.actual,rng)
            ci.append(dict(period=name,target="hours",gain=gain,low=lo,high=hi))
            if day_errors:
                gain,lo,hi=bootstrap_improvement(*day_errors,rng)
                ci.append(dict(period=name,target="days",gain=gain,low=lo,high=hi))
    save_csv(pd.DataFrame(summaries),output/"hours_periods.csv")
    save_csv(pd.DataFrame(days),output/"days_periods.csv")
    save_csv(pd.DataFrame(segments),output/"validation_segments.csv")
    save_csv(pd.DataFrame(ci),output/"paired_bootstrap.csv")
    bundle=joblib.load(model_run/"models.joblib")
    assert set(bundle["selected"])=={"hours","days"} and bundle["selected"]=={"hours":"hybrid","days":"ridge_log"}
    assert "requirements_hours" not in bundle
    actual_forecast=forecast(control,bundle)
    cached=pd.read_csv(model_run/"control_predictions.csv",encoding="utf-8-sig")
    pd.testing.assert_frame_equal(actual_forecast.reset_index(drop=True), cached, check_dtype=False)
    assert cached.Key.tolist()==control.Key.tolist() and cached.Key.is_unique and len(cached)==47
    if previous:
        old=pd.read_csv(previous,encoding="utf-8-sig")
        pd.testing.assert_frame_equal(cached,old,check_dtype=False)
    size_dist=cached["Размер"].value_counts().to_dict()
    baseline=pd.read_csv(model_run/"control_predictions_baseline.csv")
    control_report={"count":len(cached),"unique_keys":int(cached.Key.nunique()),
                    "changed_hours":int(cached["Трудозатраты, ч"].ne(baseline["Трудозатраты, ч"]).sum()),
                    "changed_size":int(cached["Размер"].ne(baseline["Размер"]).sum()),
                    "size_distribution":size_dist,"matches_previous":previous is not None}
    (output/"control_check.json").write_text(json.dumps(control_report,ensure_ascii=False,indent=2),encoding="utf8")
    print(json.dumps(eda,ensure_ascii=False,indent=2))
    print(pd.DataFrame(summaries).round(2).to_string(index=False))
    print(pd.DataFrame(days).round(2).to_string(index=False))
    print(pd.DataFrame(ci).round(2).to_string(index=False))
    print(json.dumps(control_report,ensure_ascii=False))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("xls",type=Path)
    parser.add_argument("model_run",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--previous",type=Path)
    args=parser.parse_args()
    run(args.xls,args.model_run,args.output,args.previous)
