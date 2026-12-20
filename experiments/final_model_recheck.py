"""Повторное обучение исходной и предыдущей моделей на одинаковых временных ключах."""

import _paths  # Подключаем общие модули модели.
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from study import EARLY, MAIN, KEY, STREAM, LEAD, SYSTEMS, FINAL, load_history, prepare, subsets, eligible, save, size_codes
from team_assembly import fit_group_median, forecast_hours, fit_candidates, predict, forecast as original_forecast
from core import sizes
from pooled_candidate import fit as fit_pooled
from gpt_candidate import forecast as local_forecast
from gpt_semantic_eval import SCORES
from concept_signal_followup import prior_residual
from risk_threshold_experiment import fit_bundle, counts
from risk_guarded_candidate import fit_guard, predict_guarded
from risk_classifier import THRESHOLDS, select_budget, flags_record
from duration_risk import train_risk, risk_for


def point_fit(data, cut):
    past=data[data.finish.lt(cut)]
    ht,dt=eligible(past,"hours"),eligible(past,"days")
    labeled=ht[ht.verified_early_concept].reset_index(drop=True)
    residual=prior_residual(ht,labeled,"hours")
    correction=make_pipeline(StandardScaler(),Ridge(alpha=30,fit_intercept=False))
    correction.fit(residual[SCORES],residual.log_residual-residual.log_residual.mean())
    return {"baseline":fit_pooled(ht,dt,cut,40),"correction":correction},len(residual)


def point_metrics(rows,p,target):
    y=rows.y_true.to_numpy(); error=p-y
    result=dict(N=len(y),MAE=np.abs(error).mean(),MedAE=np.median(np.abs(error)),
        RMSE=np.sqrt(np.mean(error**2)),P90=np.quantile(np.abs(error),.9),bias=error.mean(),
        distinct_predictions=len(np.unique(p.round(2))))
    large=y >= (80 if target=="hours" else 90)
    result.update(large_N=int(large.sum()),large_MAE=np.abs(error[large]).mean(),
        large_actual_sum=y[large].sum(),large_pred_sum=p[large].sum(),
        large_under=int((error[large]<0).sum()),large_predicted=int((p>=(80 if target=="hours" else 90)).sum()))
    if target=="hours":
        recorded=size_codes(rows[FINAL]); derived=size_codes(sizes(y)); guess=size_codes(sizes(p))
        valid=np.isfinite(recorded)
        result.update(size_N=int(valid.sum()),size_hits=int((recorded[valid]==guess[valid]).sum()),
            size_accuracy=float((recorded[valid]==guess[valid]).mean()),
            size_hours_hits=int((derived==guess).sum()),size_hours_accuracy=float((derived==guess).mean()),
            size_under_two=int(((recorded[valid]-guess[valid])>=2).sum()),
            size_over_two=int(((guess[valid]-recorded[valid])>=2).sum()),
            size_label_disagreement=int((derived[valid]!=recorded[valid]).sum()))
    return result


def run(xls, labels_path, study_dir, original_dir, out):
    history,control=load_history(xls,include_early_context=True)
    labels=pd.read_csv(labels_path).fillna({"excluded_reason":""})
    labels=labels.loc[labels.excluded_reason.eq(""),[KEY,*SCORES]]
    assert len(labels)==173 and labels.Key.is_unique
    data=prepare(history).merge(labels,on=KEY,how="left",validate="one_to_one")
    data["verified_early_concept"]=data[SCORES].notna().all(axis=1)
    assert data.Key.is_unique and control.Key.is_unique and set(data.Key).isdisjoint(control.Key)
    metrics=[]; gaps=[]; risk_results=[]; predictions=[]; distributions=[]; cohorts=[]; control_results=[]
    rng=np.random.default_rng(20261222)
    for period,cut,cap in [("early",EARLY,MAIN),("main",MAIN,None)]:
        train,val=subsets(data,cut,cap,None)
        assert train.finish.lt(cut).all() and val.start.ge(cut).all()
        ht,dt=eligible(train,"hours"),eligible(train,"days")
        point,residual_n=point_fit(data,cut)
        old_hour=fit_group_median(ht); old_day=fit_candidates(dt)
        r_bundle=fit_bundle(data,cut); guard=fit_guard(data,cut)
        historic_risk=train_risk(dt,ht)
        # Восстанавливаем пороги для отдельной инициативы по оценкам на обучении
        # независимо на каждую дату по исходным настройкам риска.
        ref={}
        for name,(target,_,_) in THRESHOLDS.items():
            held=eligible(train,target)
            past_scores,_,_=predict_guarded(r_bundle,guard,held)
            s=past_scores[name]; ref[name]=float(np.sort(s)[-int(np.ceil(len(s)*.4))])
        for target in ("hours","days"):
            rows=eligible(val,target); y=rows.y_true.to_numpy()
            th=ht if target=="hours" else dt
            old=forecast_hours(rows,old_hour,"hybrid")[0] if target=="hours" else predict(old_day,rows[STREAM],"ridge_log")
            pooled=local_forecast(point,rows[[KEY,STREAM]])[0 if target=="hours" else 1]
            latest=local_forecast(point,rows)[0 if target=="hours" else 1]
            pred={"median":np.full(len(rows),th.y_true.median()),"original":old,"safe_direction":pooled,"local_final":latest}
            assert all(np.isfinite(p).all() and len(p)==len(y) for p in pred.values())
            if target=="days":np.testing.assert_allclose(pooled,latest,atol=1e-12)
            cohorts.append(dict(period=period,target=target,train=len(th),validation=len(rows),
                available_concept=int(rows.verified_early_concept.sum()),concept_training_residuals=residual_n))
            for name,p in pred.items():
                metrics.append(dict(period=period,target=target,model=name,**point_metrics(rows,p,target)))
                if target=="hours":
                    for label in sizes(np.array([0,16,40,80,160,320])):
                        distributions.append(dict(period=period,model=name,size=label,quantity=int((sizes(p)==label).sum())))
                for key,actual,estimate in zip(rows.Key,y,p):
                    predictions.append(dict(period=period,target=target,model=name,Key=key,actual=actual,prediction=estimate))
            for a,b in [("median","local_final"),("original","local_final"),("safe_direction","local_final"),("median","safe_direction")]:
                difference=np.abs(pred[a]-y)-np.abs(pred[b]-y)
                boot=rng.choice(difference,(6000,len(y)),replace=True).mean(axis=1)
                gaps.append(dict(period=period,target=target,reference=a,model=b,gain=difference.mean(),
                    low=np.quantile(boot,.025),high=np.quantile(boot,.975)))
            # Сравниваем пороговый прогноз и оценки риска на одинаковых ключах.
            before,after,applied=predict_guarded(r_bundle,guard,rows)
            _,default_risk,_=predict_guarded(r_bundle,guard,rows.assign(verified_early_concept=False))
            for idx,(name,(field,bound,initial_threshold)) in enumerate(THRESHOLDS.items()):
                if field!=target:continue
                actual=y>=bound; seed=20261222+(100 if period=="main" else 0)+idx
                previous=np.array([risk_for(historic_risk,s)[target][name] for s in rows[STREAM]])
                for model,s in [("original_point",old),("local_final_point",latest)]:
                    risk_results.append(dict(period=period,indicator=name,model=model,policy="point_threshold",**counts(actual,s>=bound)))
                for model,s in [("historical_stream_rate",previous),("risk_default_no_text",default_risk[name]),("risk_before_guard",before[name]),("risk_final_guarded",after[name])]:
                    flag,t=select_budget(s,.4,seed)
                    risk_results.append(dict(period=period,indicator=name,model=model,policy="budget40",
                        **flags_record(actual,s,flag,t,{}),auc=roc_auc_score(actual,s),ap=average_precision_score(actual,s)))
                    threshold=initial_threshold if model=="historical_stream_rate" else ref[name]
                    risk_results.append(dict(period=period,indicator=name,model=model,policy="single_threshold",
                        threshold=threshold,**counts(actual,s>=threshold)))
                expert=(before[name]>=ref[name])|(after[name]>=ref[name])
                risk_results.append(dict(period=period,indicator=name,model="expert_with_old_alert",policy="single_threshold",threshold=ref[name],**counts(actual,expert)))
        if period=="main":
            saved_point=joblib.load(study_dir/"results/gpt_semantic/gpt_centered_candidate.joblib")
            saved_risk=joblib.load(study_dir/"results/risk_classifier/selected_risk_model.joblib")
            saved_guard=joblib.load(study_dir/"results/risk_complexity/guarded_days90.joblib")
            saved_original=joblib.load(original_dir/"models.joblib")
            for frame in (val,control[[KEY,STREAM]]):
                for a,b in zip(local_forecast(point,frame),local_forecast(saved_point,frame)):
                    np.testing.assert_allclose(a,b,rtol=0,atol=1e-9)
                _,expected,_=predict_guarded(r_bundle,guard,frame)
                _,actual,_=predict_guarded(saved_risk,saved_guard,frame)
                for name in THRESHOLDS:np.testing.assert_allclose(expected[name],actual[name],rtol=0,atol=1e-12)
            # Сохраняем порядок закрытой выборки и сверяем обе выгрузки.
            original=original_forecast(control,saved_original)
            expected=pd.read_csv(original_dir/"control_predictions.csv")
            pd.testing.assert_frame_equal(original.reset_index(drop=True),expected,check_dtype=False)
            hours,days=local_forecast(saved_point,control[[KEY,STREAM]])
            local=pd.DataFrame({KEY:control.Key,"Трудозатраты, ч":hours.round(2),"Длительность, дни":days.round(2),"Размер":sizes(hours)})
            expected=pd.read_csv(study_dir/"results/stream_improve/pooled40_control_predictions_private.csv")
            pd.testing.assert_frame_equal(local.reset_index(drop=True),expected,check_dtype=False)
            control_results=original.merge(local,on=KEY,validate="one_to_one",suffixes=("_original","_local"))
    out.mkdir(parents=True,exist_ok=True)
    for name,value in [("point_metrics",metrics),("paired_bootstrap",gaps),("risk_metrics",risk_results),
                       ("historical_predictions_private",predictions),("size_distribution",distributions),("cohorts",cohorts),
                       ("control_comparison_private",control_results)]:
        save(value,out/(name+".csv"))
    d=pd.DataFrame(metrics)
    print(d[["period","target","model","N","MAE","size_hits","size_accuracy","size_hours_accuracy","large_MAE","large_predicted","large_under","size_under_two"]].round(3).to_string(index=False))
    print("\nPaired MAE gains (positive = current better):\n",pd.DataFrame(gaps).round(3).to_string(index=False))
    print("\nRisk budget40:\n",pd.DataFrame(risk_results).query("policy=='budget40'")[["period","indicator","model","positive","flags","tp","fp","recall","precision","expected_tp_at_tie"]].round(3).to_string(index=False))
    print("\nCohorts:\n",pd.DataFrame(cohorts).to_string(index=False))
    print("Control changes:",int((control_results['Трудозатраты, ч_original']!=control_results['Трудозатраты, ч_local']).sum()),int((control_results['Длительность, дни_original']!=control_results['Длительность, дни_local']).sum()),int((control_results['Размер_original']!=control_results['Размер_local']).sum()))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("xls","labels","study","original","out"):p.add_argument(name,type=Path)
    a=p.parse_args();run(a.xls,a.labels,a.study,a.original,a.out)
