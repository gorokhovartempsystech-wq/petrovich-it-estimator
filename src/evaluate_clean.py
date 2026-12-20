"""Воспроизведение двух исторических проверок на одинаковых временных выборках."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from clean_release import load_clean_history,fit_candidate,point_predictions,risk_predictions
from study import EARLY,MAIN,eligible,subsets,metrics,size_codes
from risk_classifier import THRESHOLDS,select_budget
from risk_threshold_experiment import counts


def evaluate(data,out):
    out.mkdir(parents=True,exist_ok=True)
    points=[];risks=[]
    for period,cut,cap in (("early",EARLY,MAIN),("main",MAIN,None)):
        fitted=fit_candidate(data,cut)
        train,test=subsets(data,cut,cap,None)
        for target in ("hours","days"):
            rows=eligible(test,target).reset_index(drop=True)
            truth=rows.y_true.to_numpy()
            labels=size_codes(rows["Размер итоговый"])
            methods=point_predictions(fitted,rows)[target]
            methods["global_median"]=(np.full(len(rows),eligible(train,target).y_true.median()),None)
            for name,(prediction,_) in methods.items():
                points.append(dict(period=period,target=target,method=name,**metrics(truth,prediction,labels,target)))
        for i,(indicator,(target,bound,_)) in enumerate(THRESHOLDS.items()):
            rows=eligible(test,target).reset_index(drop=True)
            y=rows.y_true.ge(bound).to_numpy()
            for name,(score,_) in risk_predictions(fitted,rows,indicator).items():
                flags,_=select_budget(score,.4,20261222+(100 if period=="main" else 0)+i)
                risks.append(dict(period=period,indicator=indicator,method=name,**counts(y,flags)))
    pd.DataFrame(points).to_csv(out/"point_metrics.csv",index=False)
    pd.DataFrame(risks).to_csv(out/"risk_metrics.csv",index=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("xls",type=Path);p.add_argument("features",type=Path);p.add_argument("out",type=Path)
    a=p.parse_args()
    with threadpool_limits(limits=2):
        history,_=load_clean_history(a.xls,a.features)
        evaluate(history,a.out)
