"""Экспорт обученных коэффициентов и конечного набора состояний риска для браузера."""
import argparse
from itertools import product
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import joblib
import numpy as np
import pandas as pd
from clean_release import KEY,STREAM,SCORES,NEW,point_predictions,risk_predictions
from risk_guarded_candidate import predict_guarded
from demo.server import QUESTIONS,RISK_KEYS
from clean_features import WORK_FEATURES


def regression(fit):
    if fit is None:return None
    scale,model=fit["pipeline"].steps
    scaler=scale[1]; reg=model[1]
    return dict(columns=fit["columns"],mean=scaler.mean_.tolist(),scale=scaler.scale_.tolist(),
                coef=reg.coef_.tolist(),intercept=float(reg.intercept_))


def logistic(pipe):
    transform,model=(step[1] for step in pipe.steps)
    encoder=transform.named_transformers_["stream"]
    categories=encoder.categories_[0]
    values=model.coef_[0]
    result=dict(stream=dict(zip(categories,values[:len(categories)].tolist())),intercept=float(model.intercept_[0]))
    if "concept" in transform.named_transformers_:
        scaler=transform.named_transformers_["concept"]
        columns=next(c for name,_,c in transform.transformers_ if name=="concept")
        result["numeric"]=dict(columns=list(columns),mean=scaler.mean_.tolist(),scale=scaler.scale_.tolist(),coef=values[len(categories):].tolist(),intercept=0.)
    return result


def export(model_file,reference_file=None):
    bundle=joblib.load(model_file)
    baseline=bundle["point"]["baseline"]
    directions=sorted(set(baseline["hours_by_stream"])|set(baseline["day_known"]))
    cases=[None,*product(range(3),repeat=3)]
    inputs=[]
    for direction in [*directions,"__unseen_direction__"]:
        for scores in cases:
            inputs.append({KEY:str(len(inputs)),STREAM:direction,"verified_early_concept":scores is not None,"plan_eligible":False,**dict(zip(SCORES,scores or [None]*3))})
    from clean_release import inference_frame
    rows=inference_frame(pd.DataFrame(inputs))
    _,old,_=predict_guarded(bundle["risk"],bundle["guard"],rows)
    point=point_predictions(bundle,rows)
    data=dict(version=bundle["version"],directions=directions,questions=QUESTIONS,
              hours=[float(point["hours"]["direction"][0][i*28]) for i in range(len(directions)+1)],
              days=[float(point["days"]["direction"][0][i*28]) for i in range(len(directions)+1)],
              corrections={t:{k:regression(v) for k,v in fits.items()} for t,fits in bundle["point"]["corrections"].items()},
              risk_keys=list(RISK_KEYS),
              risk_thresholds=[float(bundle["single_risk_thresholds"][k]["clean_routed"]) for k in RISK_KEYS],
              risk=np.array([old[k] for k in RISK_KEYS]).T.reshape(len(directions)+1,28,4).tolist(),
              pairs={},work_fields=WORK_FEATURES[:11],new_fields=NEW)
    for (target,name),by_bound in bundle["risk_pairs"].items():
        if name not in ("joint_type","plan_only"):continue
        data["pairs"][target+"_"+name]={str(b):{k:logistic(pair[k]) for k in ("base","extended")} for b,pair in by_bound.items() if isinstance(b,int) and pair is not None}
    dest=Path(__file__).resolve().parents[1]/"docs/model.js"
    dest.write_text("// Только обученные параметры модели. Исходные наблюдения исключены.\nconst PETROVICH_MODEL = "+json.dumps(data,ensure_ascii=False,allow_nan=False,separators=(",",":"))+";\nif(typeof module!=='undefined')module.exports=PETROVICH_MODEL;\n",encoding="utf8")
    if reference_file:
        # Проверяем все направления, смысловые оценки и сочетания с признаками плана.
        base_inputs=inputs.copy()
        rng=np.random.default_rng(42)
        for direction in [*directions,"__unseen_direction__"]:
            for i in range(12):
                work=rng.integers(0,2,11).tolist()
                plan=dict(zip(WORK_FEATURES[:11],work))
                plan.update(entity_breadth=int(rng.integers(0,9)),work_breadth=sum(work),
                    new_vs_existing=work[0]-work[1],actor_breadth=int(rng.integers(0,6)),
                    flow_breadth=int(rng.integers(0,6)),branch_marker=int(rng.integers(0,2)))
                scores=rng.integers(0,3,3).tolist() if i%2 else [None]*3
                base_inputs.append({KEY:str(len(base_inputs)),STREAM:direction,"verified_early_concept":i%2==1,"plan_eligible":True,**dict(zip(SCORES,scores)),**plan})
        frame=pd.DataFrame(base_inputs)
        results=point_predictions(bundle,frame)
        risks={k:risk_predictions(bundle,frame,k)["clean_routed"][0] for k in RISK_KEYS}
        for i,row in enumerate(base_inputs):
            row["hours"]=float(results["hours"]["clean_routed"][0][i]);row["days"]=float(results["days"]["clean_routed"][0][i])
            row["risk"]=[float(risks[k][i]) for k in RISK_KEYS]
        Path(reference_file).write_text(json.dumps(base_inputs,ensure_ascii=False,allow_nan=False),encoding="utf8")
    print("Exported",len(directions)+1,"direction states")


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("model",type=Path);p.add_argument("--reference",type=Path)
    args=p.parse_args();export(args.model,args.reference)
