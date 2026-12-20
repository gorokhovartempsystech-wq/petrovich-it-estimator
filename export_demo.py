"""Export fitted aggregates for a static, local calculator.

The full export may contain internal category names or group statistics with small
support. Keep it with the customer delivery. The optional public export includes
two anonymized groups with at least 10 historical examples.
"""
import argparse
import json
from pathlib import Path
import shutil
import joblib


def snapshot(model, public=False):
    bundle = joblib.load(model)
    if bundle["selected"] != {"hours":"hybrid", "days":"ridge_log"}:
        raise ValueError("Expected the final table-only model")
    if "requirements_hours" in bundle:
        raise ValueError("Rebuild without document features")
    hours = bundle["group_median_hours"]
    days = bundle["models"]["days"]
    pipe = days["models"]["ridge_log"]
    categories = pipe.named_steps["onehotencoder"].categories_[0]
    ridge = pipe.named_steps["ridge"]
    coefficients={str(k):float(v) for k,v in zip(categories,ridge.coef_)}
    rows=[]
    for key, row in hours["groups"].iterrows():
        stream,team,band=map(str,key)
        if band not in ("1","2–3") or not stream or not team:
            continue
        rows.append(dict(stream=stream,team=team,band=band,n=int(row["size"]),median=float(row["median"])))
    examples = [
        {"title":"Одна система, знакомая группа","stream":"WMS","team":"WMS","systems":"Система 1"},
        {"title":"Две системы, знакомая группа","stream":"Логистика","team":"Логистика","systems":"Система 1, Система 2"},
        {"title":"Четыре системы","stream":"WMS","team":"WMS","systems":"Система 1, Система 2, Система 3, Система 4"},
        {"title":"Новое направление","stream":"Новое направление","team":"","systems":""}
    ]
    if public:
        aliases={"WMS":"Направление A","Логистика":"Направление B"}
        keep={("WMS","WMS","1"),("Логистика","Логистика","2–3")}
        selected=[r for r in rows if (r["stream"],r["team"],r["band"]) in keep and r["n"]>=10]
        assert len(selected)==2
        rows=[{**r,"stream":aliases[r["stream"]],"team":aliases[r["team"]].replace("Направление","Команда")} for r in selected]
        coefficients={alias:coefficients[name] for name,alias in aliases.items()}
        for example in examples:
            example["stream"]=aliases.get(example["stream"],example["stream"])
            if example["team"] in aliases:
                example["team"]=aliases[example["team"]].replace("Направление","Команда")
    return {"scope":"public" if public else "full","overall_hours":float(hours["median"]),
            "overall_days":float(days["median"]),"alpha":10,"groups":rows,
            "ridge_intercept":float(ridge.intercept_),"ridge_coefficients":coefficients,
            "examples":examples}


def export(model, destination, public=False):
    source=Path(__file__).resolve().parent/"docs"
    destination.mkdir(parents=True,exist_ok=True)
    for name in ("index.html","styles.css","app.js"):
        from_file=source/name
        if from_file.resolve()!=(destination/name).resolve():
            shutil.copyfile(from_file,destination/name)
    payload=snapshot(model,public)
    (destination/"model.js").write_text("window.ESTIMATION_MODEL = "+json.dumps(payload,ensure_ascii=False,indent=2)+";\n",encoding="utf-8")
    print(f"Exported {payload['scope']} calculator to {destination}")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("model",type=Path)
    p.add_argument("destination",type=Path)
    p.add_argument("--public",action="store_true")
    a=p.parse_args()
    export(a.model,a.destination,a.public)
