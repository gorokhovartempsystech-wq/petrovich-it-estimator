"""Study pre-start business-process descriptions without requirements sections."""
import argparse
import json
import re
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from study import (KEY,STREAM,ROUNDS,load_history,prepare,subsets,eligible,
                   final_predict,metrics,save,size_codes)
from team_assembly import fit_candidates,predict
from stream_improve import pooled

# Only safe prose sections of the dated concept version. Requirements, system lists,
# business effect metrics, names of participants, dates and explicit estimates are excluded.
SECTIONS={
    "problem":r"^(?:текущая проблема|предпосылки и цели|цель изменения)$",
    "as_is":r"^(?:как процесс выглядит сейчас|текущая модель процесса|ujm текущий|as is)$",
    "to_be":r"^(?:как должен выглядеть процесс после изменений|целевой процесс|ujm предлагаемый|to be)$",
    "rules":r"^бизнес[- ]правила$",
    "constraints":r"^ограничения проекта.*",
    "risks":r"^предполагаемые риски$",
}
# Broad explicit markers are concept characteristics, not estimates or post-fact events.
PATTERNS={
    "integration":r"\b(?:интеграц\w*|синхрониз\w*|api|обмен\w*\s+данн\w*)\b",
    "data":r"\b(?:миграц\w*|импорт\w*|экспорт\w*|загруз\w*|выгруз\w*|конвертац\w*|справочник\w*)\b",
    "report":r"\b(?:отчет\w*|дашборд\w*|витрин\w*|аналитик\w*)\b",
    "ui":r"\b(?:интерфейс\w*|страниц\w*|кнопк\w*|поле|полей|форма|экран\w*|макет\w*)\b",
    "automation":r"\b(?:автоматиз\w*|автоматическ\w*|триггер\w*|уведомлен\w*)\b",
    "branching":r"\b(?:исключени\w*|сценари\w*|услови\w*|вариант\w*|если|иначе|ветв\w*)\b",
    "security":r"\b(?:разрешени\w*|прав\w*\s+доступ\w*|авторизац\w*|аутентификац\w*|персональн\w*\s+данн\w*)\b",
    "dependency":r"\b(?:зависимост\w*|согласовани\w*|внешн\w*\s+(?:сервис\w*|систем\w*|подрядчик\w*)|подрядчик\w*|поставщик\w*)\b",
    "rollout":r"\b(?:тиражирован\w*|пилот\w*|регион\w*|склад\w*|магазин\w*|филиал\w*)\b",
    "validation":r"\b(?:провер\w*|контрол\w*|ошибк\w*|валидац\w*)\b",
}
MARKERS=list(PATTERNS)
STRUCTURE=["log_problem_words","log_process_words","log_rules_words","log_constraints_words",
           "has_as_is","has_to_be","has_rules","has_constraints","has_risks"]
# Strip whole sentences/lines that could reveal the target, actual completion or explicit schedule.
UNSAFE=re.compile(r"\b(?:трудозатрат\w*|человеко.?час\w*|факт(?:ическ\w*)?|реализован[аоы]?|выполнен[аоы]?|завершен[аоы]?|выложен[аоы]?|lead\s*time|in production|worklog|дата\s+(?:начала|выкладки|завершения)|планов\w*\s+срок\w*|оценк\w*\s+(?:трудозатрат|срока))\b",re.I)
TIME_NUM=re.compile(r"\b\d+(?:[.,]\d+)?\s*(?:час\w*|дн(?:ей|я|и)|день|недел\w*|месяц\w*|минут\w*|ч\.|д\.)\b",re.I)
TIME_WORD=re.compile(r"\b(?:полугод\w*|полгода|суток|полтора\s+месяца|(?:один|два|две|три|четыре|пять|шесть|несколько)\s+(?:дн\w*|недел\w*|месяц\w*|год\w*|час\w*))\b",re.I)
TEMPLATE=re.compile(r"(?:влияние\s*[\\/]\s*последствия риска|сильное\s*[\\/]\s*среднее\s*[\\/]\s*слабое|высокая\s*[\\/]\s*средняя\s*[\\/]\s*низкая|вероятность риска|указываются продуктовые/организационные/ресурсные риски\.?|описание риска)",re.I)
WORD=re.compile(r"[^\W\d_]{2,}",re.UNICODE)


def heading(s):
    s=s.lower().replace("ё","е").strip()
    s=re.sub(r"^\s*\*?\s*(?:пункт\s*)?\d+(?:\.\d+)*(?:[.)])?\s*","",s).strip("* .")
    return " ".join(s.split())


def clean_line(line):
    if UNSAFE.search(line) or TIME_NUM.search(line) or TIME_WORD.search(line):return ""
    if re.search(r"^(?:статус|инициатива в jira|страница confluence|источник концепции)\b",line,re.I):
        return ""
    if re.search(r"^\s*(?:опишите|укажите|приводится|необходимо заполнить|как заполнять|пример заполнения)\b",line,re.I):
        return ""
    line=re.sub(r"https?://\S+|\S+@\S+"," ",line)
    line=re.sub(r"\b[A-ZА-Я][A-ZА-Я0-9_]+-\d+\b"," ",line)
    line=re.sub(r"\b\d+(?:[.,:/-]\d+)*\b"," ",line)
    line=re.sub(r"\[(?:изображение|скриншот)[^]]*\]"," ",line,flags=re.I)
    line=TEMPLATE.sub(" ",line)
    line=" ".join(line.lower().replace("ё","е").split())
    return line if len(WORD.findall(line))>=3 else ""


def extract_doc(doc):
    accepted={name:[] for name in SECTIONS}
    headings={heading(x["text"]) for x in doc["headings"] if len(x["text"])<140}
    active=None
    rejected=0
    for line in doc["text"].splitlines()[4:]:
        canonical=heading(line)
        matched=next((name for name,pattern in SECTIONS.items() if re.search(pattern,canonical,re.I)),None)
        if matched and len(line)<160:
            active=matched
            continue
        if canonical in headings or re.match(r"^\s*\*\s*(?:пункт\s*)?\d",line,re.I):
            active=None
            continue
        if active is not None:
            value=clean_line(line)
            if value:accepted[active].append(value)
            elif line.strip():rejected+=1
    # Keep section groups separate; never use count/length of requirement sections.
    texts={name:" ".join(lines) for name,lines in accepted.items()}
    text=" ".join(texts.values()).strip()
    process=texts["as_is"]+" "+texts["to_be"]
    words=len(WORD.findall(text))
    features={"safe_words":words,
        "log_problem_words":np.log1p(len(WORD.findall(texts["problem"]))),
        "log_process_words":np.log1p(len(WORD.findall(process))),
        "log_rules_words":np.log1p(len(WORD.findall(texts["rules"]))),
        "log_constraints_words":np.log1p(len(WORD.findall(texts["constraints"]))),
        "has_as_is":int(bool(texts["as_is"])),"has_to_be":int(bool(texts["to_be"])),
        "has_rules":int(bool(texts["rules"])),"has_constraints":int(bool(texts["constraints"])),
        "has_risks":int(bool(texts["risks"])),"filtered_lines":rejected}
    features.update({name:int(bool(re.search(pat,text,re.I))) for name,pat in PATTERNS.items()})
    return features,text,texts


def extract(audit,eligibility,out):
    docs=set(pd.read_csv(eligibility,encoding="utf-8-sig").Key)
    rows=[]
    for line in (audit/"documents.jsonl").open(encoding="utf-8-sig"):
        d=json.loads(line)
        if d["key"] not in docs:continue
        f,text,sections=extract_doc(d)
        rows.append({KEY:d["key"],**f,"safe_text":text,**{f"text_{k}":v for k,v in sections.items()}})
    df=pd.DataFrame(rows)
    assert len(df)==len(docs) and df.Key.is_unique
    save(df.drop(columns=[c for c in df.columns if c.startswith("text_") or c=="safe_text"]),out/"concept_process_features_private.csv")
    print("Eligible",len(df),"; safe prose >= 20 words",df.safe_words.ge(20).sum())
    print("Feature counts",df[MARKERS].sum().to_dict())
    return df


def fit_direct(train,val,features,text=False):
    cols=[("stream",OneHotEncoder(handle_unknown="ignore"),[STREAM])]
    if features:cols.append(("features",StandardScaler(),features))
    if text:cols.append(("prose",TfidfVectorizer(ngram_range=(1,2),min_df=3,max_features=700,sublinear_tf=True),"safe_text"))
    pipe=make_pipeline(ColumnTransformer(cols),Ridge(alpha=10,solver="lsqr"))
    pipe.fit(train,np.log1p(train.y_true))
    return np.maximum(0,np.expm1(pipe.predict(val)))


def base_model(train,val,target,cut):
    if target=="hours":return pooled(train,val,cut,40)
    # Stream-only log Ridge. Do not invoke any contextual feature here.
    from sklearn.linear_model import Ridge
    pipe=make_pipeline(OneHotEncoder(handle_unknown="ignore",sparse_output=False),Ridge(alpha=1,solver="svd"))
    pipe.fit(train[[STREAM]],np.log1p(train.y_true))
    known=val[STREAM].isin(train[STREAM])
    p=np.full(len(val),train.y_true.median())
    p[known.to_numpy()]=np.maximum(0,np.expm1(pipe.predict(val.loc[known,[STREAM]])))
    return p


def fit_residual(full_train,train,val,target,cut,features):
    # For every training concept generate an out-of-time baseline prediction using completed work.
    residual=[]; indices=[]
    for i,r in train.iterrows():
        past=full_train[full_train.finish.lt(r.start)]
        if len(past)<40:continue
        p=base_model(past,train.loc[[i]],target,r.start)[0]
        residual.append(np.log1p(r.y_true)-np.log1p(p));indices.append(i)
    p0=base_model(full_train,val,target,cut)
    if len(indices)<20:return p0,len(indices)
    pipe=make_pipeline(StandardScaler(),Ridge(alpha=30))
    pipe.fit(train.loc[indices,features],residual)
    correction=np.clip(pipe.predict(val[features]),-np.log(1.7),np.log(1.7))
    return np.maximum(0,np.expm1(np.log1p(p0)+correction)),len(indices)


def run(h,features,out):
    usable=features[features.safe_words.ge(20)]
    x=h.merge(usable,on=KEY,how="inner",validate="one_to_one")
    relations=[]
    for target in ("hours","days"):
        sample=eligible(x,target)
        for f in STRUCTURE+MARKERS:
            if sample[f].nunique()<2:continue
            rho=spearmanr(sample[f],sample.y_true).statistic
            relations.append(dict(target=target,feature=f,n=len(sample),spearman=rho,
                n_positive=int(sample[f].gt(0).sum()),median_when_zero=sample.loc[sample[f].eq(0),"y_true"].median(),
                median_when_positive=sample.loc[sample[f].gt(0),"y_true"].median()))
    save(relations,out/"concept_process_feature_diagnostics.csv")
    rows=[]; pairs=[]; rng=np.random.default_rng(20261221)
    for period,cut,cap,end in ROUNDS:
        t,v=subsets(h,cut,cap,end)
        tx,vx=subsets(x,cut,cap,end)
        for target in ("hours","days"):
            full=eligible(t,target)
            train,val=eligible(tx,target).reset_index(drop=True),eligible(vx,target).reset_index(drop=True)
            if len(train)<20 or len(val)<5:continue
            y=val.y_true.to_numpy();truth=size_codes(val["Размер итоговый"])
            pred={"full_stream_only":base_model(full,val,target,cut),
                  "full_median":np.full(len(y),full.y_true.median()),
                  "paired_stream_ridge":fit_direct(train,val,[]),
                  "paired_stream_structure":fit_direct(train,val,STRUCTURE),
                  "paired_stream_markers":fit_direct(train,val,MARKERS),
                  "paired_stream_all":fit_direct(train,val,STRUCTURE+MARKERS),
                  "paired_stream_text":fit_direct(train,val,STRUCTURE+MARKERS,True)}
            pred["residual_structure"],nres=fit_residual(full,train,val,target,cut,STRUCTURE)
            pred["residual_markers"],_=fit_residual(full,train,val,target,cut,MARKERS)
            pred["residual_all"],_=fit_residual(full,train,val,target,cut,STRUCTURE+MARKERS)
            for name,p in pred.items():
                assert len(p)==len(y) and np.isfinite(p).all()
                rows.append(dict(period=period,target=target,method=name,train_N=len(train),
                    full_train_N=len(full),residual_N=nres,**metrics(y,p,truth,target)))
                if period in ("early","main"):
                    reference=pred["paired_stream_ridge"] if name.startswith("paired") else pred["full_stream_only"]
                    delta=abs(reference-y)-abs(p-y)
                    boot=rng.choice(delta,(4000,len(delta)),replace=True).mean(axis=1)
                    pairs.append(dict(period=period,target=target,method=name,gain=delta.mean(),
                        low=np.quantile(boot,.025),high=np.quantile(boot,.975)))
    d=pd.DataFrame(rows)
    save(d,out/"concept_process_metrics.csv");save(pd.DataFrame(pairs),out/"concept_process_bootstrap.csv")
    print("Usable historical",len(x))
    print(d[d.period.isin(["early","main"])].pivot_table(index="method",columns=["target","period"],values="MAE").round(2).to_string())
    print(d[d.period.isin(["early","main"])].groupby(["period","target"])[["train_N","N"]].first().to_string())


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("xls",type=Path);p.add_argument("audit",type=Path)
    p.add_argument("eligibility",type=Path);p.add_argument("out",type=Path);a=p.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    h,_=load_history(a.xls,include_early_context=True)
    run(prepare(h),extract(a.audit,a.eligibility,a.out),a.out)

