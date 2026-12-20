"""Локальный инструмент без API-ключей, сетевых запросов и внешних сервисов."""
from __future__ import annotations

import argparse
import base64
import binascii
from datetime import date
import io
import json
import os
from pathlib import Path
import re
import sys
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse
from xml.etree import ElementTree as ET

import joblib
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
STUDY=HERE.parent
MODEL_DIR=Path(os.environ.get("PETROVICH_MODEL_DIR", STUDY/"model" if (STUDY/"model").exists() else STUDY.parent/"artifacts/model_run"))
sys.path.insert(0,str(STUDY / 'src'))
from concept_process_study import extract_doc
from concept_snapshot import VERSION
from gpt_candidate import forecast
from duration_risk import risk_for
from risk_guarded_candidate import predict_guarded, CONCEPT_REASONS
from risk_classifier import select_budget
from core import sizes
from study import STREAM

MODEL_PATH=MODEL_DIR/"point_model.joblib"
RISK_PATH=MODEL_DIR/"stream_risk.json"
RISK_MODEL_PATH=MODEL_DIR/"risk_model.joblib"
GUARDED_RISK_PATH=MODEL_DIR/"guarded_days90.joblib"
RISK_REFERENCE_PATH=MODEL_DIR/"risk_reference.json"
CONTROL_RISK_PATH=MODEL_DIR/"control_risk.csv"
CONTROL_BASE_PATH=MODEL_DIR/"control_predictions.csv"
CONTROL_CONCEPT_PATH=MODEL_DIR/"control_concept_audit.csv"
SCORES=("integration","dependencies","complexity")
RISK_KEYS=("days_90","days_180","hours_80","hours_320")
RISK_LABELS={"days_90":"Срок ≥90 дней","days_180":"Срок ≥180 дней",
             "hours_80":"Трудозатраты ≥80 ч","hours_320":"Extreme L ≥320 ч"}
W="{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
MAX_BYTES=10*1024*1024

QUESTIONS = {
    "integration": {
        "title":"Интеграции",
        "question":"Потребуется ли менять автоматический обмен данными между системами?",
        "answers":[
            "0 — локальное изменение, обмен не описан",
            "1 — используется существующий обмен или отдельная загрузка",
            "2 — новый или изменяемый API, синхронизация, миграция или межсистемный обмен"],
    },
    "dependencies":{
        "title":"Зависимости",
        "question":"От кого или чего зависит выполнение инициативы?",
        "answers":[
            "0 — дополнительных предусловий в тексте нет",
            "1 — есть явная предпосылка, согласование, другой участник или зависимый объект",
            "2 — несколько предусловий, внешняя команда, подрядчик, другой проект или блокировка"],
    },
    "complexity":{
        "title":"Сложность процесса",
        "question":"Насколько изменяется сам бизнес-процесс?",
        "answers":[
            "0 — локальное поле, настройка или одно правило",
            "1 — несколько шагов, правил или ветвей",
            "2 — многоступенчатый процесс, состояния, роли, существенные исключения или согласованность данных"],
    }
}

PROMPT="""Оцени только предоставленный фрагмент концепции до начала реализации.
Не используй количество требований, фактическое время, итоговый размер, статусы завершения и предполагаемое число задач.
Не угадывай часы или дни. Ноль означает, что в тексте нет явного признака.
Оцени изменение, которое требуется, а не все функции существующей системы.
Верни только JSON: {"integration":0,"dependencies":0,"complexity":0,"evidence":{"integration":"","dependencies":"","complexity":""}}.
Допустимые оценки — целые 0, 1, 2. Обоснуй каждую оценку короткой цитатой или пояснением из текста.
"""
PROMPT+="\n".join(f"{value['title']}. {value['question']}\n"+"\n".join(value["answers"]) for value in QUESTIONS.values())


def ptext(node):
    result=[]
    def visit(el):
        if el is not node and el.tag in (W+"p",W+"del"):
            return
        if el.tag==W+"t":result.append(el.text or "")
        elif el.tag==W+"tab":result.append("\t")
        elif el.tag in (W+"br",W+"cr"):result.append("\n")
        for child in el:visit(child)
    visit(node)
    return "".join(result).strip()


def extract_file(name,data):
    if len(data)>MAX_BYTES:raise ValueError("Размер документа превышает 10 МБ.")
    suffix=Path(name).suffix.lower()
    headings=[]
    if suffix==".docx":
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            xml=archive.getinfo("word/document.xml")
            if xml.file_size>16*1024*1024:raise ValueError("Слишком большой текст внутри DOCX.")
            root=ET.fromstring(archive.read(xml))
        lines=[]
        for p in root.iter(W+"p"):
            line=ptext(p)
            if not line:continue
            lines.append(line)
            style=p.find(W+"pPr/"+W+"pStyle")
            sty=style.attrib.get(W+"val","") if style is not None else ""
            if re.search(r"heading|заголов|^\d+$",sty,re.I) or re.match(r"^\d+(?:\.\d+)*[.)]?\s+\S",line):
                if len(line)<220:headings.append({"text":line,"style":sty})
        text="\n".join(lines)
    elif suffix in (".txt",".md"):
        text=data.decode("utf-8-sig")
        lines=text.splitlines()
        for line in lines:
            if re.match(r"^\s*(?:\*|#|\d+[.)])",line) and len(line)<140:
                headings.append({"text":line,"style":"text"})
    else:raise ValueError("Поддерживаются DOCX, TXT и MD.")
    versions=VERSION.findall(text)
    # В ранее полученном архиве четыре абзаца служебных метаданных экспортера.
    # Для остальных документов добавляем четыре пустые строки для единого разбора текста.
    header_lines=4 if re.search(r"^Страница Confluence:",text,re.M) and "Инициатива в Jira" in "\n".join(lines[:4]) else 0
    body="\n".join(lines[header_lines:])
    features,_,sections=extract_doc({"text":"\n"*4+body,"headings":headings})
    safe="\n\n".join(f"{name}: {value}" for name,value in sections.items() if value)
    field_names={"problem":"Текущая проблема","as_is":"Текущий процесс","to_be":"Будущий процесс",
        "rules":"Бизнес-правила","constraints":"Ограничения","risks":"Риски"}
    safe="\n\n".join(f"{field_names[name]}\n{value}" for name,value in sections.items() if value)
    size_hint=bool(re.search(r"\b(?:размерност\w*|размер\w*\s+инициатив\w*|инициатив\w*\s+размер\w*)\b",safe,re.I))
    return {"safe_text":safe[:30000],"source_excerpt":body[:30000],"safe_words":features["safe_words"],
        "embedded_version":versions[0] if len(versions)==1 else "",
        "version_count":len(versions),"multiple_versions":len(versions)>1,"size_hint":size_hint}


def parse_date(v):
    try:return date.fromisoformat(v)
    except (ValueError,TypeError):return None


def approval(payload):
    if payload.get("mode")!="extended":return False,"Выбран базовый режим."
    if not payload.get("confirmed"):return False,"Подтвердите доступность сведений до начала работ."
    scores=payload.get("scores",{})
    if not all(type(scores.get(x)) is int and scores[x] in (0,1,2) for x in SCORES):
        return False,"Ответьте на все три вопроса или импортируйте проверенную оценку."
    context=payload.get("context")
    assessment=parse_date(payload.get("assessment_date"))
    version=parse_date(payload.get("version_date"))
    embedded=parse_date(payload.get("embedded_version"))
    if not assessment:return False,"Укажите дату оценки."
    if payload.get("multiple_versions"):return False,"В файле несколько версий. Выберите одну раннюю версию."
    if payload.get("size_hint"):return False,"В выделенном тексте указан размер инициативы. Выберите раннюю версию без этой оценки."
    if embedded and version!=embedded:return False,"Указанная дата расходится с датой версии в документе."
    if context=="historical":
        if not version:return False,"Для исторической инициативы нужна дата версии."
        if version>=assessment:return False,"Для исторической проверки версия должна быть датирована раньше дня оценки."
    elif context=="new":
        if assessment!=date.today():return False,"Для новой оценки используйте сегодняшнюю дату и подтверждение доступности данных."
        if version and version>assessment:return False,"Дата версии позже даты оценки."
        if payload.get("version_date") and version is None:return False,"Некорректная дата версии."
    else:return False,"Выберите контекст оценки."
    return True,"Дополнительные оценки подтверждены пользователем."


class Estimator:
    def __init__(self):
        self.bundle=joblib.load(MODEL_PATH)
        self.risk=json.loads(RISK_PATH.read_text(encoding="utf-8"))
        self.risk_model=joblib.load(RISK_MODEL_PATH)
        self.guard=joblib.load(GUARDED_RISK_PATH)
        self.risk_reference=json.loads(RISK_REFERENCE_PATH.read_text(encoding="utf-8"))

    def config(self):
        return {"streams":sorted(self.bundle["baseline"]["hours_by_stream"]),"questions":QUESTIONS,
            "prompt":PROMPT,"today":date.today().isoformat(),
            "private":True,"network_api":False,"risk_labels":RISK_LABELS}

    def control_portfolio(self):
        stored=pd.read_csv(CONTROL_RISK_PATH)
        base=pd.read_csv(CONTROL_BASE_PATH)
        audit=pd.read_csv(CONTROL_CONCEPT_PATH)
        data=stored[["Key",STREAM]].merge(base,on="Key",validate="one_to_one").merge(
            audit[["Key","reason","strict_eligible"]],on="Key",validate="one_to_one")
        if len(data)!=47 or not data.Key.is_unique:
            raise ValueError("Контрольный набор должен содержать 47 уникальных инициатив.")
        original,scores,applied=predict_guarded(self.risk_model,self.guard,data[["Key",STREAM]])
        flags={};previous={};cuts={}
        for i,k in enumerate(RISK_KEYS):
            flags[k],cutoff=select_budget(scores[k],.4,20261222+i)
            previous[k],_=select_budget(original[k],.4,20261222+i)
            np.testing.assert_array_equal(previous[k],stored[k+"_review"].to_numpy(dtype=bool))
            np.testing.assert_allclose(original[k],stored[k+"_score"],atol=5.1e-7,rtol=0)
            tied=np.isclose(scores[k],cutoff,rtol=0,atol=1e-12)
            cuts[k]={"cutoff":cutoff,"tied":int(tied.sum()),"selected_from_tie":int((flags[k]&tied).sum())}
        rows=[]
        for i,r in data.reset_index(drop=True).iterrows():
            review={k:bool(flags[k][i]) for k in RISK_KEYS}
            before={k:bool(previous[k][i]) for k in RISK_KEYS}
            rows.append({"key":str(r["Key"]),"stream":str(r[STREAM]),"hours":float(r["Трудозатраты, ч"]),
                "days":float(r["Длительность, дни"]),"size":str(r["Размер"]),"scores":{k:float(scores[k][i]) for k in RISK_KEYS},
                "review":review,"previous_review":before,"flag_count":sum(review.values()),
                "guard_applied":bool(applied[i]),"expert_review":any(review.values()) or any(before.values()),
                "concept_action":CONCEPT_REASONS.get(r.reason,str(r.reason)),"concept_verified":bool(r.strict_eligible)})
        count={k:int(flags[k].sum()) for k in RISK_KEYS}
        return {"total":len(rows),"budget":.4,"counts":count,"ties":cuts,"gpt_applied":0,
            "guard_applied":int(applied.sum()),"changed_review":sum(r["review"]!=r["previous_review"] for r in rows),
            "expert_review":sum(r["expert_review"] for r in rows),
            "concept_pending":sum(not r["concept_verified"] for r in rows),
            "any_review":sum(r["flag_count"]>0 for r in rows),"all_four":sum(r["flag_count"]==4 for r in rows),
            "long_and_large":sum(r["review"]["days_90"] and r["review"]["hours_80"] for r in rows),"rows":rows}

    def calculate(self,payload):
        stream=" ".join(str(payload.get("stream","")).split())
        rows=pd.DataFrame({"Key":["LOCAL"],STREAM:[stream]})
        base_h,days=forecast(self.bundle,rows)
        applicable,reason=approval(payload)
        if applicable and self.bundle["correction"] is None: applicable,reason=False,"Модель обучена без смысловой разметки."
        final=base_h.copy()
        contributions=[]
        if applicable:
            scores=payload["scores"]
            frame=pd.DataFrame([{k:scores[k] for k in SCORES}])
            rows=rows.assign(**{k:scores[k] for k in SCORES})
            final,_=forecast(self.bundle,rows)
            pipe=self.bundle["correction"]
            scaler=pipe.named_steps["standardscaler"]
            ridge=pipe.named_steps["ridge"]
            z=scaler.transform(frame)[0]
            raw=z*ridge.coef_
            contributions=[{"feature":k,"score":scores[k],"standardized":float(z[i]),
                "log_contribution":float(raw[i])} for i,k in enumerate(SCORES)]
            rows=rows.assign(verified_early_concept=True)
        h=float(final[0]);d=float(days[0]);b=float(base_h[0])
        base_size=sizes([b])[0];size=sizes([h])[0]
        if size=="extreme L":size="Extreme L"
        risk=risk_for(self.risk,stream)
        day=risk["days"];hour=risk["hours"]
        flags=[]
        old_scores,new_scores,guard_applied=predict_guarded(self.risk_model,self.guard,rows)
        priority={k:{"score":float(new_scores[k][0]),"threshold":self.risk_reference[k]["threshold"],
            "review":bool(new_scores[k][0]>=self.risk_reference[k]["threshold"])} for k in RISK_KEYS}
        for k,entry in priority.items():
            if entry["review"]:flags.append(f"{RISK_LABELS[k]}: приоритет выше или равен историческому порогу проверки.")
        old90=float(old_scores["days_90"][0]);new90=float(new_scores["days_90"][0])
        if old90>=self.risk_reference["days_90"]["threshold"] and not priority["days_90"]["review"]:
            flags.append("Осторожная поправка снизила риск 90+ дней ниже порога. Сохраняется экспертная проверка исходного предупреждения.")
        if applicable and any(payload["scores"][k]==2 for k in SCORES):
            flags.append("Один или несколько смысловых признаков оценены на 2. Уточнить объём с ИТ-лидом.")
        if payload.get("unclear_scope"):flags.append("Объём работ или этапы согласования пока неизвестны.")
        if payload.get("external_wait"):flags.append("Есть внешний срок, зависимость или ожидание. Требуется отдельная календарная оценка.")
        minimum_days=None
        if payload.get("minimum_days") not in (None,""):
            minimum_days=float(payload["minimum_days"])
            if not np.isfinite(minimum_days) or not 0<=minimum_days<=3650:raise ValueError("Известный минимальный срок должен быть от 0 до 3650 дней.")
            if minimum_days>d:flags.append("Указанный минимальный срок превышает прогноз Ridge. Для плана учитывать известное ограничение.")
            if minimum_days>=180:flags.append("По подтверждённому пользователем ограничению это сверхдлительная инициатива (от 180 дней).")
            elif minimum_days>=90:flags.append("По подтверждённому пользователем ограничению это длительная инициатива (от 90 дней).")
        if size in ("L","XL","Extreme L"):flags.append("Прогноз относится к крупному размеру. Нужна экспертная оценка.")
        return {"hours":round(h,2),"days":round(d,2),"size":size,"base_hours":round(b,2),
            "base_size":base_size,"delta":round(h-b,2),"applied":applicable,"reason":reason,
            "direction_known":stream in self.bundle["baseline"]["hours_by_stream"],
            "contributions":contributions,"minimum_days":minimum_days,
            "planning_floor":round(max(d,minimum_days),2) if minimum_days is not None else None,
            "log_shift":float(np.clip(sum(x["log_contribution"] for x in contributions),-np.log(1.7),np.log(1.7))),
            "risk":{"days_n":day["n"],"hours_n":hour["n"],"days_p90":day["p90"],"hours_p90":hour["p90"],
                "days_90":day["days_90"],"days_180":day["days_180"],"hours_80":hour["hours_80"],
                "hours_320":hour["hours_320"],"priority":priority,"flags":flags,
                "guard":{"applied":bool(guard_applied[0]),"weight":self.guard["weight"],"old_score":old90,"new_score":new90},
                "expert_review":bool(flags)}}


class Handler(BaseHTTPRequestHandler):
    def send_json(self,obj,status=200):
        encoded=json.dumps(obj,ensure_ascii=False,allow_nan=False).encode("utf-8")
        self.send_response(status);self.send_header("Content-Type","application/json; charset=utf-8")
        self.send_header("Content-Length",str(len(encoded)));self.send_header("Cache-Control","no-store")
        self.end_headers();self.wfile.write(encoded)

    def valid_host(self):
        return self.headers.get("Host","").split(":")[0] in ("localhost","127.0.0.1")

    def do_GET(self):
        if not self.valid_host():self.send_error(403);return
        path=urlparse(self.path).path
        if path=="/api/config":self.send_json(self.server.estimator.config());return
        if path=="/api/control-risk":self.send_json(self.server.estimator.control_portfolio());return
        filename={"/":"index.html","/index.html":"index.html","/styles.css":"styles.css","/app.js":"app.js"}.get(path)
        if not filename:self.send_error(404);return
        data=(HERE/filename).read_bytes()
        kind={"html":"text/html","css":"text/css","js":"text/javascript"}[filename.rsplit(".",1)[1]]
        self.send_response(200);self.send_header("Content-Type",kind+"; charset=utf-8")
        self.send_header("Content-Length",str(len(data)));self.send_header("Cache-Control","no-store")
        self.send_header("X-Content-Type-Options","nosniff")
        self.send_header("Content-Security-Policy","default-src 'self'; style-src 'self'; script-src 'self'; connect-src 'self'; object-src 'none'; base-uri 'none'")
        self.end_headers();self.wfile.write(data)

    def do_POST(self):
        if not self.valid_host():self.send_error(403);return
        if self.headers.get("Origin") and self.headers["Origin"]!=f"http://{self.headers.get('Host')}":
            self.send_error(403);return
        try:
            n=int(self.headers.get("Content-Length",0))
            if n>MAX_BYTES*2:raise ValueError("Слишком большой запрос.")
            payload=json.loads(self.rfile.read(n))
            if urlparse(self.path).path=="/api/forecast":
                self.send_json(self.server.estimator.calculate(payload))
            elif urlparse(self.path).path=="/api/extract":
                data=base64.b64decode(payload["content"],validate=True)
                self.send_json(extract_file(payload["name"],data))
            else:self.send_error(404)
        except (ValueError,KeyError,UnicodeDecodeError,ET.ParseError,zipfile.BadZipFile,binascii.Error) as e:
            self.send_json({"error":str(e)},400)

    def log_message(self,format,*args):
        # Тексты концепций и пользовательский ввод не записываются в журнал запросов.
        pass


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--port",type=int,default=8791);a=p.parse_args()
    from http.server import SimpleHTTPRequestHandler
    from functools import partial
    server=ThreadingHTTPServer(("127.0.0.1",a.port),partial(SimpleHTTPRequestHandler,directory=str(STUDY/"docs")))
    print(f"Локальный инструмент: http://127.0.0.1:{a.port}/",flush=True)
    server.serve_forever()

if __name__=="__main__":
    main()


