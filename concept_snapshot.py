"""Audit only timestamp-eligible concept sections, avoiding final Excel metadata as input."""
import argparse
import json
import re
from collections import Counter
from pathlib import Path
import pandas as pd
from study import load_history, KEY

VERSION = re.compile(r"^Страница Confluence:.*?версия\s+\d+\s+от\s+(\d{4}-\d{2}-\d{2})", re.I|re.M)
SECTION = re.compile(r"какие\s+информационные\s+системы\s+задействованы|список\s+информационных\s+систем|системы[-–— ]источники\s+получения\s+данных",re.I)
NEXT = re.compile(r"^\s*\*?\s*(?:пункт\s*)?\d+(?:\.\d+)*(?:[.)])?\s+(?:опциональн|модел[ьи]|описан|бизнес|огранич|предполага|требован|сценари|дополнительн|проч|критери|вклад|процесс|риск|способ)",re.I)
STREAM_LABEL=re.compile(r"^\s*(?:стрим[-\s]*инициатор|stream\s*инициатор|направление[-\s]*инициатор)\s*[:–—]?\s*(.*)$",re.I)
LEAD_LABEL=re.compile(r"^\s*лидирующая\s+команда\s*[:–—]?\s*(.*)$",re.I)


def extract(audit, history):
    registry=set(json.loads((audit/"findings.json").read_text(encoding="utf-8"))["registry_table_keys"])
    starts=history.set_index(KEY).start
    rows=[]; exclusion=Counter()
    for line in (audit/"documents.jsonl").open(encoding="utf-8-sig"):
        doc=json.loads(line)
        key=doc["key"]
        if doc["control"] or key not in starts.index:
            exclusion["control_or_unmatched"]+=1
            continue
        if key in registry:
            exclusion["registry"]+=1; continue
        versions=VERSION.findall(doc["text"])
        if len(versions)!=1 or re.search(r"^Задача Jira\s*\(",doc["text"],re.I|re.M):
            exclusion["not_single_dated_confluence"]+=1; continue
        date=pd.Timestamp(versions[0])
        if date>=starts[key].normalize():
            exclusion["same_day_or_later"]+=1; continue
        exclusion["eligible"]+=1
        lines=doc["text"].splitlines()
        # The exporter prepends current XLS title & Jira metadata, so skip the four opening lines.
        # Only the version-dated body and its explicit sections are considered.
        lines=lines[4:]
        sections=[]
        for i,line in enumerate(lines):
            if len(line)>180 or not SECTION.search(line):
                continue
            end=i+1
            while end<len(lines):
                if NEXT.search(lines[end]) or (lines[end].lstrip().startswith("*") and re.search(r"^\s*\*\s*(?:пункт\s*)?\d",lines[end],re.I)):
                    break
                end+=1
            content=lines[i+1:end]
            # Do not silently include the rest of a document when heading is malformed.
            sections.append((line,content,end<len(lines)))
        if len(sections)==1:
            heading,contents,closed=sections[0]
            text="\n".join(contents).strip()
            status="nonempty" if text and closed else "empty" if not text else "unbounded"
        else:
            heading="";text=""; status="missing" if not sections else "multiple"
        def role(pattern):
            matches=[]
            for i,line in enumerate(lines):
                m=pattern.match(line)
                if m:
                    value=m[1].strip()
                    if not value and i+1<len(lines):
                        value=lines[i+1].strip()
                    matches.append(value)
            return " | ".join(matches)
        rows.append({KEY:key,"version_date":date.date().isoformat(),
            "start_date":str(starts[key]),"section_heading":heading,"section_text":text,
            "section_status":status,"explicit_stream":role(STREAM_LABEL),"explicit_lead":role(LEAD_LABEL)})
    return pd.DataFrame(rows), exclusion


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("xls",type=Path);p.add_argument("audit",type=Path);p.add_argument("out",type=Path)
    a=p.parse_args()
    h,_=load_history(a.xls,include_early_context=True)
    rows,counts=extract(a.audit,h)
    a.out.mkdir(exist_ok=True,parents=True)
    rows.to_csv(a.out/"early_concept_sections_private.csv",index=False,encoding="utf-8-sig")
    (a.out/"concept_eligibility.json").write_text(json.dumps(counts,ensure_ascii=False,indent=2),encoding="utf-8")
    print("Eligibility",dict(counts))
    print(rows.section_status.value_counts().to_string())
    print("Explicit roles",rows.explicit_stream.ne("").sum(),rows.explicit_lead.ne("").sum())
    for i,r in rows.reset_index(drop=True).iterrows():
        if r.section_status=="nonempty":
            print(i, " | ".join(r.section_text.splitlines())[:200])

if __name__=="__main__":
    main()

