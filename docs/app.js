/* Pure calculation from the model's exported aggregates. */
(function(root){
  "use strict";
  function normalize(value){ return String(value??"").trim().replace(/\s+/g," "); }
  function countSystems(value){ const names=String(value??"").split(",").map(x=>x.trim().toLocaleLowerCase("ru")).filter(Boolean);return new Set(names).size; }
  function estimate(model,input){
    const stream=normalize(input.stream),team=normalize(input.team);
    const count=countSystems(input.systems),band=count===1?"1":count>=2&&count<=3?"2–3":null;
    const group=model.groups.find(r=>r.stream===stream&&r.team===team&&r.band===band);
    const eligible=Boolean(stream&&team&&count>0&&count<=3&&group);
    const n=eligible?group.n:0,g=eligible?group.median:null,w=n/(n+model.alpha);
    const hours=model.overall_hours+w*((g??model.overall_hours)-model.overall_hours);
    let reason=eligible?"Сглаженная медиана группы":"Общая медиана: новая группа";
    if(!stream||!team||count===0)reason="Общая медиана: неполные входные данные";
    else if(count>=4)reason="Общая медиана: 4 и более систем";
    const known=Object.prototype.hasOwnProperty.call(model.ridge_coefficients,stream);
    const coefficient=known?model.ridge_coefficients[stream]:null;
    const logDays=known?model.ridge_intercept+coefficient:null;
    const rawDays=known?Math.max(0,Math.expm1(logDays)):model.overall_days;
    const size=hours<16?"XS":hours<40?"S":hours<80?"M":hours<160?"L":hours<320?"XL":"Extreme L";
    return {hours,days:size==="Extreme L"?null:rawDays,size,count,n,groupMedian:g,weight:w,reason,eligible,coefficient,logDays,known};
  }
  if(typeof module!=="undefined"&&module.exports){module.exports={estimate,countSystems,normalize};return;}
  root.estimateInitiative=estimate;
  const model=root.ESTIMATION_MODEL;
  const byId=id=>document.getElementById(id);
  const show=(id,value)=>{byId(id).textContent=value;};
  const fmt=(n,d=2)=>n===null?"—":new Intl.NumberFormat("ru-RU",{minimumFractionDigits:d,maximumFractionDigits:d}).format(n);
  const pct=n=>fmt(n*100,1)+"%";
  if(!model){show("demo-scope","Параметры модели отсутствуют. Запустите export_demo.py по инструкции.");return;}
  show("demo-scope",model.scope==="public"?"Открытое демо на двух обезличенных агрегированных группах. Исходные строки, ключи и тексты не передаются.":"Локальный калькулятор с полным набором агрегированных параметров обученной модели. Исходные строки не загружаются.");
  function addOptions(id,items){const el=byId(id);for(const item of [...new Set(items)].sort((a,b)=>a.localeCompare(b,"ru"))){const opt=document.createElement("option");opt.value=item;el.appendChild(opt);}}
  addOptions("streams",Object.keys(model.ridge_coefficients));addOptions("teams",model.groups.map(r=>r.team));
  let last=null;
  function refresh(){
    const input={stream:byId("stream").value,team:byId("team").value,systems:byId("systems").value};
    const r=estimate(model,input);last={input,r};
    show("hours",fmt(r.hours));show("days",r.days===null?"Уточнить":fmt(r.days));show("size",r.size);show("reason",r.reason);
    show("system-count",r.count||"Неизвестно");show("similar",r.n);show("overall",fmt(model.overall_hours,0)+" ч");show("group-median",r.groupMedian===null?"—":fmt(r.groupMedian)+" ч");
    show("weight",pct(r.weight));show("global-weight",pct(1-r.weight));byId("group-weight").style.width=pct(r.weight).replace(",",".");
    const number=fmt(model.overall_hours,0);
    show("hours-formula",r.eligible?number+" + "+r.n+"/("+r.n+" + "+model.alpha+") × ("+fmt(r.groupMedian)+" − "+number+") = "+fmt(r.hours)+" ч":"Общая медиана = "+number+" ч");
    const sign=r.coefficient!==null&&r.coefficient<0?" − ":" + ";
    const dayExpr=r.known?"exp("+fmt(model.ridge_intercept,4)+sign+fmt(Math.abs(r.coefficient),4)+") − 1 = "+fmt(Math.max(0,Math.expm1(r.logDays)))+" дня":"Неизвестное направление → медиана "+fmt(model.overall_days,0)+" дней";
    show("days-formula",r.days===null?"Extreme L: численный плановый срок требует отдельной оценки.":dayExpr);
    const flag=!r.eligible||r.hours>=80;
    show("risk",flag?"Рекомендуется уточнить объём с ИТ-лидом. Признаки неполные, группа неоднозначна или прогноз крупный.":"Предварительный ориентир. Даже небольшая оценка может скрывать крупную работу — уточните интеграции и объём перед планированием.");
  }
  function setExample(e){for(const id of ["stream","team","systems"])byId(id).value=e[id];refresh();}
  for(const e of model.examples){const b=document.createElement("button");b.type="button";b.className="example";b.textContent=e.title;b.addEventListener("click",()=>setExample(e));byId("examples").appendChild(b);}
  byId("calculate").addEventListener("click",refresh);
  byId("clear").addEventListener("click",()=>{for(const id of ["stream","team","systems"])byId(id).value="";refresh();});
  for(const id of ["stream","team","systems"]){byId(id).addEventListener("change",refresh);byId(id).addEventListener("input",refresh);}
  byId("download").addEventListener("click",()=>{
    if(!last)return;
    const e=x=>{let s=String(x??"");if(/^[=+\-@\t\r]/.test(s))s="'"+s;return '"'+s.replaceAll('"','""')+'"';};
    const {input,r}=last;const rows=[["Направление","Команда","Системы","Трудозатраты, ч","Длительность, дни","Размер","Причина"],
       [input.stream,input.team,input.systems,r.hours.toFixed(2),r.days===null?"":r.days.toFixed(2),r.size,r.reason]];
    const blob=new Blob(["\ufeff"+rows.map(a=>a.map(e).join(";")).join("\r\n")],{type:"text/csv;charset=utf-8"});
    const url=URL.createObjectURL(blob),a=document.createElement("a");a.href=url;a.download="оценка_инициативы.csv";a.click();URL.revokeObjectURL(url);
  });
  setExample(model.examples[0]);
})(typeof window!=="undefined"?window:globalThis);
