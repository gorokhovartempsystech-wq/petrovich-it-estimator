"use strict";
const $=id=>document.getElementById(id);
let config=null,mode="basic",documentInfo={},last=null,lastInputs=null,portfolio=null;
const keys=["integration","dependencies","complexity"];
const riskKeys=["days_90","days_180","hours_80","hours_320"];

async function request(path,payload) {
  const response=await fetch(path,payload===undefined?{}:{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(payload)});
  const data=await response.json();
  if(!response.ok)throw new Error(data.error||"Ошибка локального инструмента.");
  return data;
}
function fmt(n){return Number(n).toLocaleString("ru-RU",{maximumFractionDigits:2});}
function pct(n){return (100*n).toLocaleString("ru-RU",{maximumFractionDigits:1})+"%";}
function riskDisplay(key,value){return key==="days_180"?fmt(100*value)+"/100":pct(value);}
function switchMode(next){
  mode=next;
  $("extended").hidden=mode==="basic";
  for(const [id,test] of [["basic-tab",mode==="basic"],["extended-tab",mode==="extended"]]){
    $(id).classList.toggle("active",test);$(id).setAttribute("aria-pressed",test);
  }
  $("error").textContent="";
}
function questions(){
  const target=$("questions");
  target.replaceChildren();
  for(const key of keys){
    const q=config.questions[key],field=document.createElement("fieldset");
    field.className="question";
    const legend=document.createElement("legend");legend.textContent=q.title;field.append(legend);
    const description=document.createElement("p");description.textContent=q.question;field.append(description);
    q.answers.forEach((text,i)=>{
      const label=document.createElement("label");label.className="choice";
      const radio=document.createElement("input");radio.type="radio";radio.name=key;radio.value=String(i);radio.id=key+"-"+i;
      const span=document.createElement("span");span.textContent=text;label.append(radio,span);field.append(label);
    });
    const input=document.createElement("textarea");input.className="evidence";input.id=key+"-evidence";input.rows=2;input.placeholder="Обоснование по тексту (необязательно)";
    input.setAttribute("aria-label","Обоснование: "+q.title);field.append(input);target.append(field);
  }
}
function scoreValues(){
  const out={};
  for(const key of keys){const checked=document.querySelector('input[name="'+key+'"]:checked');if(checked)out[key]=Number(checked.value);}
  return out;
}
function payload(){
  return {stream:$("stream").value,mode,scores:scoreValues(),confirmed:$("confirmed").checked,
    context:$("context").value,assessment_date:$("assessment").value,version_date:$("version").value,
    embedded_version:documentInfo.embedded_version||"",multiple_versions:documentInfo.multiple_versions||false,
    size_hint:documentInfo.size_hint||false,external_wait:$("external-wait").checked,unclear_scope:$("unclear-scope").checked,minimum_days:$("minimum-days").value};
}
function write(id,value){$(id).textContent=value;}
function render(data){
  last=data;
  write("hours",fmt(data.hours));write("days",fmt(data.days));write("size",data.size);
  write("status",data.reason+(data.direction_known?"":" Направление отсутствует в истории, использован общий ориентир."));
  write("base",fmt(data.base_hours)+" ч");write("delta",(data.delta>0?"+":"")+fmt(data.delta)+" ч");write("final",fmt(data.hours)+" ч");
  write("explanation",data.applied?"Базовый прогноз скорректирован по трём оценкам. Часы: exp(ln(1 + базовые часы) + "+data.log_shift.toFixed(3)+") − 1. Дни рассчитаны независимо.":"Часы — взвешенная медиана направления и общей истории (вес 40). Дни — Ridge по направлению.");
  $("contributions").hidden=!data.applied;
  $("contribution-list").replaceChildren();
  for(const f of data.contributions){
    const row=document.createElement("div");row.className="contribution";
    const name=document.createElement("span");name.textContent=config.questions[f.feature].title+" · "+f.score;
    const value=document.createElement("b");value.textContent=(f.log_contribution>0?"+":"")+f.log_contribution.toFixed(3);
    row.append(name,value);$("contribution-list").append(row);
  }
  const r=data.risk;
  write("p90-days",fmt(r.days_p90));write("p90-hours",fmt(r.hours_p90));write("risk90",pct(r.days_90));write("risk180",pct(r.days_180));write("risk80",pct(r.hours_80));write("risk320",pct(r.hours_320));
  for(const key of riskKeys){const p=r.priority[key];write("priority-"+key,riskDisplay(key,p.score));const badge=$("flag-"+key);badge.textContent=p.review?"Уточнить":"Ниже порога";badge.classList.toggle("active",p.review);badge.title="Порог: "+riskDisplay(key,p.threshold);}
  const guard=r.guard;
  write("risk-guard",guard.applied?"Осторожная поправка риска 90+ дней применена: "+pct(guard.old_score)+" → "+pct(guard.new_score)+". Вес новых оценок — 25%.":"Поправка риска 90+ дней не применена. Для её расчёта подтвердите три оценки ранней концепции.");
  const box=$("risk-flags");box.replaceChildren();
  if(r.flags.length){const title=document.createElement("strong");title.textContent="Рекомендуется уточнить оценку";box.append(title);
    const list=document.createElement("ul");for(const f of r.flags){const li=document.createElement("li");li.textContent=f;list.append(li);}box.append(list);
  }else{box.textContent="Дополнительные факторы риска не отмечены. Длительные инициативы всё равно могут встречаться.";}
  $("planning-floor").hidden=data.planning_floor===null;
  if(data.planning_floor!==null)write("planning-floor","Известный минимум: "+fmt(data.minimum_days)+" дн. Плановый ориентир: не меньше "+fmt(data.planning_floor)+" дн. Прогноз Ridge показан отдельно.");
  $("download").disabled=false;
}
async function calculate(){
  $("calculate").disabled=true;
  $("error").textContent="";
  try{const submitted=payload();const data=await request("/api/forecast",submitted);lastInputs=submitted;render(data);}
  catch(e){$("error").textContent=e.message;}finally{$("calculate").disabled=false;}
}
async function upload(){
  const f=$("file").files[0];
  if(!f)return;
  $("confirmed").checked=false;
  for(const key of keys){document.querySelectorAll('input[name="'+key+'"]').forEach(x=>x.checked=false);$(key+"-evidence").value="";}
  documentInfo={};$("gpt-json").value="";$("gpt-status").textContent="";$("excerpt").value="";
  write("file-status","Читаем документ локально…");
  try{
    if(f.size>10*1024*1024)throw new Error("Размер документа превышает 10 МБ.");
    const buffer=new Uint8Array(await f.arrayBuffer());
    let bytes="";
    for(let i=0;i<buffer.length;i+=16384)bytes+=String.fromCharCode(...buffer.slice(i,i+16384));
    const data=await request("/api/extract",{name:f.name,content:btoa(bytes)});
    documentInfo=data;$("source-details").hidden=false;write("source-preview",data.source_excerpt);
    $("excerpt").value=data.safe_text;
    $("version").value=data.embedded_version||"";
    write("file-status",f.name+" · выделено "+data.safe_words+" слов"+(data.embedded_version?" · версия "+data.embedded_version:" · дата версии не извлечена")+(data.multiple_versions?" · несколько версий, требуется уточнение":"")+(data.size_hint?" · указана размерность, требуется другой текст":""));
    if(data.safe_words<20)write("gpt-status","Мало подходящего текста. Выделите допустимый фрагмент вручную или ответьте на вопросы самостоятельно.");
  }catch(e){documentInfo={};$("source-details").hidden=true;$("excerpt").value="";write("file-status",e.message);}
}
async function copyPrompt(){
  const valueText=$("excerpt").value.trim();
  if(!valueText){write("gpt-status","Сначала загрузите концепцию или вставьте допустимый фрагмент.");return;}
  const value=config.prompt+"\n\nФРАГМЕНТ КОНЦЕПЦИИ:\n"+valueText;
  $("prompt-preview").hidden=false;$("prompt-preview").value=value;
  try{await navigator.clipboard.writeText(value);write("gpt-status","Запрос скопирован. Вставьте в выбранный чат и затем импортируйте JSON ответа.");}
  catch{ $("prompt-preview").focus();$("prompt-preview").select();write("gpt-status","Запрос выделен. Скопируйте его с клавиатуры.");}
}
function importGpt(){
  try{
    const fence=String.fromCharCode(96).repeat(3);
    let raw=$("gpt-json").value.trim();
    if(raw.startsWith(fence)){raw=raw.slice(3).replace(/^json\s*/i,"");if(raw.endsWith(fence))raw=raw.slice(0,-3);}
    const result=JSON.parse(raw);
    for(const key of keys)if(!Number.isInteger(result[key])||result[key]<0||result[key]>2)throw new Error("Для каждого признака нужна целая оценка от 0 до 2.");
    for(const key of keys){$(key+"-"+result[key]).checked=true;$(key+"-evidence").value=String(result.evidence?.[key]||"").slice(0,1000);}
    $("confirmed").checked=false;
    write("gpt-status","Оценки импортированы. Вычитайте их, проверьте дату и подтвердите доступность до начала работ.");
  }catch(e){write("gpt-status","Не удалось импортировать: "+e.message);}
}
function download(){
  if(!last)return;
  const p=lastInputs,cells=[["Направление",p.stream],["Режим",last.applied?"Расширенный":"Базовый"],["Часы",last.hours],["Дни",last.days],["Размер",last.size],["Базовые часы",last.base_hours],["Поправка",last.delta],["Причина",last.reason],
    ["P90 дни",last.risk.days_p90],["P90 часы",last.risk.hours_p90],["Историческая доля срока ≥90",last.risk.days_90],["Предупреждения",last.risk.flags.join(" | ")]];
  for(const key of keys)if(last.applied)cells.push([config.questions[key].title,p.scores[key]]);
  for(const key of riskKeys){const r=last.risk.priority[key];cells.push([config.risk_labels[key]+" · счёт",riskDisplay(key,r.score)],[config.risk_labels[key]+" · экспертная проверка",r.review?"Да":"Нет"]);}
  cells.push(["Поправка риска ≥90 дней применена",last.risk.guard.applied?"Да":"Нет"],["Счёт ≥90 дней до поправки",last.risk.guard.old_score],["Экспертная проверка",last.risk.expert_review?"Да":"Нет"]);
  if(last.planning_floor!==null)cells.push(["Известный минимум дней",last.minimum_days],["Плановый ориентир не меньше дней",last.planning_floor]);
  const quote=v=>'"'+(typeof v==="string"&&/^[=+\-@]/.test(v)?"'"+v:String(v??"")).replaceAll('"','""')+'"';
  const csv="\uFEFF"+cells.map(r=>r.map(quote).join(";")).join("\r\n");
  const url=URL.createObjectURL(new Blob([csv],{type:"text/csv;charset=utf-8"}));
  const a=document.createElement("a");a.href=url;a.download="Оценка инициативы.csv";a.click();URL.revokeObjectURL(url);
}
function reset(){
  $("stream").value="";$("file").value="";$("excerpt").value="";$("source-details").hidden=true;
  $("version").value="";$("assessment").value=config.today;$("context").value="new";
  $("confirmed").checked=false;$("external-wait").checked=false;$("unclear-scope").checked=false;$("minimum-days").value="";
  $("gpt-json").value="";$("gpt-status").textContent="";$("prompt-preview").hidden=true;
  documentInfo={};questions();write("file-status","DOCX, TXT или MD, до 10 МБ");
  switchMode("basic");last=null;lastInputs=null;$("download").disabled=true;
  for(const id of ["hours","days","size","base","delta","final","p90-days","p90-hours","risk90","risk180","risk80","risk320"])write(id,"—");
  write("status","Введите направление и выполните расчёт.");$("contributions").hidden=true;$("planning-floor").hidden=true;
  write("risk-flags","После расчёта покажем основания для уточнения.");
  write("risk-guard","Осторожная поправка применяется после подтверждения ранних сведений.");
  for(const key of riskKeys){write("priority-"+key,"—");write("flag-"+key,"—");$("flag-"+key).classList.remove("active");}
  write("explanation","Часы рассчитываются по взвешенной медиане. Дни — независимо с помощью Ridge по направлению.");
}
(async()=>{
  try{
    config=await request("/api/config");
    $("assessment").value=config.today;options(config.streams);questions();
    $("basic-tab").addEventListener("click",()=>switchMode("basic"));
    $("extended-tab").addEventListener("click",()=>switchMode("extended"));
    $("file").addEventListener("change",upload);
    $("calculate").addEventListener("click",calculate);
    $("copy-prompt").addEventListener("click",copyPrompt);
    $("import-gpt").addEventListener("click",importGpt);
    $("download").addEventListener("click",download);
    $("reset").addEventListener("click",reset);
    $("load-control").addEventListener("click",loadPortfolio);
    $("portfolio-filter").addEventListener("change",renderPortfolio);
    $("download-portfolio").addEventListener("click",downloadPortfolio);
  }catch(e){$("error").textContent=e.message;}
})();
function options(values){
  for(const v of values){const item=document.createElement("option");item.value=v;$("streams").append(item);}
}

async function loadPortfolio(){
  $("load-control").disabled=true;write("portfolio-error","");
  try{
    portfolio=await request("/api/control-risk");
    const stats=$("portfolio-stats");stats.replaceChildren();
    for(const [label,value] of [["Контрольных инициатив",portfolio.total],["В каждой очереди",portfolio.counts.days_90],["Экспертная проверка",portfolio.expert_review],["Изменились предупреждения",portfolio.changed_review]]){
      const box=document.createElement("div"),n=document.createElement("strong"),caption=document.createElement("span");n.textContent=value;caption.textContent=label;box.append(n,caption);stats.append(box);
    }
    $("portfolio-body").hidden=false;
    write("portfolio-guard","Осторожная поправка применена у "+portfolio.guard_applied+" из "+portfolio.total+". Нужно уточнить сведения о концепциях у "+portfolio.concept_pending+". В экспертной очереди "+portfolio.expert_review+" инициатив.");
    renderPortfolio();
    const notes=riskKeys.map(k=>{const t=portfolio.ties[k];return config.risk_labels[k]+": на границе очереди одинаковый счёт у "+t.tied+", выбрано "+t.selected_from_tie+".";});
    write("portfolio-ties","Равные оценки распределены фиксированным случайным порядком, без использования ключа как признака. "+notes.join(" "));
  }catch(e){write("portfolio-error",e.message);}finally{$("load-control").disabled=false;}
}
function renderPortfolio(){
  if(!portfolio)return;
  const filter=$("portfolio-filter").value;
  const rows=portfolio.rows.filter(r=>filter==="all"||filter==="any"&&r.flag_count>0||filter==="all_four"&&r.flag_count===4||filter==="both"&&r.review.days_90&&r.review.hours_80||riskKeys.includes(filter)&&r.review[filter]);
  rows.sort((a,b)=>b.flag_count-a.flag_count||a.key.localeCompare(b.key));
  const body=$("portfolio-rows");body.replaceChildren();
  for(const r of rows){const tr=document.createElement("tr");
    for(const value of [r.key,r.stream,fmt(r.hours),fmt(r.days),r.size]){const td=document.createElement("td");td.textContent=value;tr.append(td);}
    for(const k of riskKeys){const td=document.createElement("td");td.className="score-cell";td.classList.toggle("active",r.review[k]);td.textContent=riskDisplay(k,r.scores[k]);const flag=document.createElement("small");flag.textContent=r.review[k]?"Проверить":"—";td.append(flag);tr.append(td);}
    const expert=document.createElement("td");expert.className="expert-cell";expert.textContent=r.expert_review?"Экспертная проверка. "+r.concept_action:r.concept_action;tr.append(expert);
    body.append(tr);
  }
  write("portfolio-count","Показано "+rows.length+" из "+portfolio.total+". Одновременно крупные и длительные по очередям: "+portfolio.long_and_large+".");
}
function downloadPortfolio(){
  if(!portfolio)return;
  const header=["Key","Направление","Часы","Дни","Размер",...riskKeys.flatMap(k=>[config.risk_labels[k]+" · счёт",config.risk_labels[k]+" · проверить до",config.risk_labels[k]+" · проверить после"]),"Поправка риска применена","Экспертная проверка","Действие по концепции"];
  const rows=[header,...portfolio.rows.map(r=>[r.key,r.stream,r.hours,r.days,r.size,...riskKeys.flatMap(k=>[r.scores[k],r.previous_review[k]?"Да":"Нет",r.review[k]?"Да":"Нет"]),r.guard_applied?"Да":"Нет",r.expert_review?"Да":"Нет",r.concept_action])];
  const quote=v=>'"'+String(v??"").replaceAll('"','""')+'"';
  const url=URL.createObjectURL(new Blob(["\uFEFF"+rows.map(row=>row.map(quote).join(";")).join("\r\n")],{type:"text/csv;charset=utf-8"}));
  const a=document.createElement("a");a.href=url;a.download="47 инициатив — очереди риска.csv";a.click();URL.revokeObjectURL(url);
}

