(function () {
  "use strict";
  const model = typeof module !== "undefined" ? require("./model.js") : PETROVICH_MODEL;
  const features = ["integration", "dependencies", "complexity"];
  const boundaries = [16, 40, 80, 160, 320];
  const sizes = ["XS", "S", "M", "L", "XL", "Extreme L"];
  const riskNames = ["Срок ≥90 дней", "Срок ≥180 дней", "Трудозатраты ≥80 ч", "Трудозатраты ≥320 ч"];
  const round = x => Math.round(x * 100) / 100;
  const sizeOf = x => sizes[boundaries.filter(b => x >= b).length];
  const clip = (x,lo,hi) => Math.min(hi,Math.max(lo,x));
  const linear = (fit, values) => fit.intercept + fit.columns.reduce((sum,k,i) =>
    sum + (values[k]-fit.mean[i])/fit.scale[i]*fit.coef[i], 0);
  const logistic = (fit,direction,values) => fit.intercept +
    (Object.hasOwn(fit.stream,direction) ? fit.stream[direction] : 0) +
    (fit.numeric ? linear(fit.numeric,values) : 0);
  function estimate(direction, scores = null, confirmed = false, plan = null, planConfirmed = false) {
    direction=String(direction ?? "").trim().replace(/\s+/gu," ");
    const index=model.directions.indexOf(direction), known=index>=0, group=known?index:model.directions.length;
    const baseHours=model.hours[group],baseDays=model.days[group];
    const sem=confirmed && Array.isArray(scores) && scores.length===3 && scores.every(v=>Number.isInteger(v)&&v>=0&&v<=2);
    const bounds={entity_breadth:[0,8],work_breadth:[0,11],new_vs_existing:[-1,1],actor_breadth:[0,5],flow_breadth:[0,5]};
    const planned=planConfirmed && plan && model.new_fields.every(k=>{
      const v=plan[k], [lo,hi]=bounds[k]||[0,1];return Number.isInteger(v)&&v>=lo&&v<=hi;
    });
    const values={...plan,...Object.fromEntries(features.map((k,i)=>[k,sem?scores[i]:null]))};
    function forecast(target,base) {
      const fits=model.corrections[target];
      const fit=sem&&planned&&fits.joint?fits.joint:!sem&&planned?fits.plan_only:sem?fits.semantics:null;
      const shift=fit?clip(linear(fit,values),-Math.log(1.7),Math.log(1.7)):0;
      return [fit?Math.max(0,Math.expm1(Math.log1p(base)+shift)):base,shift,Boolean(fit)];
    }
    const [rawHours,logShift,hApplied]=forecast("hours",baseHours);
    const [rawDays,dayShift,dApplied]=forecast("days",baseDays);
    const caseIndex=sem?1+scores[0]*9+scores[1]*3+scores[2]:0;
    const previous=model.risk[group][caseIndex];
    const riskScores=previous.map((prior,i)=>{
      if(!planned)return prior;
      const [target,boundText]=model.risk_keys[i].split("_");
      const pairs=model.pairs[target+"_"+(sem?"joint_type":"plan_only")];
      const changes=Object.entries(pairs).filter(([b])=>Number(b)<=Number(boundText))
        .map(([,pair])=>clip(logistic(pair.extended,direction,values)-logistic(pair.base,direction,values),-2,2));
      if(!changes.length)return prior;
      const delta=changes.reduce((a,b)=>a+b,0)/changes.length,p=clip(prior,.0001,.9999);
      const adjusted=1/(1+Math.exp(-(Math.log(p/(1-p))+delta))),weight=sem?.5:.25;
      return prior*(1-weight)+adjusted*weight;
    });
    const reviews=riskScores.map((score,i)=>score>=model.risk_thresholds[i]);
    return {direction,known,applied:hApplied||dApplied,sem,planned,baseHours:round(baseHours),baseDays:round(baseDays),
      hours:round(rawHours),days:round(rawDays),rawHours,rawDays,size:sizeOf(rawHours),delta:round(rawHours-baseHours),
      logShift,dayShift,riskScores,reviews,previousDays90:previous[0]>=model.risk_thresholds[0]};
  }
  if (typeof module !== "undefined" && module.exports) { module.exports = {estimate, model}; return; }

  const byId = id => document.getElementById(id);
  const format = number => number.toLocaleString("ru-RU", {maximumFractionDigits: 2});
  const options = byId("directions");
  for (const direction of model.directions) {
    const option = document.createElement("option"); option.value = direction; options.append(option);
  }
  const questions = byId("questions");
  const rubrics = {
    integration: {
      question: "1. Нужно ли менять обмен данными между системами?",
      answers: ["0 — Нет межсистемного обмена", "1 — Используем существующий обмен", "2 — Создаём или меняем обмен"],
      guidance: ["0 — локальная правка без обмена.", "1 — существующая выгрузка или связь.", "2 — новый API, синхронизация, миграция или изменение формата обмена."]
    },
    dependencies: {
      question: "2. От кого или чего зависит выполнение работ?",
      answers: ["0 — Нет явных зависимостей", "1 — Одно условие или согласование", "2 — Несколько или внешние зависимости"],
      guidance: ["0 — команда может выполнить работу самостоятельно.", "1 — нужно одно согласование, условие или взаимодействие.", "2 — несколько условий, внешняя команда, подрядчик или другой проект."]
    },
    complexity: {
      question: "3. Насколько изменится бизнес-процесс?",
      answers: ["0 — Одно поле, настройка или правило", "1 — Несколько шагов или правил", "2 — Сложный многоэтапный процесс"],
      guidance: ["0 — добавить поле или изменить настройку.", "1 — изменить несколько шагов, правил или ветвей.", "2 — изменить роли, состояния, исключения или согласованность данных."]
    }
  };
  for (const feature of features) {
    const item = model.questions[feature], rubric = rubrics[feature];
    const label = document.createElement("label");
    label.htmlFor = feature;
    label.textContent = rubric.question;
    const select = document.createElement("select");
    select.id = feature;
    select.setAttribute("aria-describedby", feature + "-guide");
    const empty = document.createElement("option");
    empty.value = ""; empty.textContent = "Выберите уровень"; select.append(empty);
    item.answers.forEach((answer, i) => {
      const option = document.createElement("option");
      option.value = String(i);
      option.textContent = rubric.answers[i];
      option.title = answer;
      select.append(option);
    });
    const guide = document.createElement("p");
    guide.className = "helper criterion-guide";
    guide.id = feature + "-guide";
    for (const explanation of rubric.guidance) {
      const line = document.createElement("span");
      line.textContent = explanation;
      guide.append(line);
    }
    questions.append(label, select, guide);
  }
  const labels=["Новая функция","Доработка существующего","Исправление ошибки","Автоматизация","Интеграция","Перенос данных","Интерфейс","Отчётность","Правила","Уведомления","Права доступа"];
  const planItems=byId("plan-items");
  model.work_fields.forEach((key,i)=>{
    const label=document.createElement("label");label.className="check";
    const field=document.createElement("input");field.type="checkbox";field.id=key;
    label.append(field,labels[i]);planItems.append(label);
  });
  const planFamilies={entity:["Заказы","Товары","Запасы","Доставка","Клиенты","Финансы","Документы","Сотрудники"],
    actor:["Клиенты","Сотрудники","Поставщики","Логистика","Системы"],
    flow:["Чтение/поиск","Создание/изменение","Проверка/согласование","Обмен","Маршрутизация/ветвление"]};
  for(const [kind,families] of Object.entries(planFamilies)){
    const fieldset=byId(kind+"-families");
    families.forEach((name,i)=>{const label=document.createElement("label");label.className="check";
      const field=document.createElement("input");field.type="checkbox";field.id=kind+"-"+i;label.append(field,name);fieldset.append(label);});
  }
  function getPlan(){
    const plan=Object.fromEntries(model.work_fields.map(k=>[k,Number(byId(k).checked)]));
    plan.work_breadth=Object.values(plan).reduce((a,b)=>a+b,0);
    plan.new_vs_existing=plan.work_new_capability-plan.work_extend_existing;
    for(const [kind,families] of Object.entries(planFamilies))plan[kind+"_breadth"]=families.filter((_,i)=>byId(kind+"-"+i).checked).length;
    plan.branch_marker=Number(byId("branch").checked);
    return plan;
  }
  const scenarioData = PETROVICH_SCENARIOS;
  const picker = byId("case-picker");
  const scenarioMap = new Map(scenarioData.cases.map(item => [item.id, item]));
  for (const [kind, title] of [["control", "47 контрольных инициатив"], ["history", "5 исторических примеров с фактом"]]) {
    const group = document.createElement("optgroup");
    group.label = title;
    for (const item of scenarioData.cases.filter(caseItem => caseItem.kind === kind)) {
      const option = document.createElement("option");
      option.value = item.id;
      option.textContent = item.label + " · " + item.direction;
      group.append(option);
    }
    picker.append(group);
  }

  function tableRow(values) {
    const row = document.createElement("tr");
    values.forEach((value,i) => {
      const cell = document.createElement(i === 0 ? "th" : "td");
      if (i === 0) cell.scope = "row";
      cell.textContent = typeof value === "number" ? format(value) : value;
      row.append(cell);
    });
    return row;
  }

  function showComparison() {
    const selected = scenarioMap.get(picker.value);
    const section = byId("case-comparison");
    section.hidden = !selected;
    byId("case-note").textContent = selected ? (selected.actual
      ? "Из исторической проверки после 16.03.2026. Ранние оценки и план заполнены автоматически."
      : "Из закрытой контрольной выборки. Фактические ответы пока неизвестны.") : "";
    if (!selected) return;

    const actual = selected.actual;
    byId("comparison-title").textContent = actual ? "Прогноз и фактический результат" : "Прогноз контрольной заявки";
    byId("comparison-note").textContent = actual
      ? "Историческая инициатива не участвовала в обучении финальной модели."
      : "Сверка с контрольной выгрузкой. Риски в общей выгрузке отбирались по очереди из 47 заявок.";
    byId("comparison-column").textContent = actual ? "Факт" : "Выгрузка";
    byId("error-column").textContent = actual ? "Ошибка" : "Сверка";
    const reference = actual || selected.prediction;
    const comparison = byId("comparison-body");
    comparison.replaceChildren(...[
      ["Часы", last.hours, reference.hours, actual ? round(Math.abs(last.hours-reference.hours)) : last.hours===reference.hours ? "Совпало" : "Отличается"],
      ["Дни", last.days, reference.days, actual ? round(Math.abs(last.days-reference.days)) : last.days===reference.days ? "Совпало" : "Отличается"],
      ["Размер", last.size, reference.size, last.size===reference.size ? "Совпало" : "Отличается"]
    ].map(tableRow));
  }

  picker.addEventListener("change", () => {
    const selected = scenarioMap.get(picker.value);
    byId("inputs-form").reset();
    if (selected) {
      picker.value = selected.id;
      byId("direction").value = selected.direction;
      if (selected.scores) {
        byId("use-concept").checked = true;
        byId("confirmed").checked = true;
        features.forEach((name, i) => { byId(name).value = String(selected.scores[i]); });
      }
      if (selected.plan) {
        byId("use-concept").checked = true;
        byId("plan-use").checked = true;
        byId("plan-confirmed").checked = true;
        byId("branch").checked = selected.plan.branch;
        for (const key of selected.plan.work) byId(key).checked = true;
        for (const kind of Object.keys(planFamilies)) {
          for (const index of selected.plan[kind]) byId(kind + "-" + index).checked = true;
        }
      }
    }
    refresh();
  });
  byId("inputs-form").addEventListener("input", event => {
    if (event.target !== picker && picker.value) {
      picker.value = "";
      byId("case-comparison").hidden = true;
      byId("case-note").textContent = "";
    }
  });

  const studyPicker = byId("study-picker");
  for (const study of scenarioData.studies) {
    const option = document.createElement("option");
    option.value = study.id;
    option.textContent = study.label;
    studyPicker.append(option);
  }
  function showStudy() {
    const study = scenarioData.studies.find(item => item.id === studyPicker.value);
    const early = study.periods.early, main = study.periods.main;
    byId("study-description").textContent = study.description;
    const rows = [
      ["MAE часов", early.hours, main.hours],
      ["MAE дней", early.days, main.days],
      ["Верный размер", early.hits + "/" + early.n, main.hits + "/" + main.n]
    ];
    byId("study-metrics").replaceChildren(...rows.map(tableRow));
  }
  studyPicker.value = "clean_routed";
  studyPicker.addEventListener("change", showStudy);
  showStudy();

  let last = null;
  function refresh() {
    const extended = byId("use-concept").checked;
    byId("concept").hidden = !extended;
    const values = features.map(name => byId(name).value);
    const scores = values.every(value => value !== "") ? values.map(Number) : null;
    const confirmed = extended && byId("confirmed").checked;
    const number = byId("minimum-days");
    if (number.value !== "" && (!number.validity.valid || Number(number.value) < 0 || Number(number.value) > 3650)) {
      number.reportValidity(); return;
    }
    const minDays = number.value === "" ? null : Number(number.value);
    const planConfirmed=extended&&byId("plan-confirmed").checked&&byId("plan-use").checked;
    last = estimate(byId("direction").value, scores, confirmed,getPlan(),planConfirmed);
    for (const name of ["hours", "days", "size"]) byId(name).textContent = typeof last[name] === "number" ? format(last[name]) : last[name];
    byId("base-hours").textContent = format(last.baseHours) + " ч";
    byId("base-days").textContent = format(last.baseDays)+" дн.";
    byId("day-shift").textContent=last.dayShift.toFixed(5);
    byId("delta").textContent = (last.delta > 0 ? "+" : "") + format(last.delta) + " ч";
    byId("log-shift").textContent = (last.logShift > 0 ? "+" : "") + last.logShift.toFixed(5);
    byId("formula").textContent = last.logShift !== 0
      ? "exp(log(1 + " + format(last.baseHours) + ") + " + last.logShift.toFixed(5) + ") − 1 ≈ " + format(last.hours) + " ч"
      : "Взвешенная медиана: " + format(last.hours) + " ч";
    byId("reason").textContent = [last.known ? "" : "Новое направление · общая медиана", last.planned ? "Учтён план изменений" : last.sem ? "Учтены три оценки" : ""].filter(Boolean).join(" · ");
    byId("concept-status").textContent = !extended || last.applied ? "" :
      scores && !confirmed ? "Подтвердите доступность сведений на дату оценки." :
      "Чтобы применить три оценки, выберите все ответы. Пока используется прогноз по доступным данным.";
    const rows = byId("risk-rows"); rows.replaceChildren();
    last.riskScores.forEach((score, i) => {
      const row = document.createElement("div"); row.className = "risk-row";
      const label = document.createElement("span"); label.textContent = riskNames[i];
      const value = document.createElement("strong"); value.textContent = format(score * 100) + (i === 1 ? "/100" : "%");
      const badge = document.createElement("span"); badge.className = "badge" + (last.reviews[i] ? " warning" : "");
      badge.textContent = last.reviews[i] ? "Проверить" : "Ниже порога";
      row.append(label, value, badge); rows.append(row);
    });
    const flags = [];
    if (last.previousDays90 && !last.reviews[0]) flags.push("Дополнительно проверить срок ≥90 дней.");
    if (last.sem && scores.includes(2)) flags.push("Уточнить сложность с ИТ-лидом.");
    if (byId("external-wait").checked) flags.push("Уточнить календарный план.");
    if (byId("unclear-scope").checked) flags.push("Уточнить объём работ.");
    if (minDays !== null && minDays > last.days) flags.push("Минимум для плана — " + format(minDays) + " дней.");
    if (minDays !== null && minDays >= 90) flags.push(minDays >= 180 ? "Сверхдлительная инициатива." : "Длительная инициатива.");
    if (["L", "XL", "Extreme L"].includes(last.size)) flags.push("Крупная инициатива.");
    byId("risk").textContent = flags.join(" ");
    byId("risk").hidden = !flags.length;
    last.minimumDays = minDays;
    last.planningFloor = minDays === null ? null : Math.max(last.days, minDays);
    last.flags = flags;
    showComparison();
  }
  byId("calculate").addEventListener("click", refresh);
  byId("use-concept").addEventListener("change", () => { byId("concept").hidden = !byId("use-concept").checked; refresh(); });
  byId("clear").addEventListener("click", () => {
    byId("inputs-form").reset(); byId("concept").hidden = true; refresh();
  });
  byId("download").addEventListener("click", () => {
    if (!last) return;
    const csvCell = value => '"' + String(value ?? "").replaceAll('"', '""') + '"';
    const direction = /^[=+\-@\t\r]/.test(last.direction) ? "'" + last.direction : last.direction;
    const headers = ["Направление", "Часы", "Дни", "Размер", "Поправка применена", "Минимум для плана", ...riskNames];
    const values = [direction, last.hours, last.days, last.size, last.applied ? "Да" : "Нет", last.planningFloor,
      ...last.reviews.map(flag => flag ? "Проверить" : "Ниже порога")];
    const csv = "\ufeff" + headers.map(csvCell).join(";") + "\r\n" + values.map(csvCell).join(";");
    const url = URL.createObjectURL(new Blob([csv], {type: "text/csv;charset=utf-8"}));
    const a = document.createElement("a"); a.href = url; a.download = "оценка_инициативы.csv"; a.click(); URL.revokeObjectURL(url);
  });
  refresh();
})();
