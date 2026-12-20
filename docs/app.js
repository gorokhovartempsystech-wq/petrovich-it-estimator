(function () {
  "use strict";
  const model = typeof module !== "undefined" ? require("./model.js") : PETROVICH_MODEL;
  const features = ["integration", "dependencies", "complexity"];
  const boundaries = [16, 40, 80, 160, 320];
  const sizes = ["XS", "S", "M", "L", "XL", "Extreme L"];
  const riskNames = ["Срок ≥90 дней", "Срок ≥180 дней", "Трудозатраты ≥80 ч", "Трудозатраты ≥320 ч"];
  const round = x => Math.round(x * 100) / 100;
  const sizeOf = x => sizes[boundaries.filter(b => x >= b).length];
  function estimate(direction, scores = null, confirmed = false) {
    direction = String(direction ?? "").trim().replace(/\s+/gu, " ");
    const index = model.directions.indexOf(direction);
    const known = index >= 0;
    const baseHours = known ? model.hours[direction] ?? model.hour_median : model.hour_median;
    const rawDays = known && Object.hasOwn(model.days, direction)
      ? Math.max(0, Math.expm1(model.day_intercept + model.days[direction])) : model.day_median;
    const applied = confirmed && Array.isArray(scores) && scores.length === 3 &&
      scores.every(value => Number.isInteger(value) && value >= 0 && value <= 2);
    const contribution = applied ? scores.map((value, i) =>
      (value - model.correction.mean[i]) / model.correction.scale[i] * model.correction.coef[i]) : [];
    const logShift = applied ? Math.max(-Math.log(1.7), Math.min(Math.log(1.7),
      contribution.reduce((a, b) => a + b, model.correction.intercept))) : 0;
    const rawHours = applied ? Math.max(0, Math.expm1(Math.log1p(baseHours) + logShift)) : baseHours;
    const caseIndex = applied ? 1 + scores[0] * 9 + scores[1] * 3 + scores[2] : 0;
    const row = model.risk[known ? index : model.directions.length][caseIndex];
    const riskScores = row.slice(0, 4);
    const reviews = riskScores.map((score, i) => score >= model.risk_thresholds[i]);
    return {direction, known, applied, baseHours: round(baseHours), hours: round(rawHours),
      days: round(rawDays), size: sizeOf(rawHours), delta: round(rawHours - baseHours),
      contribution, logShift, riskScores, reviews, guardApplied: row[4],
      previousDays90: row[5] >= model.risk_thresholds[0]};
  }
  if (typeof module !== "undefined" && module.exports) { module.exports = {estimate, model}; return; }

  const byId = id => document.getElementById(id);
  const format = number => number.toLocaleString("ru-RU", {maximumFractionDigits: 2});
  const options = byId("directions");
  for (const direction of model.directions) {
    const option = document.createElement("option"); option.value = direction; options.append(option);
  }
  const questions = byId("questions");
  for (const feature of features) {
    const item = model.questions[feature];
    const label = document.createElement("label"); label.htmlFor = feature; label.textContent = item.title;
    const question = document.createElement("p"); question.className = "helper"; question.textContent = item.question;
    const select = document.createElement("select"); select.id = feature; select.required = true;
    const empty = document.createElement("option"); empty.value = ""; empty.textContent = "Выберите ответ"; select.append(empty);
    item.answers.forEach((answer, i) => {
      const option = document.createElement("option"); option.value = String(i); option.textContent = answer; select.append(option);
    });
    const selected = document.createElement("p"); selected.className = "helper selected-answer";
    select.addEventListener("change", () => { selected.textContent = select.value === "" ? "" : item.answers[Number(select.value)]; });
    questions.append(label, question, select, selected);
  }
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
    last = estimate(byId("direction").value, scores, confirmed);
    for (const name of ["hours", "days", "size"]) byId(name).textContent = typeof last[name] === "number" ? format(last[name]) : last[name];
    byId("base-hours").textContent = format(last.baseHours) + " ч";
    byId("delta").textContent = (last.delta > 0 ? "+" : "") + format(last.delta) + " ч";
    byId("log-shift").textContent = (last.logShift > 0 ? "+" : "") + last.logShift.toFixed(5);
    byId("formula").textContent = last.applied
      ? "exp(log(1 + " + format(last.baseHours) + ") + " + last.logShift.toFixed(5) + ") − 1 ≈ " + format(last.hours) + " ч"
      : "Взвешенная медиана: " + format(last.hours) + " ч";
    byId("reason").textContent = last.known
      ? (last.applied ? "Взвешенная медиана направления и поправка по подтверждённой ранней концепции." : "Взвешенная медиана общей истории и направления.")
      : "Направление отсутствует в обучении. Используются общие медианы" + (last.applied ? " и поправка по концепции." : ".");
    byId("concept-status").textContent = !extended ? "" : last.applied
      ? "Поправка применена." : "Пока используется базовая оценка. Подтвердите доступность сведений и ответьте на все три вопроса.";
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
    if (last.reviews.some(Boolean) || (last.previousDays90 && !last.reviews[0])) flags.push("Модель выделила риск для экспертной проверки.");
    if (last.applied && scores.includes(2)) flags.push("Есть высокая оценка сложности. Уточните объём с ИТ-лидом.");
    if (byId("external-wait").checked) flags.push("Есть внешние ожидания. Уточнить календарный план.");
    if (byId("unclear-scope").checked) flags.push("Объём работ пока не определён.");
    if (minDays !== null && minDays > last.days) flags.push("Подтверждённое ограничение превышает прогноз. Для плана учитывать минимум " + format(minDays) + " дней.");
    if (minDays !== null && minDays >= 90) flags.push(minDays >= 180 ? "По известному ограничению инициатива сверхдлительная." : "По известному ограничению инициатива длительная.");
    if (["L", "XL", "Extreme L"].includes(last.size)) flags.push("Прогноз относится к крупному размеру.");
    byId("risk").textContent = flags.join(" ") || "Рисковые оценки ниже порогов проверки. Для неопределённых работ сохраняется экспертная оценка.";
    last.minimumDays = minDays;
    last.planningFloor = minDays === null ? null : Math.max(last.days, minDays);
    last.flags = flags;
  }
  byId("calculate").addEventListener("click", refresh);
  byId("use-concept").addEventListener("change", () => { byId("concept").hidden = !byId("use-concept").checked; refresh(); });
  byId("clear").addEventListener("click", () => {
    byId("inputs-form").reset(); for (const name of features) byId(name).dispatchEvent(new Event("change")); byId("concept").hidden = true; refresh();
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
