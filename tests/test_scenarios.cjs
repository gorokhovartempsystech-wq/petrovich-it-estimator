const assert=require("node:assert/strict");const {estimate}=require("../docs/app.js");
const data=require("../docs/scenarios.js");
assert.equal(data.cases.length,52);assert.equal(data.cases.filter(c=>c.kind==="control").length,47);assert.equal(data.cases.filter(c=>c.kind==="history").length,5);
for(const c of data.cases){
 const plan=c.plan?Object.assign(Object.fromEntries(require("../docs/model.js").work_fields.map(k=>[k,Number(c.plan.work.includes(k))])),{work_breadth:c.plan.work.length,new_vs_existing:Number(c.plan.work.includes("work_new_capability"))-Number(c.plan.work.includes("work_extend_existing")),entity_breadth:c.plan.entity.length,actor_breadth:c.plan.actor.length,flow_breadth:c.plan.flow.length,branch_marker:Number(c.plan.branch)}):null;
 const r=estimate(c.direction,c.scores??null,Boolean(c.scores),plan,Boolean(plan));
 assert.equal(r.hours,c.prediction.hours,c.id);assert.equal(r.days,c.prediction.days,c.id);assert.equal(r.size,c.prediction.size,c.id);
 assert.equal(Boolean(c.actual),c.kind==="history");
}
assert.equal(data.studies.length,8);console.log("Все 52 сценария совпали с Python. Факты 47 контрольных заявок отсутствуют, пять исторических фактов доступны.");
