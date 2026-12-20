const assert=require("node:assert/strict");
const fs=require("node:fs");
const vm=require("node:vm");
const {estimate,countSystems}=require("./docs/app.js");
const context={window:{}};
vm.runInNewContext(fs.readFileSync("docs/model.js","utf8"),context);
const m=context.window.ESTIMATION_MODEL;
assert.equal(m.scope,"public");
assert.ok(m.groups.every(r=>r.n>=10));
assert.equal(m.groups.length,2);
assert.equal(countSystems("a, A, b, "),2);
const [a,b,c,d]=m.examples.map(e=>estimate(m,e));
assert.equal(a.hours.toFixed(2),"29.92");
assert.equal(a.days.toFixed(2),"20.31");
assert.equal(a.size,"S");assert.equal(a.n,50);
assert.equal(b.hours.toFixed(2),"71.22");
assert.equal(c.hours,52);assert.equal(c.days.toFixed(2),"20.31");assert.equal(c.size,"M");
assert.equal(d.hours,52);assert.equal(d.days,49);
assert.equal(estimate(m,{stream:m.examples[0].stream,team:"unknown",systems:"A"}).hours,52);
assert.equal(estimate(m,{stream:m.examples[0].stream,team:m.examples[0].team,systems:"A, a"}).hours.toFixed(2),"29.92");
for(const example of m.examples){
    const count=countSystems(example.systems);
    const selection=count>=4?"4+":count?String(count):"";
    const numeric=estimate(m,{stream:example.stream,team:example.team,systemCount:selection});
    assert.deepEqual(numeric,estimate(m,example));
}
assert.deepEqual(estimate(m,{stream:m.examples[0].stream,team:m.examples[0].team,systemCount:""}),estimate(m,{stream:m.examples[0].stream,team:m.examples[0].team,systems:""}));
console.log("Calculator tests passed")
