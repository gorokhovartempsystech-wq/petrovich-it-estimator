const assert=require('node:assert/strict');
const {estimate,weightedMedian}=require('./docs/app.js');
assert.equal(weightedMedian([[10,1],[20,3],[30,1]]),20);
assert.equal(estimate('a').n,8);assert.equal(estimate('b').n,8);
assert.ok(estimate('a').hours<estimate('b').hours);
assert.equal(estimate('unknown').n,0);assert.equal(estimate('unknown').hours,52);assert.equal(estimate('unknown').days,45);
assert.deepEqual(estimate('__proto__'),estimate('unknown'));
assert.equal(estimate('a').days,24);assert.equal(estimate('b').days,66);
console.log('Public synthetic calculator tests passed');
