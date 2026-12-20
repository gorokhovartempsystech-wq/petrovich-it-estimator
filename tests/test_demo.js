const assert = require("node:assert/strict");
const fs = require("node:fs");
const {estimate, model} = require("../docs/app.js");
assert.equal(model.directions.length, 16);
assert.deepEqual([estimate("WMS").hours, estimate("WMS").days, estimate("WMS").size], [33, 20.31, "S"]);
assert.equal(estimate("WMS", [2,1,2], true).hours, 36.36);
assert.deepEqual(estimate("WMS", [2,1,2], false), estimate("WMS"));
assert.equal(estimate("__proto__").known, false);
assert.equal(estimate("WMS", [2,null,2], true).applied, false);
for (const group of model.risk) assert.equal(group.length, 28);
if (process.argv[2]) {
  const cases = JSON.parse(fs.readFileSync(process.argv[2], "utf8"));
  for (const reference of cases) {
    const actual = estimate(reference.direction, reference.scores, reference.scores !== null);
    for (const [actualKey, expectedKey] of [["hours","hours"],["days","days"],["size","size"],["baseHours","base_hours"],["delta","delta"],["reviews","review"],["riskScores","risk_scores"]]) {
      assert.deepEqual(actual[actualKey], reference[expectedKey], reference.direction + " "+ reference.scores + " "+ actualKey);
    }
  }
  console.log("Совпадение с Python: " + cases.length + " состояний входа.");
}
console.log("Проверка итоговой браузерной модели пройдена.");
