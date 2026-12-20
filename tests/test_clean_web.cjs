const fs=require('fs');const path=require('path');const {estimate,model}=require('../docs/app.js');
const rows=JSON.parse(fs.readFileSync(process.argv[2],'utf8'));let max=0;
for(const row of rows){
 const plan=Object.fromEntries(model.new_fields.map(k=>[k,row[k]]));
 const got=estimate(row['Stream инициатор'],['integration','dependencies','complexity'].map(k=>row[k]),row.verified_early_concept,plan,row.plan_eligible);
 const diffs=[Math.abs(got.rawHours-row.hours),Math.abs(got.rawDays-row.days),...got.riskScores.map((v,i)=>Math.abs(v-row.risk[i]))];
 max=Math.max(max,...diffs);
 if(diffs.some(d=>d>1e-8))throw Error(JSON.stringify({row,got,diffs}));
}
console.log(rows.length+' состояний совпали с Python, максимальное отклонение '+max);
