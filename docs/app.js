(function(root){
  "use strict";
  // Artificial examples, independent of the customer historical data.
  const globalHours=[18,28,40,52,64,80,105,125];
  const examples={a:{hours:[16,22,32,38,43,48,35,28],days:24},b:{hours:[54,65,75,92,111,125,62,70],days:66}};
  function weightedMedian(entries){
    const sorted=entries.slice().sort((a,b)=>a[0]-b[0]);
    const half=sorted.reduce((sum,e)=>sum+e[1],0)/2;let total=0;
    for(const [v,w] of sorted){total+=w;if(total>=half)return v;}
  }
  function estimate(direction){
    const group=Object.prototype.hasOwnProperty.call(examples,direction)?examples[direction]:null;
    const records=globalHours.map(h=>[h,40/globalHours.length]);
    if(group)records.push(...group.hours.map(h=>[h,1]));
    const hours=weightedMedian(records),days=group?group.days:45;
    const size=['XS','S','M','L','XL','Extreme L'][[16,40,80,160,320].filter(x=>hours>=x).length];
    return {hours,days,size,n:group?group.hours.length:0,known:!!group};
  }
  if(typeof module!=="undefined"&&module.exports){module.exports={estimate,weightedMedian};return;}
  const byId=id=>document.getElementById(id);let last;
  function refresh(){
    const direction=byId('direction').value;last={direction,...estimate(direction)};
    for(const k of ['hours','days','size'])byId(k).textContent=last[k];
    byId('similar').textContent=last.n;
    byId('reason').textContent=last.known?'Взвешенная медиана общей истории и вымышленных аналогов.':'Общая взвешенная медиана искусственной истории.';
    byId('formula').textContent='Отсортированные часы → половина накопленного веса → '+last.hours+' ч.';
  }
  byId('calculate').addEventListener('click',refresh);
  byId('direction').addEventListener('change',refresh);
  byId('clear').addEventListener('click',()=>{byId('direction').value='unknown';refresh();});
  for(const button of document.querySelectorAll('[data-direction]'))button.addEventListener('click',()=>{byId('direction').value=button.dataset.direction;refresh();});
  byId('download').addEventListener('click',()=>{
    const names={a:'Направление A',b:'Направление B',unknown:'Новое направление'};
    const csv='\ufeffТип;Направление;Трудозатраты, ч;Дни;Размер\r\nИскусственный пример;'+names[last.direction]+';'+last.hours+';'+last.days+';'+last.size;
    const url=URL.createObjectURL(new Blob([csv],{type:'text/csv;charset=utf-8'}));const a=document.createElement('a');a.href=url;a.download='демонстрационный_расчёт.csv';a.click();URL.revokeObjectURL(url);
  });
  refresh();
})(typeof window!=="undefined"?window:globalThis);
