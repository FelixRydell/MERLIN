/* Pure geometry helpers shared by the board and the action controls. */
(function(root) {
 'use strict';
 const letters='ABCDEFGHJKLMNPQRSTUVWXYZ';
 const bands=[
  {name:'YELLOW',low:19,high:24,colors:['#ffe69b','#ffca28'],ink:['#edae00','#fff2c9']},
  {name:'BLUE',low:14,high:19,colors:['#7ec2e5','#b4dcef'],ink:['#e1f3ff','#5aaad3']},
  {name:'RED',low:9,high:14,colors:['#f3ada7','#ed696c'],ink:['#da5358','#ffcdc5']},
  {name:'BROWN',low:4,high:9,colors:['#b69b63','#d9c9a5'],ink:['#fff1d1','#a27e38'],reverse:true},
  {name:'GREY',low:0,high:4,colors:['#c9cdd0','#a7afb3'],ink:['#8b959b','#e2e5e7']}
 ];
 function square(p) {return p&&p[0]>=0&&p[0]<24&&p[1]>=0&&p[1]<24?letters[p[0]]+(p[1]+1):'unused';}
 function moveChoice(from,to) {
  const dx=to[0]-from[0],dy=to[1]-from[1];
  return Math.abs(dx)<=7&&Math.abs(dy)<=7?(dx+7)*15+dy+7:null;
 }
 function offsets(radius) {
  const result=[];let choice=0;
  for(let dx=radius;dx>=-radius;dx--)for(let dy=radius;dy>=-radius;dy--)result.push({choice:choice++,dx,dy});
  return result;
 }
 function placementAllowed(group,position,rows) {
  return Number.isInteger(position[0])&&Number.isInteger(position[1])
   &&position.every(v=>v>=0&&v<24)
   &&(!rows[group]||rows[group].includes(position[1]+1));
 }
 function validateWSM(draft,nSubs) {
  const validBoundary=values=>Array.isArray(values)&&values.every((v,i)=>Number.isInteger(v)&&v>0&&v<24&&(i===0||values[i-1]<v));
  if(!validBoundary(draft.vert_div)||!validBoundary(draft.hori_div))return 'Boundaries must be increasing integers between 1 and 23.';
  const nRegions=(draft.vert_div.length+1)*(draft.hori_div.length+1);
  if(!Array.isArray(draft.shde_div)||draft.shde_div.length!==nRegions)return `Provide ${nRegions} region allocations.`;
  if(!draft.shde_div.every(row=>Array.isArray(row)&&row.length===2&&row.every(v=>Number.isInteger(v)&&v>=0&&v<=nSubs)))return 'Each allocation must have [shallow, deep] submarine IDs.';
  for(const [id,p]of [...draft.ki,...draft.ak].entries()){
   const x=draft.vert_div.filter(v=>p[0]>=v).length,y=draft.hori_div.filter(v=>p[1]>=v).length;
   if(draft.shde_div[y*(draft.vert_div.length+1)+x].filter(v=>v===id).length!==1)return `Submarine ${id} must have exactly one depth allocation in its starting region.`;
  }
  return '';
 }
 const api={letters,bands,square,moveChoice,offsets,placementAllowed,validateWSM};
 if(typeof module!=='undefined'&&module.exports)module.exports=api;
 root.MerlinBoard=api;
})(typeof window==='undefined'?globalThis:window);