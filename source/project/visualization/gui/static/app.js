'use strict';
const $=id=>document.getElementById(id),B=window.MerlinBoard;
let socket,state=null,selected=null,draft=null,busy=false,retry=null,stopped=false,revision=0;
let actionCode=0,moveDraft={},turnKey='',session=null,draftTeam=null,choiceContext=null;
let selectedContact=null,activeSearch=null,lastSearchId=null,lastView=null,reportTurnKey='';
try{session=localStorage.getItem('merlinDebugToken');}catch{}
const names={fr:'Frigate',wa:'Wave Class',mv:'Merchant',me:'Merlin',wi:'Wildcat',ki:'Kilo',ak:'Akula',no:'NonSub'};
const sides={fr:'BLUE',wa:'BLUE',mv:'BLUE',me:'BLUE',wi:'BLUE',ki:'RED',ak:'RED',no:'RED'};
const courses=[['↑ N',0,1],['↗ NE',1,1],['→ E',1,0],['↘ SE',1,-1],['↓ S',0,-1],['↙ SW',-1,-1],['← W',-1,0],['↖ NW',-1,1]];
function message(text,error=false){$('messageText').textContent=text;$('message').hidden=!text;$('message').classList.toggle('error',error);}
function send(command){
 if(socket?.readyState!==WebSocket.OPEN){message('Not connected to the Python server.',true);return;}
 if(busy){message('Waiting for the previous action.');return;}
 busy=true;setButtons();socket.send(JSON.stringify({...command,revision}));
}
function connect(){
 clearTimeout(retry);$('connection').textContent='Connecting…';
 const url=new URL('/ws',window.MERLIN_SERVER||location.origin);url.protocol=url.protocol==='https:'?'wss:':'ws:';
 socket=new WebSocket(url);
 socket.onopen=()=>{socket.send(JSON.stringify(session?{type:'resume',token:session}:{type:'create'}));};
 socket.onmessage=event=>{
  const data=JSON.parse(event.data);busy=false;
  if(data.type==='session'){session=data.token;try{localStorage.setItem('merlinDebugToken',session);}catch{}$('connection').textContent='Connected';}
  else if(data.type==='session_expired'){session=null;try{localStorage.removeItem('merlinDebugToken');}catch{}socket.close();message(data.message);}
  else if(data.type==='state'){
   state=data.state;revision=state.revision;
   if(state.phase!=='deployment'){draft=null;draftTeam=null;}
   if(state.phase==='deployment'&&(!draft||draftTeam!==state.deployment_team||data.reset_deployment)){
    draft=structuredClone(state.deployment);draftTeam=state.deployment_team;$('seed').value=state.seed;
    $('wsmConfirmed').checked=false;selected=null;syncDraft();
   }
   const key=state.round+':'+state.turn;
   if(key!==turnKey){moveDraft={};turnKey=key;}
   render();
  }else if(data.type==='deployment_template'){
   draft=structuredClone(data.deployment);state={...state,phase:'deployment',deployment:draft};$('wsmConfirmed').checked=false;syncDraft();render();message('Choose deployment positions and RED WSM, then press Deploy.');
  }else if(data.type==='error'){message(data.message,true);$('message').scrollIntoView?.({behavior:'smooth',block:'nearest'});}
  else if(data.type==='replay'){
   const blob=new Blob([JSON.stringify(data.replay,null,2)],{type:'application/json'});
   const a=document.createElement('a');a.href=URL.createObjectURL(blob);a.download='merlin-replay-seed-'+data.replay.seed+'.json';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1000);
   message('Replay exported. It includes both teams’ deployment and actions.');
  }
  setButtons();
 };
 socket.onclose=e=>{
  busy=false;setButtons();$('connection').textContent='Disconnected';
  if(e.code===1008){stopped=true;return;}
  if(!stopped)retry=setTimeout(connect,1500);
 };
 socket.onerror=()=>message('Could not connect. Check the server terminal and MERLIN_SERVER.',true);
}
function setButtons(){
 const offline=socket?.readyState!==WebSocket.OPEN;
 for(const id of ['execute','finish','broadcast','deploy','import','new','perspective'])$(id).disabled=busy||offline;
 const status=availability();
 $('execute').disabled=busy||offline||!canAct()||(!$('rawMode').checked&&(!status?.enabled||!!$('choice').selectedOptions[0]?.disabled));
 $('deploy').disabled=busy||offline||!draft||(deploymentTeam()==='RED'&&!$('wsmConfirmed').checked)||!!deploymentError();
 $('undo').disabled=busy||offline||!state||!state.can_undo;
 $('export').disabled=busy||offline||!state||state.phase==='deployment';
}
function deploymentPieces(){
 const result=[];
 if(!draft)return result;
 for(const group of (deploymentTeam()==='BLUE'?['fr','wa','mv']:['ki','ak','no']))for(const [unit,position] of draft[group].entries())result.push({key:group+':'+unit,group,unit,side:sides[group],position,label:names[group]+' '+(unit+1),active:true});
 return result;
}
function chosen(){return (state?.phase==='deployment'?deploymentPieces():state?.units||[]).find(u=>u.key===selected);}
function canAct(){return state&&state.phase==='play'&&!state.done&&(state.view==='ALL'||state.view===state.turn);}
function option(select,label,value){const o=new Option(label,String(value));select.add(o);return o;}
function deploymentTeam(){return state?.deployment_team||'BLUE';}
function deploymentKeys(){return deploymentTeam()==='BLUE'?['fr','wa','mv','host_me','host_wi']:['ki','ak','no','vert_div','hori_div','shde_div'];}
function syncDraft(){if(draft)$('deploymentJson').value=JSON.stringify(Object.fromEntries(deploymentKeys().map(key=>[key,draft[key]])),null,2);}
function deploymentError(){
 if(!draft||!state)return 'No deployment loaded.';
 for(const group of (deploymentTeam()==='BLUE'?['fr','wa','mv']:['ki','ak','no'])){
  if(!Array.isArray(draft[group]))return 'Missing '+group+' positions.';
  if(!draft[group].every(p=>Array.isArray(p)&&p.length===2&&B.placementAllowed(group,p,state.deployment_rows||{})))return names[group]+' must start in the permitted rows.';
 }
 return deploymentTeam()==='BLUE'?'':B.validateWSM(draft,state.submarine_labels?.length||0);
}
function availability(){return state?.availability?.[selected]?.[String(actionCode)];}
function renderDeploymentWSM(){
 if(!draft)return;
 if(deploymentTeam()==='BLUE'){$('deploymentRowsHelp').textContent='Place BLUE ships in rows '+(state.deployment_rows?.fr||[]).join(', ')+', then confirm BLUE deployment.';$('deploymentWsmError').textContent=deploymentError();return;}
 $('deploymentRowsHelp').textContent='BLUE rows: '+(state.deployment_rows?.fr||[]).join(', ')+'. RED submarine rows: '+(state.deployment_rows?.ki||[]).join(', ')+'. NonSubs may be placed anywhere.';
 const boundaries=$('deploymentBoundaries');boundaries.replaceChildren();
 for(const [key,label]of [['vert_div','Vertical boundary'],['hori_div','Horizontal boundary']])draft[key].forEach((value,index)=>{
  const l=document.createElement('label');l.textContent=label+' '+(index+1);
  const input=document.createElement('input');input.type='number';input.min='1';input.max='23';input.value=value;
  input.onchange=()=>{draft[key][index]=Number(input.value);$('wsmConfirmed').checked=false;syncDraft();renderDeploymentWSM();renderBoard();setButtons();};boundaries.append(l,input);
 });
 const table=$('deploymentAllocations').querySelector('tbody');table.replaceChildren();
 draft.shde_div.forEach((allocation,index)=>{
  const x=index%(draft.vert_div.length+1),y=Math.floor(index/(draft.vert_div.length+1));
  const left=x===0?0:draft.vert_div[x-1],right=x===draft.vert_div.length?23:draft.vert_div[x]-1;
  const bottom=y===0?0:draft.hori_div[y-1],top=y===draft.hori_div.length?23:draft.hori_div[y]-1;
  const tr=document.createElement('tr'),label=document.createElement('td');label.textContent=`${index+1}: ${B.square([left,bottom])}–${B.square([right,top])}`;tr.append(label);
  allocation.forEach((id,depth)=>{const td=document.createElement('td'),select=document.createElement('select');
   state.submarine_labels.forEach((name,i)=>option(select,name,i));option(select,'Unallocated',state.submarine_labels.length);select.value=String(id);select.setAttribute('aria-label',`Region ${index+1} ${depth===0?'shallow':'deep'}`);
   select.onchange=()=>{draft.shde_div[index][depth]=Number(select.value);$('wsmConfirmed').checked=false;syncDraft();$('deploymentWsmError').textContent=deploymentError();setButtons();};td.append(select);tr.append(td);
  });table.append(tr);
 });
 $('deploymentWsmError').textContent=deploymentError();
}
function renderHosts(){
 const el=$('hosts');el.replaceChildren();if(!draft||!state)return;
 for(const [field,label] of [['host_me','Merlin'],['host_wi','Wildcat']])draft[field].forEach((host,i)=>{
  const l=document.createElement('label');l.textContent=label+' '+(i+1)+' host';const select=document.createElement('select');
  for(const h of state.hosts)if(field==='host_me'||h.group==='fr')option(select,h.label,h.id);
  select.value=String(host);select.onchange=()=>{draft[field][i]=Number(select.value);syncDraft();};el.append(l,select);
 });
}
function render(){
 if(!state)return;
 const deployment=state.phase==='deployment';
 $('deploymentPanel').hidden=!deployment;$('finishPanel').hidden=!canAct();$('broadcastPanel').hidden=!canAct()||state.turn!=='RED';
 $('phaseStatus').textContent=deployment?deploymentTeam()+' DEPLOYMENT':state.done?'GAME OVER':`ROUND ${state.round} · ${state.turn} · ${state.time} min`;
 $('viewLabel').textContent=deployment?deploymentTeam()+' deployment':state.view==='ALL'?'Omniscient view':state.view+' perspective';
 $('teamBadge').textContent=deployment?deploymentTeam():state.turn;
 $('hosts').hidden=deploymentTeam()!=='BLUE';$('redDeploymentWSM').hidden=deploymentTeam()!=='RED';
 $('seed').disabled=deployment&&deploymentTeam()==='RED';
 $('deploymentHeading').textContent=deploymentTeam()+' deployment';
 $('deploymentHint').textContent=deploymentTeam()==='BLUE'?'Place BLUE ships and assign helicopter hosts. Confirm to lock BLUE and continue to RED.':'BLUE deployment is locked. Place RED units, choose WSM, and confirm to start play.';
 $('deploy').textContent=deploymentTeam()==='BLUE'?'Confirm BLUE and continue to RED':'Confirm RED and start round 1';
 const units=deployment?deploymentPieces():state.units;
 if(!units.some(u=>u.key===selected))selected=units.find(u=>u.side===state.turn)?.key||units[0]?.key||null;
 $('units').replaceChildren();
 for(const u of units){
  const button=document.createElement('button');button.className='unit-button '+u.side+(u.key===selected?' selected':'');
  const f=u.fields||{};button.textContent=u.label+' · '+B.square(u.position)+(f.on_deck?' · deck':'')+(!u.active?' · inactive':'');
  button.onclick=()=>{selected=u.key;actionCode=0;render();};$('units').append(button);
 }
 const u=chosen();$('selection').textContent=u?u.label+' · '+B.square(u.position):'Select a unit.';
 $('unitState').textContent=u?JSON.stringify(u.fields||u,null,2):'No unit selected.';
 $('actionPanel').hidden=deployment||!canAct()||!u||u.side!==state.turn||!u.active||!state.actions[u.group];
 renderActions();renderMovements();updateReports();renderAnnouncements();renderBoard();renderEvents();renderContact();
 $('inspector').textContent=JSON.stringify(state.inspector,null,2);
 if(deployment){renderHosts();renderDeploymentWSM();}
 if(state.waterspace)$('waterspace').value=JSON.stringify(state.waterspace,null,2);
 if(state.done)message(state.result);
 setButtons();
}
function renderActions(){
 const u=chosen();if(!u||state.phase==='deployment')return;
 const list=state.actions[u.group]||[],statuses=state.availability?.[u.key]||{};
 if(!list.some(([code])=>code===actionCode)||(!$('rawMode').checked&&!statuses[String(actionCode)]?.enabled))actionCode=list.find(([code])=>statuses[String(code)]?.enabled)?.[0]??list[0]?.[0]??0;
 $('action').replaceChildren();$('unavailableActions').replaceChildren();
 for(const [code,label]of list){const status=statuses[String(code)],o=option($('action'),label+(status?.enabled?'':' — unavailable'),code);
  o.disabled=!$('rawMode').checked&&!status?.enabled;o.title=status?.reason||'';
  if(!status?.enabled){const li=document.createElement('li');li.textContent=label+': '+(status?.reason||'Unavailable');$('unavailableActions').append(li);}
 }$('action').value=String(actionCode);
 renderChoices();
}
function targets(){const u=chosen();return state?.targets[u?.key]?.[u?.group==='ak'&&actionCode===3?'missile':'attack']||[];}
function renderChoices(){
 const u=chosen();if(!u)return;
 const context=u.key+':'+actionCode,sameContext=context===choiceContext;choiceContext=context;
 const previous=$('choice').value,select=$('choice');select.replaceChildren();let help='';
 const heli=['me','wi'].includes(u.group),red=['ki','ak'].includes(u.group);
 const needsChoice=(heli&&[1,2,5,6].includes(actionCode))||(u.group==='me'&&actionCode===3)||(u.group==='fr'&&actionCode===1)||(red&&(actionCode===2||(u.group==='ak'&&actionCode===3)));
 $('choiceControls').hidden=!needsChoice;
 if(heli&&actionCode===1){for(let i=0;i<=Math.min(2,u.fields.remaining_stingrays);i++)option(select,i+' torpedo'+(i===1?'':'es'),i);help='Launch removes unwanted ammunition; it never replenishes fuel or weapons.';}
 else if(heli&&actionCode===2){
  const budget=u.fields.turn_budget;
  for(const p of B.offsets(7)){
   const cost=Math.max(Math.abs(p.dx),Math.abs(p.dy));const destination=[u.position[0]+p.dx,u.position[1]+p.dy];
   if(cost&&cost<=budget&&destination.every(v=>v>=0&&v<24))option(select,B.square(destination)+' · '+cost+' step'+(cost===1?'':'s'),B.moveChoice(u.position,destination));
  }help='Click a highlighted destination. Diagonal movement costs one step.';
 }else if(u.group==='me'&&actionCode===3){option(select,'Search dip',0);option(select,'Reclassification dip',1);help='Each dip costs three movement-budget steps.';}
 else if(heli&&actionCode===6){for(const h of state.hosts)if(u.group==='me'||h.group==='fr')option(select,h.label,h.id);help='Recovery requires the same square and an available deck.';}
 else if((u.group==='fr'&&actionCode===1)||(heli&&actionCode===5)||(red&&(actionCode===2||(u.group==='ak'&&actionCode===3)))){
  for(const t of targets())if(t.in_range)option(select,t.label,t.choice);
  help=red?'Click a square for a speculative attack, or choose a reported contact to select that target.':'Choose a sensor contact. Separate contacts in the same square remain separate options.';
 }else{option(select,'No additional choice',0);}
 const legal=new Set(availability()?.choices||[]);
 if(!$('rawMode').checked){const valid=[...select.options].filter(o=>legal.has(Number(o.value)));select.replaceChildren();for(const o of valid)select.add(o);}
 if(sameContext&&[...select.options].some(o=>o.value===previous))select.value=previous;
 if(!select.options.length){option(select,'No available choice; use raw mode to test rejection',0).disabled=true;}
 $('choiceHelp').textContent=help;$('boardHint').textContent=help||'Select a unit to inspect it or choose an action.';
 $('rawChoice').value=select.value||0;
 renderBoard();
 setButtons();
}
function movementReason(m,course,speed){
 const unavailable=m.speed_reasons?.[String(speed)]||m.speed_reasons?.[Number(speed).toFixed(1)];
 if(unavailable)return unavailable;
 const position=m.position||(state.units||[]).find(unit=>unit.key===m.key)?.position;
 if(position&&position.some((value,axis)=>value+course[axis]*speed<0||value+course[axis]*speed>23))return 'This direction and speed would leave the board.';
 return '';
}
function renderMovements(){
 $('movements').replaceChildren();
 for(const m of state.movements||[]){
 const saved=moveDraft[m.key]||{course:m.course.some(v=>v!==0)?m.course:[0,1],speed:m.speeds.includes(m.speed)?m.speed:m.speeds[0]};moveDraft[m.key]=saved;
  const row=document.createElement('div');row.className='movement-row';const label=document.createElement('label');label.textContent=m.label+(!m.active?' · inactive':'');
  const course=document.createElement('div');course.className='direction-grid';course.setAttribute('role','group');course.setAttribute('aria-label',m.label+' direction');
  for(const index of [7,0,1,6,-1,2,5,4,3]){
   if(index<0){const center=document.createElement('span');center.textContent='•';course.append(center);continue;}
   const [name,dx,dy]=courses[index],button=document.createElement('button');button.type='button';button.textContent=name.split(' ')[0];button.title=name;button.setAttribute('aria-label',m.label+' '+name);
   const draw=()=>{const chosen=saved.course[0]===dx&&saved.course[1]===dy;button.classList.toggle('selected',chosen);button.setAttribute('aria-pressed',String(chosen));};draw();const reason=movementReason(m,[dx,dy],saved.speed);button.disabled=!m.active||!!reason&&!$('rawMode').checked;if(reason)button.title=name+' — '+reason;
   button.onclick=()=>{saved.course=[dx,dy];renderMovements();};course.append(button);
  }
  const speed=document.createElement('select');speed.setAttribute('aria-label',m.label+' speed');
  m.speeds.forEach(v=>{const reason=movementReason(m,saved.course,v);const item=option(speed,v+' sq/turn'+(reason?' — unavailable':''),v);item.title=reason||'';item.disabled=!!reason&&!$('rawMode').checked;});speed.value=String(saved.speed);
  speed.onchange=()=>{saved.speed=Number(speed.value);renderMovements();};speed.disabled=!m.active;
  row.append(label,course,speed);
  const reasons=[...new Set([...Object.values(m.speed_reasons||{}),movementReason(m,saved.course,saved.speed)].filter(Boolean))];
  if(reasons.length){const help=document.createElement('p');help.className='speed-explanation';help.textContent=reasons.join(' ');row.append(help);}
  $('movements').append(row);
 }
}
function availableReports(){return (state?.events||[]).flatMap(event=>event.sensor_reports||[]);}
function updateReports(){
 const reports=availableReports();
 const latest=reports.filter(report=>report.observer===state.turn&&report.round===state.round&&report.footprint.length).at(-1);
 const key=state.round+':'+state.turn;
 if(lastView!==state.view||reportTurnKey!==key){activeSearch=null;selectedContact=null;lastSearchId=latest?.id||null;lastView=state.view;reportTurnKey=key;}
 if(activeSearch&&!reports.some(report=>report.id===activeSearch.id))activeSearch=null;
 if(!latest)lastSearchId=null;
 if(latest&&latest.id!==lastSearchId){activeSearch=latest;lastSearchId=latest.id;}
 if(selectedContact&&!selectedContact.historical){
  const current=(state.contacts||[]).find(contact=>contact.id===selectedContact.contact.id);
  selectedContact=current?{contact:current,historical:false}:null;
 }
}
function renderAnnouncements(){
 $('announcements').textContent=(state?.announcements||[]).map(report=>{
  const rows=report.rows.map(y=>y+1).join(', ')||'none',cols=report.cols.map(x=>B.letters[x]).join(', ')||'none';
  return `${report.observer} hears ${report.target}: rows ${rows}; columns ${cols}. Each announced line contains one or more vessels.`;
 }).join(' ');
}
function inspectContact(contact,historical=false){selectedContact={contact,historical};renderContact();renderBoard();}
function renderContact(){
 $('contactPanel').hidden=!selectedContact;if(!selectedContact)return;
 const {contact:c,historical}=selectedContact;
 $('contactTitle').textContent=(c.announcement?c.sensor:c.classification)+(historical?' · historical observation':c.retained?' · retained stationary contact':'');
 const alternatives=$('contactAlternatives');alternatives.replaceChildren();
 if(!historical){for(const other of (state.contacts||[]).filter(item=>item.id&&item.position[0]===c.position[0]&&item.position[1]===c.position[1])){
  const button=document.createElement('button');button.textContent=`${other.classification} · ${other.source} · ${other.sensor} · slot ${other.slot+1}`;
  button.className=other.id===c.id?'selected':'';button.onclick=()=>inspectContact(other);alternatives.append(button);
 }}
 const details=$('contactDetails');details.replaceChildren();
 for(const [label,value]of [['Position',B.square(c.position)],['Sensor',c.sensor],[c.announcement?'Announced source':'Detected by',c.source],[c.announcement?'Announced in round':'Detected in round',c.detected_round],['Classification updated in round',c.classified_round],['Original contact slot',c.original_slot===undefined?null:c.original_slot+1],['Original dip',c.original_dip],['Current contact slot',c.slot===undefined?null:c.slot+1]]){
  if(value===null||value===undefined)continue;const dt=document.createElement('dt'),dd=document.createElement('dd');dt.textContent=label;dd.textContent=String(value);details.append(dt,dd);
 }
}
function contactButton(contact,historical=false){
 const button=document.createElement('button');button.type='button';button.className='contact '+(contact.announcement?'announcement':({possub:'possub',Sub:'sub',NonSub:'nonsub'}[contact.classification]||'vessel'));
 button.textContent=`◇ ${contact.announcement?contact.sensor:contact.classification||contact.label}`;button.title=`${contact.source||contact.label} · ${B.square(contact.position)} · click for details`;
 button.onclick=event=>{event.stopPropagation();inspectContact(contact,historical);};return button;
}
function renderEvents(){
 $('events').replaceChildren();if(!state?.events.length){$('events').textContent='No actions yet.';return;}
 for(const event of [...state.events].reverse()){
  const row=document.createElement('details'),heading=document.createElement('summary');heading.textContent=`#${event.number} · R${event.round} ${event.side} · ${event.label}`+((event.sensor_reports||[]).length?' — '+event.sensor_reports.map(report=>report.summary).join('; '):'');row.append(heading);
  if(event.result){const p=document.createElement('p');p.textContent=event.result;row.append(p);}
  for(const report of event.sensor_reports||[]){
   const box=document.createElement('div');box.className='sensor-report';const p=document.createElement('p');
   p.textContent=`${report.observer} · ${report.source} · ${report.sensor}${report.reclassification?' (reclassification)':''}: ${report.summary}.`+(report.remembered_count?` ${report.remembered_count} previously confirmed NonSub contact(s) retained.`:'');box.append(p);
   if(report.footprint.length){const button=document.createElement('button');button.textContent='Show search area';button.onclick=()=>{activeSearch=report;$('showSearch').checked=true;renderBoard();};box.append(button);}
   for(const contact of report.contacts){const line=document.createElement('div');line.className='contact-entry';line.append(contactButton(contact,true));const text=document.createElement('span');text.textContent=` ${B.square(contact.position)} · slot ${contact.slot+1} · round ${contact.detected_round}`;line.append(text);box.append(line);}
   row.append(box);
  }
  if(event.changes?.length){const pre=document.createElement('pre');pre.textContent=JSON.stringify(event.changes,null,2);row.append(pre);}
  $('events').append(row);
 }
}
function renderBoard(){
 const board=$('board');board.replaceChildren();board.style.gridTemplateColumns='28px repeat(24,1fr)';
 const pieces=state?.phase==='deployment'?deploymentPieces():state?.pieces||[],u=chosen();
 const highlights=new Set();
 const searchArea=new Set(($('showSearch').checked&&activeSearch?activeSearch.footprint:[]).map(p=>p.join(',')));
 $('searchLabel').textContent=activeSearch?`${activeSearch.observer} · ${activeSearch.source} · ${activeSearch.sensor} · round ${activeSearch.round}${activeSearch.round!==state?.round||activeSearch.observer!==state?.turn?' · historical search':''}`:'Select a search in the event log.';
 const announcements=state?.announcements||[];
 const announcedTeams=(dimension,index)=>[...new Set(announcements.filter(report=>report[dimension].includes(index)).map(report=>report.target))];
 if(canAct()&&u&&['me','wi'].includes(u.group)&&actionCode===2){for(const o of $('choice').options){if(o.disabled)continue;const c=Number(o.value),dx=Math.floor(c/15)-7,dy=c%15-7;highlights.add((u.position[0]+dx)+','+(u.position[1]+dy));}}
 const axis=(text,row,col)=>{
  const teams=col===1?announcedTeams('rows',24-row):row===25?announcedTeams('cols',col-2):[];
  const e=document.createElement('div');e.className='axis'+(teams.length?' announcement-axis '+(teams.length===1?teams[0]:'BOTH'):'');
  e.textContent=text;e.style.gridRow=row;e.style.gridColumn=col;
  if(teams.length)e.title=teams.join(' and ')+' vessels announced on this '+(col===1?'row':'column');
  board.append(e);
 };
 for(let y=23;y>=0;y--){axis(String(y+1).padStart(2,'0'),24-y,1);
  for(let x=0;x<24;x++){
   const zone=state?.zones?.[y]?.[x];const band=zone===undefined?B.bands.find(b=>y>=b.low&&y<b.high):B.bands[Math.floor(zone/5)];
   const group=zone===undefined?Math.min(Math.floor(x/5),4):zone%5,cell=document.createElement('div');cell.className='cell';cell.style.gridRow=24-y;cell.style.gridColumn=x+2;cell.style.backgroundColor=band.colors[group%2];cell.title=B.square([x,y]);cell.tabIndex=0;cell.setAttribute('role','button');cell.setAttribute('aria-label',cell.title);
   if(highlights.has(x+','+y))cell.classList.add('reachable');
   if(searchArea.has(x+','+y))cell.classList.add('search-area');

   if(state?.phase==='deployment'&&u){const allowed=B.placementAllowed(u.group,[x,y],state.deployment_rows||{});cell.classList.add(allowed?'deployment-allowed':'deployment-blocked');cell.setAttribute('aria-disabled',String(!allowed));if(!allowed)cell.tabIndex=-1;}
   const slope=state?.slopes?.[y]?.[x];if(slope?.some(v=>v!==0))cell.classList.add('slope');
   const click=()=>boardClick(x,y);cell.onclick=click;cell.onkeydown=event=>{if(event.target===cell&&['Enter',' '].includes(event.key)){event.preventDefault();click();}};
   const stack=document.createElement('div');stack.className='pieces';
   for(const piece of pieces.filter(p=>p.position[0]===x&&p.position[1]===y)){
    const el=document.createElement('button');el.className='piece '+piece.side+(piece.key===selected?' selected':'')+(!piece.active?' inactive':'');el.textContent=piece.label.replace('Wave Class','RFA').replace('Frigate','F').replace('Merchant','MV').replace('Merlin','M').replace('Wildcat','W');el.title=piece.label;el.onclick=event=>{event.stopPropagation();selected=piece.key;actionCode=0;render();};stack.append(el);
   }
   const reports=(state?.contacts||[]).filter(c=>c.position[0]===x&&c.position[1]===y);
   const detailed=reports.filter(report=>report.id);
   if(detailed.length){const marker=contactButton(detailed[0]);marker.textContent=detailed.length>1?'◇'+detailed.length:detailed[0].announcement?'◇':({possub:'?',Sub:'S',NonSub:'N'}[detailed[0].classification]||'V');marker.title=detailed.map(report=>`${report.classification} · ${report.observer} · ${report.source} · ${report.sensor}`).join('\n')+'\nClick to inspect contacts';marker.setAttribute('aria-label',marker.title);if(detailed.some(report=>selectedContact?.contact.id===report.id)&&!selectedContact?.historical)marker.classList.add('selected');stack.append(marker);}
   for(const report of reports.filter(report=>!report.id)){const marker=document.createElement('span');marker.className='contact transmission';marker.textContent='◇';marker.title=report.label;stack.append(marker);}
   cell.append(stack);board.append(cell);
  }
 }
 const drawAnnouncement=(dimension,index,team)=>{
  const band=document.createElement('div');band.className='sonar-band '+(dimension==='rows'?'row-band':'col-band')+' '+team+(announcedTeams(dimension,index).length>1?' overlap':'');
  band.style.gridColumn=dimension==='rows'?'2 / span 24':String(index+2);
  band.style.gridRow=dimension==='rows'?String(24-index):'1 / span 24';
  band.setAttribute('aria-hidden','true');board.append(band);
 };
 for(const dimension of ['rows','cols']){
  const indices=new Set(announcements.flatMap(report=>report[dimension]));
  for(const index of indices)for(const team of announcedTeams(dimension,index))drawAnnouncement(dimension,index,team);
 }
 const wsm=state?.phase==='deployment'?(deploymentTeam()==='RED'?draft:null):state?.waterspace;
 if(wsm){
  for(const boundary of wsm.vert_div){if(!(boundary>0&&boundary<24))continue;const line=document.createElement('div');line.className='wsm-line vertical';line.style.gridColumn=String(boundary+2);line.style.gridRow='1 / span 24';board.append(line);}
  for(const boundary of wsm.hori_div){if(!(boundary>0&&boundary<24))continue;const line=document.createElement('div');line.className='wsm-line horizontal';line.style.gridColumn='2 / span 24';line.style.gridRow=String(25-boundary);board.append(line);}
 }
 for(let x=0;x<24;x++)axis(B.letters[x],25,x+2);
 // Labels follow server zone IDs, so future colouring offsets are not assumed by the GUI.
 if(state?.zones){
  for(let id=0;id<25;id++){
   const cells=[];for(let y=0;y<24;y++)for(let x=0;x<24;x++)if(state.zones[y][x]===id)cells.push([x,y]);
   if(!cells.length)continue;
   const xs=cells.map(p=>p[0]),ys=cells.map(p=>p[1]),band=B.bands[Math.floor(id/5)];
   const el=document.createElement('div');el.className='region';el.setAttribute('aria-hidden','true');el.style.gridColumn=`${Math.min(...xs)+2} / span ${Math.max(...xs)-Math.min(...xs)+1}`;el.style.gridRow=`${24-Math.max(...ys)} / span ${Math.max(...ys)-Math.min(...ys)+1}`;
   const label=document.createElement('span');label.textContent=band.name+' '+(id%5+1);label.style.color=band.ink[(id%5)%2];el.append(label);board.append(el);
  }
 }
}
function boardClick(x,y){
 const u=chosen();if(!u||busy)return;
 if(state.phase==='deployment'){
  if(!B.placementAllowed(u.group,[x,y],state.deployment_rows||{})){message(names[u.group]+' may start only in rows '+(state.deployment_rows[u.group]||[]).join(', ')+'.',true);return;}
  draft[u.group][u.unit]=[x,y];if(['ki','ak'].includes(u.group))$('wsmConfirmed').checked=false;syncDraft();render();return;
 }
 if(!canAct()||u.side!==state.turn)return;
 if(['me','wi'].includes(u.group)&&actionCode===2){
  const c=B.moveChoice(u.position,[x,y]);if(c!==null&&[...$('choice').options].some(o=>o.value===String(c))){$('choice').value=String(c);$('rawChoice').value=c;message('Destination '+B.square([x,y])+'. Press Execute action.');}else message('Destination exceeds this helicopter’s remaining budget.',true);
 }else{
  const options=targets().filter(t=>t.in_range&&t.position[0]===x&&t.position[1]===y);
  if(options.length){const target=options.find(t=>!t.square)||options[0];$('choice').value=String(target.choice);$('rawChoice').value=target.choice;message(target.label+'. Press Execute action.');}
 }
}
$('closeContact').onclick=()=>{selectedContact=null;renderContact();renderBoard();};
$('showSearch').onchange=renderBoard;
$('clearSearch').onclick=()=>{activeSearch=null;renderBoard();};
$('action').onchange=()=>{actionCode=Number($('action').value);renderChoices();};
$('choice').onchange=()=>{$('rawChoice').value=$('choice').value;};
$('rawMode').onchange=()=>{$('rawChoice').hidden=!$('rawMode').checked;$('choice').disabled=$('rawMode').checked;renderActions();setButtons();};
$('execute').onclick=()=>{const u=chosen();if(u)send({type:'action',group:u.group,unit:u.unit,action:actionCode,choice:Number($('rawMode').checked?$('rawChoice').value:$('choice').value)});};
$('finish').onclick=()=>{const movements={};for(const m of state.movements){(movements[m.group]??=[])[m.unit]=moveDraft[m.key];}send({type:'finish',movements});};
$('broadcast').onclick=()=>{try{send({type:'broadcast',...JSON.parse($('waterspace').value)});}catch(e){message('Invalid waterspace JSON: '+e.message,true);}};
$('perspective').onchange=()=>send({type:'view',perspective:$('perspective').value});
$('undo').onclick=()=>send({type:'undo'});$('export').onclick=()=>send({type:'export'});
$('dismissMessage').onclick=()=>message('');
$('previewDeployment').onclick=()=>{try{
 const value=JSON.parse($('deploymentJson').value);
 for(const key of deploymentKeys())if(!Array.isArray(value[key]))throw new Error('Missing array '+key);
 for(const key of deploymentKeys())draft[key]=value[key];
 $('wsmConfirmed').checked=false;render();message('Deployment preview updated for '+deploymentTeam()+'.');
}catch(e){message(e.message,true);}};
$('deploy').onclick=()=>{try{
 const value=JSON.parse($('deploymentJson').value);
 for(const key of deploymentKeys())if(!Array.isArray(value[key]))throw new Error('Missing array '+key);
 for(const key of deploymentKeys())draft[key]=value[key];
 if(deploymentTeam()==='BLUE')send({type:'confirm_blue',deployment:draft,seed:Number($('seed').value)});
 else{if(!$('wsmConfirmed').checked)throw new Error('Confirm RED WSM first.');send({type:'deploy',deployment:draft,seed:state.seed,wsm_confirmed:true});}
}catch(e){message(e.message,true);}};
$('wsmConfirmed').onchange=setButtons;
$('new').onclick=()=>{
 if(state?.phase==='play'&&!confirm('Prepare a new deployment? Export the current replay first if you want to keep it.'))return;
 // This is a local draft; the active game is replaced only when Deploy succeeds.
 send({type:'template'});
};
$('forget').onclick=()=>{stopped=true;clearTimeout(retry);try{localStorage.removeItem('merlinDebugToken');}catch{}socket?.close();location.reload();};
$('import').onclick=()=>$('replayFile').click();
$('replayFile').onchange=async event=>{const file=event.target.files[0];if(!file)return;try{if(file.size>2000000)throw new Error('Replay exceeds 2 MB.');const replay=JSON.parse(await file.text());send({type:'import',replay});}catch(e){message(e.message,true);}event.target.value='';};
renderBoard();connect();