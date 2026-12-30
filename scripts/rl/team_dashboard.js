"use strict";
// Describe the selected run only. The current training schedule may be
// different from a replay, or from the worker finishing the previous block.
function allianceSetup(r){
  const v=r.contact_contract?.template;
  const known=['v10','v11','v12','v13','v14','v15'].includes(v);
  const p=r.sender?.profile;
  const fast=p?.only_at_stop&&p.guide>6.25;
  const shooter=!p?'Standard':fast?(p.long_map?.length?'Faster close feed + range tuning':'Faster close feed'):'Custom';
  const hopper=r.hopper||v==='v11'?'Expanded':known?'Original':'Unrecorded';
  const fuel=!known?'Unrecorded':v==='v15'?'Increased · calibrated rollers':['v12','v13','v14'].includes(v)?'Increased':'Standard';
  const shots=r.auto_horn?.shots?.reduce((a,b)=>a+b,0);
  const horn=r.auto_horn?.sensor??r.auto_score;
  const accuracy=shots>0&&Number.isInteger(horn)&&horn<=shots
    ?horn+' / '+shots+' · '+(100*horn/shots).toFixed(1)+'%':null;
  const split=horn==null?null:'AUTO '+horn+(r.auto_score>horn?' + '+(r.auto_score-horn)+' during pause':'');
  const route=r.opening?.version?'AUTO v'+r.opening.version+
    (r.opening.params?.center_preload?' · Center preload':''):null;
  const collection=r.tempo?.pickup_memory
    ?(r.collection_plan?'Pickup memory · '+r.collection_plan.capacity+' FUEL reference · Pickup credit':'Pickup memory')
    :null;
  return {shooter,hopper,fuel,accuracy,collection,split,route};
}
(()=>{
const names=['Right trench','Left trench','Behind HUB'], keys=['R','L','H'];
const palette=['#50e3bb','#b19aff','#ffd34f'];
const lineup=i=>'<span class="initial" style="--accent:'+palette[i]+'">'+keys[i]+'</span>';
const label=r=>r.layout==='official'?'Official':'Randomized';
const tag=r=>r.rollout_only?'Fixed policy · No training':(r.pause_ticks?'AUTO + ':'')+(r.explore?'PPO training':'Evaluation');
let snapshot,record=null,paused=false,fetching=false,offline=false,selection=0,raf=0,lastList='';
let requestedRun=new URLSearchParams(location.search).get('run');
const requestedTick=Number(new URLSearchParams(location.search).get('tick'));
const local=['127.0.0.1','localhost'].includes(location.hostname);
const pair=local&&['8773','8774'].includes(location.port);
if(pair||(local&&['8766','8767'].includes(location.port))){
  const nav=document.querySelector('.modeSwitch');
  const here=nav.querySelector('[aria-current]');
  const other=document.createElement('a');
  const ports=pair?['8773','8774']:['8766','8767'];
  const labels=pair?['Memory','Pickup credit']:['Main','Ferry'];
  const main=location.port===ports[0];
  const peer=new URL('/team',location.href);
  peer.port=ports[main?1:0];
  here.textContent=labels[main?0:1];
  other.textContent=labels[main?1:0];
  other.href=peer.href;
  if(main)nav.append(other);else nav.insertBefore(other,here);
}
const matchNumber=r=>1+snapshot.history.filter(m=>m.index<r.index).length;
function map(positions,trails) {
  const canvas=$('fieldMap');
  // Draw the same regulation outlines as the solo view. Team telemetry
  // supplies chassis centres only, so no yaw arrows or synthetic FUEL.
  draw(canvas,null,0);
  const ctx=canvas.getContext('2d');
  const u=Math.min((canvas.clientWidth-4)/16.54,(canvas.clientHeight-4)/8.07);
  if(u<=0)return;
  ctx.save();
  ctx.lineCap='round';ctx.lineJoin='round';
  trails.forEach((trail,i)=>{
    ctx.beginPath();
    for(const [x,y] of trail)ctx.lineTo(y,x);
    ctx.lineWidth=2.7/u;ctx.strokeStyle=palette[i];ctx.globalAlpha=.72;ctx.stroke();
    if(trail.length){
      ctx.beginPath();ctx.arc(trail[0][1],trail[0][0],3/u,0,Math.PI*2);ctx.fillStyle=palette[i];ctx.fill();
    }
  });
  ctx.globalAlpha=1;
  positions.forEach(([x,y],i)=>{
    const radius=Math.min(16,Math.max(8,u*.38));
    ctx.beginPath();ctx.arc(y,x,radius/u,0,Math.PI*2);
    ctx.lineWidth=2/u;ctx.strokeStyle='#0c1016';ctx.fillStyle=palette[i];ctx.fill();ctx.stroke();
    ctx.font='800 '+Math.max(10,radius*1.03)/u+'px Segoe UI, sans-serif';
    ctx.fillStyle='#0c1016';ctx.textAlign='center';ctx.textBaseline='middle';ctx.fillText(keys[i],y,x+.4/u);
  });
  ctx.restore();
}
function stats(r){
  const a=r.all_transfers||r.transfer;
  $('vision').textContent=r.radio?
    'Ferry trial · '+r.radio.announced+' FUEL announced · '+r.radio.visible_offers+
      ' camera-confirmed pickup options · '+r.radio.look_offers+' short looks offered':
    'Each robot fuses its own four cameras and receives teammate positions.';
  $('scopeNote').textContent=record?'Final match totals':'Current match';
  $('counts').innerHTML=[[sum(r.raw_passes),'Launched'],[a.landings,'Tracked landings'],
    [a.cross_pickups,'Peer pickups'],[a.conversions,'Peer scores']]
    .map(([value,k])=>'<div><span>'+k+'</span><strong>'+value+'</strong></div>').join('');
  $('passStats').innerHTML='<table><thead><tr><th>Robot</th><th>Sent</th><th>Picked up</th><th>Scored</th><th>Assists</th></tr></thead><tbody>'+
    a.per_robot.map((m,i)=>'<tr><td>'+lineup(i)+names[i].split(' ').at(i===2?1:0)+'</td><td>'+r.raw_passes[i]+'</td><td>'+m.cross_pickups+'</td><td>'+m.conversions+'</td><td>'+m.assists+'</td></tr>').join('')+'</tbody></table>';
  $('creditNote').textContent=r.all_transfers ?
    a.passes+' passes tracked, including '+a.recycled_passes+' recycled. Peer goals require a different robot to collect at home and score.' :
    a.passes+' first-use passes tracked. Launches include recycled FUEL. The other counts exclude it.';
}
function list(){
  const rows=snapshot.history;
  const sig=[rows.length,rows.at(-1)?.index,record?.result.index].join('/');
  if(sig===lastList)return;
  lastList=sig;
  $('completed').textContent=rows.length+' completed';
  if(!rows.length){$('records').textContent='Waiting for the first full match.';return}
  const header=rows[0].verified.map((_,i)=>'<th style="color:'+palette[i]+'">'+['Right','Left','HUB'][i]+'</th>').join('');
  $('records').innerHTML='<table><thead><tr><th>Replay</th><th class="optional">Mode</th>'+header+'<th>Team</th><th>Review</th></tr></thead><tbody>'+
    rows.slice().reverse().map(r=>{
      const flags=r.holds===null?'—':r.holds.map(h=>'<button class="warn" data-tick="'+h.tick+'" title="Replay a loaded shooting hold">'+keys[h.robot]+' '+clock(h.tick)+'</button>').join(' ');
      return '<tr data-id="'+r.index+'" class="'+(record?.result.index===r.index?'selected':'')+'">'+
        '<td><button aria-label="Replay match '+matchNumber(r)+'">▷ '+matchNumber(r)+'<span class="layoutword">'+label(r)+'</span></button></td>'+
        '<td class="optional">'+(r.rollout_only?'Fixed policy':(r.pause_ticks?'AUTO + ':'')+(r.explore?'PPO':'Eval'))+' · '+String(r.index).padStart(4,'0')+'</td>'+r.verified.map(n=>'<td>'+n+'</td>').join('')+
        '<td><b>'+r.team_score+'</b></td><td>'+flags+'</td></tr>';
    }).join('')+'</tbody></table>';
  $('replayHelp').textContent='Select a match to replay. Gold times mark repeated fire requests with no launch for 15 eligible seconds.';
}
function render(){
  if(!snapshot)return;
  const live=snapshot.live, r=record?.result||live;
  list();
  const status=offline?'Disconnected':record?'Replay':paused?'Paused':snapshot.status;
  $('state').textContent=status;
  $('state').classList.toggle('on',status==='Live');
  $('stamp').textContent=snapshot.updated?new Date(snapshot.updated*1000).toLocaleTimeString('en-GB'):'';
  $('scrub').hidden=!record;
  $('hold').hidden=!!record;
  const warning=offline?'Connection lost. Retrying the local monitor.':paused?'View paused. The simulation runs independently.':
    snapshot.status==='Stale'?'No recent team update. Showing the last saved positions.':'';
  $('notice').hidden=!warning;$('notice').textContent=warning;
  if(!r)return;
  document.title=r.rollout_only?'FRC · Shooter test':'FRC · Alliance training';
  const tick=record?Number($('seek').value):Math.round(r.clock_s*10);
  const frame=record?record.paths.map(p=>p[tick]):r.xy.map(([x,y],i)=>[x,y,r.load[i],r.verified[i],r.phases[i]]);
  const trails=record?record.paths.map(p=>p.slice(Math.max(0,tick-80),tick+1)):frame.map((_,i)=>snapshot.trail.map(p=>p[i]));
  const phaseNames=frame.map(row=>row[4]);
  const disabled=phaseNames.includes('disabled');
  $('matchName').textContent=r.rollout_only?'Shooter test':r.stage==='match'?'Match '+matchNumber(r):'Practice';
  $('mode').textContent=tag(r);
  const setup=allianceSetup(r);
  $('setup').hidden=false;
  $('shotSetup').textContent=setup.shooter;
  $('shotSetup').classList.toggle('calibrated',!!r.sender);
  $('hopperSetup').textContent=setup.hopper;
  $('fuelSetup').textContent=setup.fuel;
  $('autoAccuracy').hidden=!setup.accuracy;
  $('autoRatio').textContent=setup.accuracy||'';
  $('context').textContent=(r.radio?'Ferry trial · ':'')+label(r)+' layout · Seed '+r.seed+' · Run '+String(r.index).padStart(4,'0')+
    (setup.route?' · '+setup.route:'')+
    (setup.collection?' · '+setup.collection:'');
  $('score').textContent=sum(frame,a=>a[3]);
  // Keep the full ledger intact. Show flights settling in the pause separately.
  const opening=r.auto_score??(record&&!r.pause_ticks&&record.paths.every(p=>p.length>200)
    ?sum(record.paths,p=>p[200][3]):null);
  $('split').hidden=opening==null;
  $('split').textContent=opening==null?'':(record||snapshot.status==='Finished'?'Final':'Live')+' · '+(setup.split??'AUTO '+opening)+
    ' + TELEOP '+(r.team_score-opening)+' = '+r.team_score+' FUEL';
  $('onboard').textContent=sum(frame,a=>a[2]);
  $('thirdLabel').textContent=record?'Replay':'Sim speed';
  $('third').textContent=record?$('rate').value:r.wall_s?((r.physical_s??r.elapsed_s)/r.wall_s).toFixed(2)+'×':'—';
  $('clock').value=tick/10;
  $('elapsed').textContent=clock(tick)+(record?'.'+tick%10:'');
  $('feed').className='tag '+(record?'':r.feed_open?'open':'closed');
  $('feed').textContent=record?'Recorded routes':disabled?'Disabled · FUEL settling':r.feed_open?'Scoring window open':'Scoring window closed';
  $('rig').textContent=r.cameras+' RGB-D cameras';
  $('robots').innerHTML=frame.map((row,i)=>{
    const exit=r.first_exit_s[i];
    return '<div class="bot" style="--accent:'+palette[i]+'"><div class="identity">'+lineup(i)+names[i]+'</div>'+
      '<span class="phase">'+phaseIcon(phaseNames[i])+'</span>'+
      '<div class="first">Scored<strong>'+row[3]+'</strong></div><div>On board<strong>'+row[2]+'</strong></div>'+
      '<div>First exit<strong>'+(exit!=null&&exit<=tick/10?dec(exit)+' s':'—')+'</strong></div></div>';
  }).join('');
  $('fieldNote').textContent=record?'Recorded at 10 Hz · 8 s trails · Blue alliance on the left':'Positions every simulated second · Up to 8 s of trails · Blue alliance on the left';
  $('health').textContent=(record?'Final totals':'Shared HUB')+' · '+r.team_score+' verified / '+r.sensor+' sensor events';
  if(r.pause_ticks){
    $('health').textContent+=r.auto_score==null?' · Programmed AUTO':
      ' · '+setup.split+' + TELEOP '+r.teleop_score;
    $('fieldNote').textContent+=' · Unopposed AUTO · '+(record?'3 s pause omitted from path replay':'3 s pause at 20 s');
  }
  $('training').textContent=live?(live.rollout_only?'Fixed policy test':'Trainer · '+(live.stage==='match'?'Match '+matchNumber(live):'Practice'))+' · '+clock(live.clock_s*10)+' · '+live.team_score+' FUEL':'';
  map(frame,trails);
  if(!record||$('counts').dataset.match!==String(r.index)){
    stats(r);$('counts').dataset.match=record?String(r.index):'live';
  }
}
function stop(){
  cancelAnimationFrame(raf);raf=0;$('play').textContent='Play';
}
function play(){
  if(!record)return;
  if(raf){stop();return}
  const s=$('seek');
  if(s.value===s.max)s.value=0;
  const start=performance.now(),first=+s.value,rate=parseInt($('rate').value,10);
  $('play').textContent='Pause';
  function step(now){
    const tick=Math.min(+s.max,first+Math.floor((now-start)*rate/100));
    if(+s.value!==tick){s.value=tick;render()}
    if(tick>=+s.max)stop();else raf=requestAnimationFrame(step);
  }
  render();raf=requestAnimationFrame(step);
}
async function loadMatch(id,tick){
  const seq=++selection;
  stop();
  try{
    const res=await fetch('/api/team/'+String(id).padStart(4,'0'),{cache:'no-store',signal:AbortSignal.timeout(5000)});
    if(!res.ok)throw Error('Replay unavailable');
    const detail=await res.json();
    if(seq!==selection)return;
    record=detail;paused=false;
    $('seek').max=record.paths[0].length-1;
    $('seek').value=tick;
    syncPause();render();
    $('matchName').scrollIntoView({block:'nearest'});
  }catch(e){
    if(seq===selection)$('replayHelp').textContent='Replay unavailable. Try another match.';
  }
}
function syncPause(){
  const b=$('hold');
  b.setAttribute('aria-pressed',paused);
  b.querySelector('span').textContent=paused?'Resume view':'Pause view';
  b.setAttribute('aria-label',b.querySelector('span').textContent);
  b.querySelector('path').setAttribute('d',paused?'M5 3 16 10 5 17z':'M6 4v12M14 4v12');
}
async function update(){
  if(paused||fetching)return;
  fetching=true;
  try{
    const response=await fetch('/api/team',{cache:'no-store',signal:AbortSignal.timeout(4000)});
    if(!response.ok)throw Error('No snapshot');
    const next=await response.json();
    // A fork carries the source result for checkpoint validation, without
    // a local replay. Exclude that dependency from this experiment's scores.
    if(pair)next.history=next.history.filter(r=>r.holds!==null||r.contact_contract?.template==='v15');
    if(paused)return;
    snapshot=next;offline=false;
    if(!record||!raf)render();
    if(requestedRun!==null){
      const id=requestedRun;
      requestedRun=null;
      if(/^\d{1,4}$/.test(id)&&snapshot.history.some(r=>r.index===Number(id))){
        await loadMatch(id,Number.isInteger(requestedTick)&&requestedTick>=0&&requestedTick<=1599?requestedTick:0);
      }
    }
  }catch(e){
    offline=true;
    $('state').textContent='Reconnecting';$('state').classList.remove('on');
    $('notice').hidden=false;$('notice').textContent='Waiting for team data. Retrying automatically.';
    console.error(e);
  }finally{fetching=false}
}
$('records').onclick=e=>{
  const row=e.target.closest('[data-id]');
  if(row)loadMatch(row.dataset.id,Number(e.target.closest('button')?.dataset.tick||0));
};
$('hold').onclick=()=>{paused=!paused;syncPause();render();if(!paused)update()};
$('back').onclick=()=>{selection++;stop();record=null;history.replaceState(null,'',location.pathname);render();update()};
$('play').onclick=play;
$('rate').onchange=()=>{if(raf){stop();play()}else render()};
$('seek').oninput=()=>{stop();render()};
document.addEventListener('visibilitychange',()=>{if(document.hidden)stop();else update()});
window.addEventListener('resize',render);
update();setInterval(()=>{if(!document.hidden)update()},1000);
})();
