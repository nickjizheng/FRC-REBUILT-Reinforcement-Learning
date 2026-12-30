"use strict";
const $ = id => document.getElementById(id);
const fmt = n => n == null ? '—' : String(n);
const dec = n => n == null ? '—' : n.toFixed(1);
const pct = (a,b) => b ? (100*a/b).toFixed(1)+'%' : '—';
const clock = tick => {
  const seconds = Math.floor(tick/10);
  return Math.floor(seconds/60)+':'+String(seconds%60).padStart(2,'0');
};
const colors = ['#50e3bb','#b19aff','#edf2fa'];
const layouts = ['Official field','Randomized field'];
const phases = {
  exit:['Exiting','M4 4h7v12H4zM8 10h10m-3-3 3 3-3 3'],
  collect:['Collecting','M3 9v7h14V9M10 2v10M6 8l4 4 4-4'],
  ferry:['Passing','M2 15Q10-4 18 15M12 13l6 2 0-6'],
  disabled:['Disabled','M6 3v14M14 3v14'],
  home:['Home sweep','M2 9l8-7 8 7M5 8v9h10V8M8 12h4'],
  return:['Returning','M7 3 2 8l5 5M3 8h9a5 5 0 0 1 0 10H8'],
  shoot:['Shooting','M18 10a8 8 0 1 1-16 0 8 8 0 0 1 16 0M14 10a4 4 0 1 1-8 0 4 4 0 0 1 8 0M10 10l8-8'],
};
const kinds={train:'PPO training',control:'Reference test',candidate:'Candidate test'};
const version=p=>/^neural_return_v[0-9]+$/.test(p)?p.split('_').pop().toUpperCase():'Baseline';
const policyLabel=r=>version(r.pace)+(r.strategy?' strategy':'');
const avg=r=>(r.official+r.random)/2;
const sum=(arr,fn=x=>x)=>arr.reduce((acc,x)=>acc+fn(x),0);
const phaseIcon=p=>phases[p]?`<svg aria-hidden="true" viewBox="0 0 20 20"><path d="${phases[p][1]}"/></svg>${phases[p][0]}`:'Waiting';
let data, frozen=false, busy=false, broken=false, signature='', series=[], replay=null, playing=false, raf;
const enabled = new Set(['official','random','mean']);

function cards(id) {
  return layouts.map((label,i)=>{
    const card=$('field').content.firstElementChild.cloneNode(true);
    card.querySelector('.layout').textContent=label;
    card.querySelector('canvas').setAttribute('aria-label',label+' top-down position map');
    $(id).append(card);
    return card;
  });
}
const liveCards=$('liveFields') && cards('liveFields'), replayCards=$('replayFields') && cards('replayFields');

// Convert field metres to a landscape display, with the blue alliance at left.
function draw(canvas, field, index, route=false) {
  const w=canvas.clientWidth,h=canvas.clientHeight;
  if(!w || !h) return;
  const ratio=Math.min(2,window.devicePixelRatio||1);
  if(canvas.width!==Math.round(w*ratio)||canvas.height!==Math.round(h*ratio)){
    canvas.width=Math.round(w*ratio);canvas.height=Math.round(h*ratio);
  }
  const ctx=canvas.getContext('2d'), u=Math.min((w-4)/16.54,(h-4)/8.07);
  ctx.setTransform(1,0,0,1,0,0);ctx.clearRect(0,0,canvas.width,canvas.height);
  ctx.setTransform(ratio*u,0,0,ratio*u,canvas.width/2,canvas.height/2);
  ctx.lineWidth=.035;
  const line=(x,y,a,b,color,l=.035)=>{
    ctx.beginPath();ctx.moveTo(x,y);ctx.lineTo(a,b);ctx.strokeStyle=color;ctx.lineWidth=l;ctx.stroke();
  };
  const box=(x,y,w,h,c)=>{ctx.fillStyle=c;ctx.fillRect(x,y,w,h)};
  const outline=(x,y,w,h,c,l=.04)=>{ctx.strokeStyle=c;ctx.lineWidth=l;ctx.strokeRect(x,y,w,h)};
  box(-8.27,-4.035,16.54,8.07,'#101822');
  box(-8.27,-4.035,4.63,8.07,'#12243a');
  box(3.64,-4.035,4.63,8.07,'#2a1d28');
  for(let i=-8;i<=8;i++)line(i,-4,i,4,'#9fbdda13');
  for(let j=-4;j<=4;j++)line(-8.27,j,8.27,j,'#9fbdda13');
  ctx.setLineDash([.19,.18]);line(0,-4,0,4,'#7e8fa366',.045);ctx.setLineDash([]);
  for(const s of [-1,1]){
    ctx.save();ctx.scale(s,1);
    const col=s===-1?'#5997f4':'#fa7284';
    box(8.14,-4.035,.13,8.07,col);
    ctx.setLineDash([.14,.13]);line(3.645,-4,3.645,4,col+'99',.04);ctx.setLineDash([]);
    for(const t of [-1,1]){
      ctx.save();ctx.scale(1,t);
      box(3.08,.597,1.13,1.854,'#2b3848');
      for(let v=.71;v<=2.4;v+=.18) line(3.14,v,4.15,v,'#60708399',.042);
      outline(3.08,.597,1.13,1.854,'#647487');
      box(3.05,2.45,1.19,.23,'#4b586a');
      outline(3.05,2.45,1.19,.23,'#8294ab');
      for(let v=3.1;v<4.25;v+=.36)line(v,2.76,v,3.94,col+'60',.07);
      ctx.restore();
    }
    box(3.045,-.6,1.2,1.2,'#101621');
    outline(3.045,-.6,1.2,1.2,col,.08);
    outline(3.265,-.38,.76,.76,col+'ad',.055);
    ctx.restore();
  }
  outline(-8.27,-4.035,16.54,8.07,'#566579',.055);
  if(!field?.pose)return;
  if(field.fuel?.length){
    ctx.fillStyle='#ffd44e';ctx.beginPath();
    for(const [x,y] of field.fuel){ctx.moveTo(y+.079,x);ctx.arc(y,x,.079,0,Math.PI*2)}
    ctx.fill();
  }
  const color=colors[index];
  if(field.trail?.length){
    ctx.beginPath();
    for(const [x,y] of field.trail)ctx.lineTo(y,x);
    ctx.lineJoin='round';ctx.lineCap='round';ctx.lineWidth=route?.067:.1;
    ctx.strokeStyle=color;ctx.globalAlpha=route?.73:.86;
    if(!route)ctx.setLineDash([.14,.14]);
    ctx.stroke();ctx.setLineDash([]);ctx.globalAlpha=1;
  }
  const [x,y,yaw]=field.pose;
  ctx.save();ctx.translate(y,x);ctx.rotate(Math.PI/2-yaw);
  ctx.shadowBlur=8;ctx.shadowColor=color;
  box(-.56,-.43,.86,.86,'#0b121c');outline(-.56,-.43,.86,.86,color,.085);
  ctx.shadowBlur=0;
  ctx.beginPath();ctx.moveTo(.51,0);ctx.lineTo(-.29,-.28);ctx.lineTo(-.15,0);ctx.lineTo(-.29,.28);
  ctx.closePath();ctx.fillStyle=color;ctx.fill();
  ctx.restore();
}
function renderFields(nodes,fields,replaying=false){
  nodes.forEach((node,i)=>{
    const f=fields?.[i], get=sel=>node.querySelector(sel);
    get('.score').textContent=fmt(f?.score);
    get('.load').textContent=fmt(f?.load);
    get('.shots').textContent=fmt(f?.shots);
    get('.phase').innerHTML=phaseIcon(f?.phase);
    get('.overlay').hidden=!!f?.pose;
    get('.overlay').textContent=f?'Position unavailable':'Waiting for field data';
    draw(get('canvas'),f,i,replaying);
  });
}

function renderLive(){
  $('runs').hidden=!data.team;
  const {live:l,history:h}=data, done=l.status==='complete';
  const labels={running:'Live',starting:'Starting',complete:'Finished',recovering:'Recovering',stalled:'Stalled',
    stale:'No heartbeat',waiting:'Waiting',waiting_memory:'Low memory',stopped:'Stopped',attention:'Needs attention',retry:'Retrying',started:'Starting'};
  const warnings={
    stalled:'No trainer progress for '+l.idle+' seconds. The last observed positions are shown.',
    stale:'The supervisor heartbeat is out of date. Live readings may be stale.',
    recovering:'The supervisor is recovering the simulator. Unfinished attempts are excluded from the history.',
    retry:'The trainer is preparing a retry. Completed results are preserved.',
    attention:'The supervisor has stopped for inspection. Showing the last completed results.',
    stopped:'The trainer has stopped. Completed matches remain available.',
    complete:'This training run has finished. Select a completed batch to replay its routes.',
    waiting_memory:'Waiting for free memory to resume training.',
  };
  $('state').textContent=broken?'Disconnected':frozen?'Paused':labels[l.status]||'Waiting';
  $('state').classList.toggle('on',!broken&&!frozen&&l.status==='running');
  $('stamp').textContent=new Date(data.time*1000).toLocaleTimeString('en-GB');
  const warn=broken?'Connection lost. Showing the last snapshot while reconnecting.':frozen?'Dashboard paused. Training continues independently.':warnings[l.status];
  $('notice').hidden=!warn;$('notice').textContent=warn||'';
  $('batch').textContent=l.id||'—';
  $('mode').textContent=kinds[l.kind]||(done?'Complete':'Between batches');
  $('context').textContent=[l.pace?policyLabel(l):null,h.branch?'Physics '+h.branch.template:null,l.seed?'Seed '+l.seed:null,l.attempt?'Worker '+l.attempt:null,
    l.retries?l.retries+' retr'+(l.retries===1?'y':'ies'):null].filter(Boolean).join('   ·   ');
  $('elapsed').textContent=l.tick==null?'—':clock(l.tick);
  $('clock').value=l.tick||0;
  $('updates').textContent=h.updates;
  $('speed').textContent=l.rate?(l.rate/20).toFixed(2)+'×':'—';
  $('base').textContent=fmt(h.base);
  $('fresh').textContent=l.scoreTick==null?'Waiting for a score update':'Scores through '+clock(l.scoreTick)+' · Updated every 2 simulated seconds';
  $('health').textContent=[l.cameras?'Cameras initialized':null,l.rate?l.rate.toFixed(2)+' field steps/s':null,l.commit?dec(l.commit/1024)+' GiB commit available':null].filter(Boolean).join('   ·   ');
  const count=h.rows.filter(r=>r.kind==='train'&&r.block===h.block).length;
  $('block').textContent='Block '+h.block+'   ·   '+count+' / '+data.batches+' training batches completed';
  renderFields(liveCards,l.fields);
}
function renderRecords(){
  const rows=data.history.rows;
  const html=rows.slice().reverse().map(r=>{
    const mode=r.kind==='train'?'Train':r.kind==='control'?'Ref':'Test';
    return `<tr data-id="${r.id}"><td><button title="Replay batch ${r.id}" aria-label="Replay batch ${r.id}">${r.id}</button><small>${mode} · ${policyLabel(r)}</small></td><td class="a">${r.official}</td><td class="b">${r.random}</td><td><b>${dec(avg(r))}</b></td><td>${r.cycles}</td><td class="arrow">›</td></tr>`;
  }).join('');
  $('batchList').innerHTML=`<table><thead><tr><th>Batch</th><th>Official</th><th>Random</th><th>Mean</th><th title="Scoring unloads across both fields, including home reloads">Cycles</th><th></th></tr></thead><tbody>${html}</tbody></table>`;
  let block=null,body='';
  for(const c of data.history.comparisons){
    const scores=c.official.concat(c.random);
    if(c.block!==block){block=c.block;body+=`<tr class="group"><td colspan="5">Block ${block} · Two layouts per seed</td></tr>`}
    body+=`<tr><td><b>${c.checkpoint}</b><small>${c.version}${c.strategy?' strategy':''}</small>${c.checkpoint===data.history.base?'<span class="new">Ref</span>':''}</td><td class="a">${c.official.join(' / ')}</td><td class="b">${c.random.join(' / ')}</td><td>${c.complete?dec(sum(scores)/scores.length):'Partial'}</td><td>${pct(sum(scores),c.shots)}</td></tr>`;
  }
  $('checkpoints').innerHTML=body?`<table><thead><tr><th>Model</th><th>Official</th><th>Random</th><th>Mean</th><th>Accuracy</th></tr></thead><tbody>${body}</tbody></table>`:'No matching tests yet.';
}
function chartData(){
  const scope=$('scope').value;
  let rows=data.history.rows.filter(r=>r.kind==='train'&&(scope==='all'?r.pace.startsWith('neural_return_'):r.pace==='neural_return_v5'));
  if(scope==='current')rows=rows.filter(r=>Number(r.id)>data.history.branch.after);
  if(scope==='5')rows=rows.slice(-5);
  series=rows.map(r=>({...r,mean:avg(r)}));
  const goals=sum(rows,r=>r.official+r.random);
  const totals=[['Mean FUEL',dec(rows.length?goals/(2*rows.length):null)],['Best match',rows.length?Math.max(...rows.map(r=>Math.max(r.official,r.random))):'—'],
    ['Accuracy',pct(goals,sum(rows,r=>r.shots))],['Returns',pct(sum(rows,r=>r.returns),sum(rows,r=>r.departures))]];
  $('totals').innerHTML=totals.map(([a,b])=>`<div><span>${a}</span><strong>${b}</strong></div>`).join('');
  drawGraph();
}
function drawGraph(){
  const svg=$('graph'),w=svg.clientWidth,h=svg.clientHeight,n=series.length;
  if(!w||!h)return;
  $('tip').hidden=true;
  svg.setAttribute('viewBox',`0 0 ${w} ${h}`);
  if(!n){svg.innerHTML='<text x="15" y="40">Waiting for a completed training batch</text>';return}
  const top=Math.max(200,Math.ceil(Math.max(...series.map(r=>Math.max(r.official,r.random)))/50)*50);
  const x=i=>n===1?w/2:36+(w-56)*i/(n-1), y=v=>10+(h-36)*(1-v/top);
  let plot='';
  for(let v=0;v<=top;v+=50)plot+=`<line x1="35" y1="${y(v)}" x2="${w-18}" y2="${y(v)}" stroke="#2b3541"/><text text-anchor="end" x="26" y="${y(v)+4}">${v}</text>`;
  const step=Math.max(1,Math.ceil(n*44/(w-42)));
  series.forEach((r,i)=>{if(i===n-1||i%step===0&&n-i>step)plot+=`<text x="${x(i)}" y="${h-5}" text-anchor="middle">${r.id}</text>`});
  for(const key of ['mean','official','random']){
    if(!enabled.has(key))continue;
    const blend=key==='mean',color=colors[['official','random','mean'].indexOf(key)];
    const pts=series.map((r,i)=>x(i)+','+y(r[key])).join(' ');
    plot+=`<polyline fill="none" stroke="${color}" points="${pts}" stroke-linejoin="round" stroke-width="${blend?1.5:2.3}" ${blend?'stroke-dasharray="5 5"':''}/>`;
    series.forEach((r,i)=>{plot+=`<circle cx="${x(i)}" cy="${y(r[key])}" r="${blend?2.35:3.55}" fill="${color}" stroke="#141a22" stroke-width="1.2"/>`});
  }
  svg.innerHTML=plot+'<line id="cursor" y1="7" y2="'+(h-22)+'" stroke="#8f9dad" stroke-dasharray="3 3" visibility="hidden"/>';
  function nearest(e){return n===1?0:Math.min(n-1,Math.max(0,Math.round((e.clientX-svg.getBoundingClientRect().left-36)/(w-56)*(n-1))))}
  svg.onpointermove=e=>{
    const i=nearest(e),r=series[i],t=$('tip');
    $('cursor').setAttribute('visibility','visible');
    for(const s of ['x1','x2'])$('cursor').setAttribute(s,x(i));
    t.innerHTML=`<b>Batch ${r.id} · ${policyLabel(r)}</b><span class="a">Official <b>${r.official}</b></span><span class="b">Randomized <b>${r.random}</b></span><span>Mean <b>${dec(r.mean)}</b></span>`;
    t.hidden=false;t.style.top='6px';t.style.left=(x(i)>w/2?x(i)-t.offsetWidth-12:x(i)+12)+'px';
  };
  svg.onpointerleave=()=>{$('tip').hidden=true;$('cursor').setAttribute('visibility','hidden')};
  svg.onclick=e=>openReplay(series[nearest(e)].id);
}
function showTick(){
  if(!replay)return;
  const tick=Number($('seek').value);
  $('position').textContent=clock(tick);
  const fields=replay.fields.map(f=>{
    const seen=f.points.filter(p=>p[0]<=tick),p=seen.at(-1);
    const prev=seen.findLast(q=>Math.hypot(q[1]-p[1],q[2]-p[2])>.06)||p;
    return {pose:[p[1],p[2],Math.atan2(p[2]-prev[2],p[1]-prev[1])],
      trail:seen.map(q=>[q[1],q[2]]),load:p[3],score:p[4],phase:p[5],shots:f.shots};
  });
  renderFields(replayCards,fields,true);
}
function stopPlayback(){
  playing=false;cancelAnimationFrame(raf);$('play').textContent='Play';
}
function togglePlay(){
  if(playing)return stopPlayback();
  if(!replay)return;
  playing=true;
  $('play').textContent='Pause';
  if($('seek').valueAsNumber===1599)$('seek').value=0;
  let tick=$('seek').valueAsNumber,last=performance.now();
  function step(now){
    if(!playing)return;
    if(now-last>=48){
      tick+=(now-last)/100*parseInt($('rate').value,10);
      $('seek').value=Math.min(1599,Math.floor(tick));last=now;showTick();
      if(tick>=1599)return stopPlayback();
    }
    raf=requestAnimationFrame(step);
  }
  raf=requestAnimationFrame(step);
}
function fieldSummary(f,i){
  const s=f.shifts;
  const unit=(s?'scoring unload':'cycle')+(f.cycles===1?'':'s');
  const lines=[
    `<b>${f.cycles} ${unit}</b> · ${f.returns}/${f.loads.length} returns · ${pct(f.score,f.shots)} accuracy`,
    `At 20s <b>${f.at20}</b> · At 80s <b>${f.at80}</b> · After 80s <b>+${f.late}</b>`,
    `Departure loads <b>${f.loads.join(', ')||'None'}</b>`,
  ];
  if(s){
    lines.unshift(`<span class="${i?'b':'a'}">${layouts[i]}</span>`);
    lines.push(
      `Passes <b>${s.ferry_launches}</b> · Unique FUEL delivered <b>${s.delivered_unique}</b> · Retrieved <b>${s.recovered_unique}</b>`,
      `Unique home pickups scored <b>${s.home_scored_unique}</b> · From passes <b>${s.converted_unique}</b>`,
      `Open window · Away <b>${dec(s.away_open_s)}s</b> · Home sweep <b>${dec(s.home_open_s)}s</b>`,
      `Loaded wait with window closed <b>${dec(s.closed_wait_s)}s</b>`
    );
  }
  return '<div>'+lines.join('<br>')+'</div>';
}
let request=0;
async function openReplay(id){
  const current=++request;
  const row=data.history.rows.find(r=>r.id===id);
  $('replayTitle').textContent='Batch '+id+' · Route replay';
  $('replayInfo').textContent='Loading recorded positions…';
  $('replayFields').hidden=$('controls').hidden=true;
  $('breakdown').replaceChildren();
  $('replay').showModal();
  try{
    const r=await fetch('/api/match/'+id);
    if(!r.ok)throw Error();
    const result=await r.json();
    if(current!==request)return;
    replay=result;
    $('replayInfo').textContent=policyLabel(row)+' · '+kinds[row.kind]+' · Seed '+row.seed;
    $('replayFields').hidden=$('controls').hidden=false;
    $('seek').value=1599;
    replayCards.forEach(c=>c.querySelector('.shots').previousElementSibling.textContent='Total shots');
    $('breakdown').innerHTML=replay.fields.map(fieldSummary).join('');
    showTick();
  }catch(err){
    if(current===request)$('replayInfo').textContent='The recorded routes for this pair are unavailable.';
  }
}
if ($('liveFields')) {
$('play').onclick=togglePlay;
$('seek').oninput=()=>{stopPlayback();showTick()};
$('close').onclick=()=>$('replay').close();
$('replay').onclose=()=>{stopPlayback();request++;replay=null};
$('batchList').onclick=e=>{
  const tr=e.target.closest('[data-id]');
  if(tr)openReplay(tr.dataset.id);
};
for(const tab of ['tabHistory','tabEval'])$(tab).onclick=()=>{
  const test=tab==='tabEval';
  $('history').hidden=test;$('tests').hidden=!test;
  $('tabHistory').setAttribute('aria-pressed',!test);$('tabEval').setAttribute('aria-pressed',test);
};
$('scope').onchange=()=>{if(data)chartData()};
$('legend').onclick=e=>{
  const button=e.target.closest('button');
  if(!button)return;
  const k=button.dataset.set;
  if(enabled.has(k)&&enabled.size===1)return;
  if(enabled.has(k))enabled.delete(k);else enabled.add(k);
  button.setAttribute('aria-pressed',enabled.has(k));drawGraph();
};
window.addEventListener('resize',()=>{if(data){renderLive();drawGraph()}if(replay)showTick()});
$('freeze').onclick=()=>{
  frozen=!frozen;
  $('freeze').setAttribute('aria-pressed',frozen);
  $('freeze').setAttribute('aria-label',frozen?'Resume view':'Pause view');
  $('freeze').querySelector('span').textContent=frozen?'Resume view':'Pause view';
  $('freeze').querySelector('path').setAttribute('d',frozen?'M5 3 16 10 5 17z':'M6 4v12M14 4v12');
  $('freeze').title=frozen?'Resume dashboard updates':'Pause dashboard updates only';
  if(data)renderLive();
  if(!frozen)refresh();
};
async function refresh(){
  if(frozen||busy)return;
  busy=true;
  try{
    const result=await fetch('/api/state',{cache:'no-store',signal:AbortSignal.timeout(4000)});
    if(!result.ok)throw Error('No state');
    const next=await result.json();
    if(frozen)return;
    data=next;broken=false;renderLive();
    if(data.history.branch&&!$('scope').querySelector('[value="current"]')){
      const option=new Option('Since repairs','current');
      $('scope').prepend(option);
      $('scope').value='current';
    }
    const seq=[data.history.rows.length,data.history.updates,data.history.rows.at(-1)?.id,data.history.base].join('-');
    if(signature!==seq){renderRecords();chartData();signature=seq}
  }catch(err){
    if(frozen)return;
    broken=true;
    if(data)renderLive();
    else{$('state').textContent='Reconnecting';$('notice').hidden=false;$('notice').textContent='Waiting for the local monitor. Retrying automatically.'}
    console.error(err);
  }finally{busy=false}
}
refresh();
setInterval(()=>{if(!document.hidden)refresh()},1000);
document.addEventListener('visibilitychange',()=>{if(!document.hidden)refresh()});
}
