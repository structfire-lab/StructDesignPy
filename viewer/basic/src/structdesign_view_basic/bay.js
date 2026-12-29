'use strict';
(()=>{
const $=id=>document.getElementById(id);
const model=JSON.parse($('payload').textContent);
const nodes=new Map(Object.entries(model.nodes)), elements=new Map(Object.entries(model.members));
const held=new Map(Object.entries(model.restraints));
const dofs=['UX','UY','UZ','RX','RY','RZ'];
const colors=['#cf3035','#087647','#164ab5'];
const plot=$('plot'), mobile=matchMedia('(max-width:900px)');
const beams=[...elements].filter(([,v])=>!v.column).map(([k])=>k);
const columns=[...elements.keys()].filter(k=>!beams.includes(k));
let selection='m:'+beams[0], sheet=false, tab='m', moving=false;
const openGroups=new Set(['columns','beams','nodes']);
$('language').value=document.body.dataset.language;
$('units').value=model.unit;
const tr=(ko,en)=>$('language').value==='ko'?ko:$('language').value==='en'?en:ko+' / '+en;
const label=(id,ko,en)=>{$(id).textContent=tr(ko,en);};
const pressed=(id,v)=>$(id).setAttribute('aria-pressed',String(v));
const fmt=v=>Number(v.toPrecision(9)).toString();
const length=v=>fmt(v*($('units').value==='m'?1:1000));
const measure=v=>length(v)+' '+$('units').value;
const kind=key=>key.startsWith('m:')?'m':'n';
const item=key=>key.slice(2);
const selected=key=>selection===key;
const dofCount=[...held.values()].reduce((n,ds)=>n+ds.length,0);
const wideText=(value)=>value.length>10?value.slice(0,8)+'…':value;
function localize(){
  document.documentElement.lang=$('language').value==='en'?'en':'ko';
  label('subtitle','단일 경간 3D 골조','Single-bay 3D frame');
  label('inputOnly','입력 검토','Input review');
  label('treeTitle','모델 탐색기','Model tree');
  label('scene','3D 모델','3D model');label('sheet','표','Tables');
  label('orbit','회전','Orbit');label('pan','이동','Pan');label('fit','맞춤','Fit');
  $('view').options[0].textContent=tr('입체','Iso');
  $('view').options[4].textContent=tr('자유','Free');
  label('nodeLabel','절점명','Node IDs');label('memberLabel','부재명','Member IDs');
  label('supportLabel','지점','Supports');
  label('hexLabel','육각형','Hexagon');label('arrowLabel','방향 화살표','Arrows');
  $('supportStyle').title=tr('오른쪽 위부터 시계 방향 UX UY UZ RX RY RZ · 민트색 구속 · 흰색 자유','Clockwise from upper right UX UY UZ RX RY RZ · mint fixed · white free');
  label('axisLabel','로컬축','Local axes');
  [tr('선택','Selected'),tr('전체','All'),tr('숨김','Off')].forEach((name,i)=>{$('axes').options[i].textContent=name;});
  label('nodeTab','절점','Nodes');label('memberTab','부재','Members');
  label('supportTab','지점','Supports');label('locate','선택 항목을 3D에서 보기','Show selection in 3D');
  $('resetZoom').title=tr('배율 초기화','Reset zoom');
  $('fit').title=tr('현재 방향에서 중앙 맞춤','Center and fit at current orientation');
  $('summary').textContent=tr('절점 8 · 부재 8 · 구속 '+dofCount+'축','8 nodes · 8 members · '+dofCount+' restraints');
  $('hint').textContent=sheet?tr('행 두 번 클릭 → 3D','Double-click a row → 3D'):tr('Shift + 드래그 이동 · 휠 확대','Shift-drag to pan · Wheel to zoom');
}
function tree(){
  const folder=(id,title,keys,member=false)=>{
    const links=keys.map(k=>{
      const e=elements.get(k),key=(member?'m:':'n:')+k;
      const desc=member?e.i+' → '+e.j:id==='supports'?held.get(k).length+' DOF':'Z '+measure(nodes.get(k)[2]);
      return '<button data-key="'+key+'" aria-pressed="'+selected(key)+'"><span>'+k+'</span><small>'+desc+'</small></button>';
    }).join('');
    return '<details data-id="'+id+'" '+(openGroups.has(id)?'open':'')+'><summary>'+title+'<small>'+keys.length+'</small></summary>'+links+'</details>';
  };
  $('tree').innerHTML=folder('columns',tr('기둥','Columns'),columns,true)+folder('beams',tr('보','Beams'),beams,true)+
    folder('nodes',tr('절점','Nodes'),[...nodes.keys()])+folder('supports',tr('지점','Supports'),[...held.keys()]);
}
function picked(){
  const k=item(selection),member=kind(selection)==='m',e=elements.get(k);
  let html='<small>'+tr('선택 항목','Selection')+'</small><strong>'+k+'</strong>';
  if(member){
    html+='<p>i '+e.i+' → j '+e.j+'　·　'+measure(e.length)+'</p><p>'+tr('단면 회전','Roll')+'　'+e.roll_deg+'°</p>'+
      '<button id="matrix">'+tr('로컬축 성분','Axis components')+'</button>';
  }else{
    const ds=held.get(k)||[];
    html+='<p>XYZ　'+nodes.get(k).map(length).join(', ')+' '+$('units').value+'</p><small>'+
      (ds.length?tr('구속축','Restrained DOFs'):tr('구속 없음','Unrestrained'))+'</small><div class="dofs">'+
      dofs.map(d=>'<span class="'+(ds.includes(d)?(d.startsWith('R')?'held rot':'held'):'')+'">'+d+'</span>').join('')+'</div>';
  }
  $('selection').innerHTML=html;
  if(member)$('matrix').onclick=()=>dialog(k+' · '+tr('로컬축 성분','Axis components'),
    '<p>i '+e.i+' → j '+e.j+'　·　Roll '+e.roll_deg+'°</p><table><tr><th></th><th>X</th><th>Y</th><th>Z</th></tr>'+
    e.axes.map((row,i)=>'<tr><th>'+'xyz'[i]+'</th>'+row.map(x=>'<td>'+Number(x.toFixed(6))+'</td>').join('')+'</tr>').join('')+'</table>');
}
function table(){
  pressed('memberTab',tab==='m');pressed('nodeTab',tab==='n');pressed('supportTab',tab==='s');
  const u=' ('+$('units').value+')';
  const cols=tab==='m'?['ID',tr('유형','Type'),'i','j',tr('길이','Length')+u,'Roll (°)']:
    tab==='n'?['ID','X'+u,'Y'+u,'Z'+u,tr('구속축','Restrained DOFs')]:['ID',...dofs];
  $('columns').innerHTML='<tr>'+cols.map(t=>'<th>'+t+'</th>').join('')+'</tr>';
  const lines=[];
  function row(key,cells){
    lines.push('<tr data-key="'+key+'" class="'+(selected(key)?'active':'')+'" tabindex="0">'+cells.map(c=>'<td>'+c+'</td>').join('')+'</tr>');
  }
  if(tab==='m')for(const [k,e] of elements)row('m:'+k,[k,e.column?tr('기둥','Column'):tr('보','Beam'),e.i,e.j,length(e.length),e.roll_deg]);
  else if(tab==='n')for(const [k,v] of nodes)row('n:'+k,[k,...v.map(length),held.get(k)?.join(' ')||'—']);
  else for(const [k,ds] of held)row('n:'+k,[k,...dofs.map(d=>ds.includes(d)?tr('구속','Fixed'):'—')]);
  $('rows').innerHTML=lines.join('')||'<tr><td colspan="7">'+tr('지점 없음','No supports')+'</td></tr>';
  $('locate').disabled=!$('rows').querySelector('.active');
}
function dialog(title,content){
  $('dialogTitle').textContent=title;$('detail').innerHTML=content;
  $('popup').showModal();
}
function choose(key,keepTab=false){
  selection=key;
  const k=item(key);
  const group=kind(key)==='m'?(elements.get(k).column?'columns':'beams'):'nodes';
  openGroups.add(group);
  if(!keepTab)tab=kind(key);
  for(const d of $('tree').querySelectorAll('details'))if(d.dataset.id===group)d.open=true;
  for(const b of $('tree').querySelectorAll('button'))b.setAttribute('aria-pressed',String(selected(b.dataset.key)));
  if(sheet){
    for(const row of $('rows').rows)row.classList.toggle('active',row.dataset.key===key);
    if(!keepTab)table();
    $('locate').disabled=false;
  }
  picked();
  document.body.classList.remove('open');
  if(!sheet)draw();
}
function setSheet(value){
  sheet=value;document.body.classList.toggle('tableMode',value);
  $('sheetPane').hidden=!sheet;$('viewport').hidden=sheet;
  for(const el of document.querySelectorAll('.tools'))el.hidden=sheet;
  pressed('scene',!sheet);pressed('sheet',sheet);
  localize();
  if(sheet){tab=kind(selection);table();}else resize();
}
function refresh(){
  localize();tree();picked();
  if(sheet)table();else draw();
}
// The fit is based on the original 3D bounding sphere, independent of orientation.
const pivot=model.bounds.map(([a,b])=>(a+b)/2);
const radius=Math.hypot(...model.bounds.map(([a,b])=>(b-a)/2));
const basis=[[1,0,0],[0,1,0],[0,0,1]],rad=Math.PI/180;
const dot=(v,w)=>v.reduce((s,a,i)=>s+a*w[i],0);
const plus=(p,v,s=1)=>p.map((a,i)=>a+v[i]*s);
const middle=(p,q)=>p.map((a,i)=>(a+q[i])/2);
let width=0,height=0,azimuth=26,elevation=26,zoom=1,pan=[0,0],scale=1;
let right,up,eye;
function project(v){return [dot(v,right),-dot(v,up)];}
function screen(p){
  const v=project(plus(p,pivot,-1));
  return plus(plus([width/2,height/2],pan),v,scale);
}
function line(a,b,color,w,extra=''){
  return '<line x1="'+a[0]+'" y1="'+a[1]+'" x2="'+b[0]+'" y2="'+b[1]+'" stroke="'+color+'" stroke-width="'+w+'" '+extra+'/>';
}
function circle(p,r,fill,stroke='none',w=1.4){
  return '<circle cx="'+p[0]+'" cy="'+p[1]+'" r="'+r+'" fill="'+fill+'" stroke="'+stroke+'" stroke-width="'+w+'"/>';
}
function textAt(p,value,color,cls=''){
  return '<text x="'+p[0]+'" y="'+(p[1]+4)+'" class="'+cls+'" fill="'+color+'">'+value+'</text>';
}
function endOn(center,color,cross){
  const d=[2.3,2.3],s=[2.3,-2.3];
  return circle(center,5,'white',color)+(cross?line(plus(center,d,-1),plus(center,d),color,1.5)+line(plus(center,s,-1),plus(center,s),color,1.5):circle(center,2,color));
}
function head(tip,v,color,size=6){
  const base=plus(tip,v,-size),normal=[-v[1],v[0]];
  return [-1,1].map(sign=>line(tip,plus(base,normal,sign*size/2),color,1.7)).join('');
}
// A filled square is a physical joint. Selection never changes its fill.
function jointSquare(p,centered,selected=false,bad=false){
  const half=centered?1.7:4;
  const ring=centered?13:6.5;
  const rect=(h,style)=>'<rect x="'+(p[0]-h)+'" y="'+(p[1]-h)+'" width="'+(2*h)+'" height="'+(2*h)+'" '+style+'/>';
  const outline=bad?'#b42318':'#bf580d';
  return ((selected||bad)?rect(ring,'fill="none" stroke="'+outline+'" stroke-width="1.8" pointer-events="none"'):'')+
    rect(half,'data-node-marker="'+(centered?'support':'joint')+'" fill="#163e61" stroke="none"');
}
function supportHex(p,dofs){
  const order=['UX','UY','UZ','RX','RY','RZ'], r=11;
  const xy=i=>[r*Math.sin(i*Math.PI/3),-r*Math.cos(i*Math.PI/3)];
  const cells=order.map((d,i)=>{
    const fixed=dofs.includes(d);
    return '<path data-dof="'+d+'" data-state="'+(fixed?'fixed':'free')+'" d="M0 0L'+xy(i)+'L'+xy(i+1)+'Z" fill="'+(fixed?'#54edac':'#fff')+'" stroke="#33616c" stroke-width=".7"/>';
  });
  return '<g data-hex="support" transform="translate('+p[0]+' '+p[1]+')">'+
    '<title>'+order.map(d=>d+' '+(dofs.includes(d)?'●':'○')).join(' · ')+'</title>'+cells.join('')+
    '<path d="M'+order.map((_,i)=>xy(i)).join('L')+'Z" fill="none" stroke="#2b5c5a" stroke-width="1.1"/></g>';
}
function fixation(k,p){
  if(!$('supports').checked||!held.has(k))return '';
  if($('supportStyle').value==='hex')return '<g data-support="'+k+'">'+supportHex(p,held.get(k))+'</g>';
  let shape='';
  for(const d of held.get(k)){
    const rotation=d[0]==='R',sign=rotation?1:-1,color=rotation?'#164ab5':'#c6272c';
    const projected=project(basis['XYZ'.indexOf(d[1])]),r=Math.hypot(...projected);
    let caption;
    shape+='<g data-dof="'+d+'">';
    if(r<.12){
      shape+=endOn(plus(p,[sign*12,10]),color,true);
      caption=plus(p,[sign*25,21]);
    }else{
      const ray=projected.map(x=>sign*x/r),toward=ray.map(x=>-x);
      const near=plus(p,ray,4),tail=plus(p,ray,24);
      shape+=line(near,tail,'white',4)+line(near,tail,color,1.7,'data-shaft="'+d+'"')+head(near,toward,color);
      if(rotation)shape+=head(plus(p,ray,10),toward,color);
      caption=plus(p,ray,35);
    }
    if(selected('n:'+k))shape+=textAt(caption,d,color,'axis-text');
    shape+='</g>';
  }
  return '<g data-support="'+k+'">'+shape+'</g>';
}
function axes(p,rows,local){
  let result='';
  for(const [i,v] of rows.entries()){
    const color=local?'#ad237f':colors[i],d=project(v),r=Math.hypot(...d);
    const label=(local?'xyz':'XYZ')[i];
    const tip=plus(p,d,local?40:37);
    if(r<.12){
      result+=endOn(p,color,dot(eye,v)<0)+textAt(plus(p,[-11,13]),label,color,'axis-text');
    }else{
      const dir=d.map(x=>x/r);
      result+=line(p,tip,'white',4)+line(p,tip,color,1.9)+head(tip,dir,color)+textAt(plus(tip,dir,10),label,color,'axis-text');
    }
  }
  return result;
}
function badge(p,value,color){
  const w=18+value.length*7;
  return '<rect x="'+(p[0]-w/2)+'" y="'+(p[1]-11)+'" width="'+w+'" height="22" rx="5" fill="'+color+'"/>'+textAt(p,value,'white','badge');
}
function draw(){
  if(sheet||!width||!height)return;
  const a=azimuth*rad,b=elevation*rad,c=Math.cos(a),s=Math.sin(a);
  right=[c,s,0];up=[-s*Math.sin(b),c*Math.sin(b),Math.cos(b)];
  eye=[s*Math.cos(b),-c*Math.cos(b),Math.sin(b)];
  scale=Math.max(25,Math.min(width/2-66,height/2-55))*zoom/radius;
  const dots=new Map([...nodes].map(([k,p])=>[k,screen(p)]));
  const mid=k=>{const m=elements.get(k);return middle(dots.get(m.i),dots.get(m.j));};
  const shown=e=>Math.hypot(...plus(dots.get(e.i),dots.get(e.j),-1))>2;
  const center=[width/2+pan[0],height/2+pan[1]];
  let ground='',bars='',marks='',joints='';
  const [[x0,x1],[y0,y1],[z0]]=model.bounds;
  if(Math.abs(eye[2])>.05){
    for(let i=0;i<=8;i++){
      const x=x0+(x1-x0)*i/8,y=y0+(y1-y0)*i/8;
      ground+=line(screen([x,y0,z0]),screen([x,y1,z0]),'#d3e0eb',1);
      ground+=line(screen([x0,y,z0]),screen([x1,y,z0]),'#d3e0eb',1);
    }
  }
  const close=(p,q)=>Math.hypot(...plus(p,q,-1))<3;
  function sameEdge(k,j){
    const m=elements.get(k),n=elements.get(j);
    const p=dots.get(m.i),q=dots.get(m.j),u=dots.get(n.i),v=dots.get(n.j);
    return (close(p,u)&&close(q,v))||(close(p,v)&&close(q,u));
  }
  function groups(entries,pos,match=()=>true){
    const groups=[];
    for(const k of entries){
      const p=pos(k),g=groups.find(o=>close(p,o.p)&&match(k,o.keys[0]));
      if(g)g.keys.push(k);else groups.push({p,keys:[k]});
    }
    return groups;
  }
  const depth=k=>{const m=elements.get(k);return dot(middle(nodes.get(m.i),nodes.get(m.j)),eye);};
  const members=[...elements.keys()].filter(k=>shown(elements.get(k))).sort((a,b)=>depth(a)-depth(b));
  const visible=groups(members,mid,sameEdge);
  for(const {keys,p} of visible){
    const k=keys.find(n=>selected('m:'+n))||keys.at(-1),e=elements.get(k),first=dots.get(e.i),last=dots.get(e.j);
    const active=selected('m:'+k),color=active?'#008577':e.column?'#395f84':'#597fa1';
    const attr=keys.length>1?'data-cluster="m:'+keys.join(',')+'"':'data-pick="m:'+k+'"';
    bars+='<g '+attr+' data-member="'+k+'"><title>'+keys.join(' / ')+' · '+measure(e.length)+'</title>'+
      line(first,last,'white',11)+line(first,last,active?'#00635e':'#28496b',8)+line(first,last,color,5.6)+
      line(first,last,'#f39c48',19,'class="over" stroke-opacity="0"')+'</g>';
    const local=$('axes').value==='all'||(active&&$('axes').value==='selected');
    if(local)marks+='<g data-local="'+k+'" pointer-events="none">'+axes(p,e.axes,true)+'</g>';
    if(keys.length>1)marks+='<g '+attr+'>'+badge(plus(p,[0,local?-34:-17]),'× '+keys.length,'#845b18')+'</g>';
    else if($('members').checked||active){
      const dx=last[0]-first[0],dy=last[1]-first[1],norm=Math.hypot(dx,dy);
      const shift=Math.abs(dx)>Math.abs(dy)?[0,local?38:19]:[local?-56:-30,0];
      const options=[shift,[Math.sign(dx)*Math.min(64,Math.abs(dx)/3),32],[-48,-18],[48,-18],[-shift[0],-shift[1]]];
      const offset=options.find(v=>[...dots.values()].every(d=>Math.hypot(...plus(plus(p,v),d,-1))>35))||shift;
      if(norm>60)marks+='<g '+attr+'>'+badge(plus(p,offset),wideText(k),active?'#006b61':'#426787')+'</g>';
    }
  }
  for(const {keys,p} of groups(nodes.keys(),k=>dots.get(k))){
    if(keys.length>1){
      const active=keys.some(k=>selected('n:'+k));
      const bases=keys.filter(k=>held.has(k));
      // Never merge DOFs of distinct supports projected onto one pixel.
      const support=bases.length===1?bases[0]:bases.find(k=>selected('n:'+k));
      const showSupport=support!==undefined&&$('supports').checked;
      joints+='<g data-cluster="n:'+keys.join(',')+'"><title>'+keys.join(' / ')+'</title>'+
        (showSupport?fixation(support,p):'')+jointSquare(p,showSupport&&$('supportStyle').value==='hex',active)+badge(plus(p,[0,showSupport?-54:19]),'× '+keys.length,'#845b18')+'</g>';
      continue;
    }
    const k=keys[0],active=selected('n:'+k);
    const centered=held.has(k)&&$('supports').checked&&$('supportStyle').value==='hex';
    const labelPos=plus(p,[p[0]<center[0]?-17:17,held.has(k)&&$('supports').checked?(active?53:34):-17]);
    joints+='<g data-pick="n:'+k+'"><title>'+k+' · '+nodes.get(k).map(length).join(', ')+' '+$('units').value+'</title>'+
      fixation(k,p)+jointSquare(p,centered,active)+
      '<rect x="'+(p[0]-10)+'" y="'+(p[1]-10)+'" width="20" height="20" fill="transparent"/>'+(active||$('nodes').checked?textAt(labelPos,wideText(k),'#173b59'):'')+'</g>';
  }
  const ucs=[64,height-64];
  plot.innerHTML=ground+bars+marks+joints+'<g id="ucs" pointer-events="none">'+circle(ucs,54,'#ffffffdd')+axes(ucs,basis,false)+'</g>';
  const legend=[];
  if($('supports').checked&&held.size)legend.push('<span class="translation">→ '+tr('병진','Translation')+'</span><span class="rotation">↠ '+tr('회전','Rotation')+'</span>');
  if(marks.includes('data-local'))legend.push('<span class="local">xyz '+tr('로컬축','Local')+'</span>');
  if(kind(selection)==='m'&&!shown(elements.get(item(selection))))legend.push('<span>'+tr('시선 방향 · 회전하세요','End-on · rotate')+'</span>');
  if(joints.includes('data-cluster'))legend.push('<span>× '+tr('겹침','Overlap')+'</span>');
  $('legend').hidden=!legend.length;$('legend').innerHTML=legend.join('');
  $('resetZoom').textContent=Math.round(zoom*100)+'%';
  plot.dataset.pixelsPerMeter=String(scale);
}
function resize(){
  if(sheet)return;
  width=plot.clientWidth;height=plot.clientHeight;
  draw();
}
function magnify(value,target){
  const next=Math.max(.2,Math.min(12,value));
  pan=plus(target,plus(pan,target,-1),next/zoom);
  zoom=next;draw();
}
function mode(isPan){
  moving=isPan;
  pressed('pan',isPan);pressed('orbit',!isPan);
  plot.classList.toggle('move',isPan);
}
let drag=null;
plot.onpointerdown=e=>{
  if(drag||e.button>1)return;
  e.preventDefault();
  const hit=e.target.closest('[data-pick],[data-cluster]');
  drag={pointer:e.pointerId,x:e.clientX,y:e.clientY,pan,azimuth,elevation,
    move:moving||e.button===1||e.shiftKey,hit:hit?.dataset,started:false};
  plot.setPointerCapture(e.pointerId);
};
plot.onpointermove=e=>{
  if(!drag||drag.pointer!==e.pointerId)return;
  const dx=e.clientX-drag.x,dy=e.clientY-drag.y;
  if(!drag.started&&Math.hypot(dx,dy)<3)return;
  drag.started=true;
  plot.classList.add('dragging');
  if(drag.move)pan=plus(drag.pan,[dx,dy]);
  else{
    azimuth=drag.azimuth-dx*.42;
    elevation=Math.max(-90,Math.min(90,drag.elevation+dy*.42));
    $('view').value='free';
  }
  draw();
};
plot.onpointerup=e=>{
  if(!drag||drag.pointer!==e.pointerId)return;
  const {started,hit}=drag;
  drag=null;plot.classList.remove('dragging');
  if(started||!hit||e.button!==0)return;
  if(hit.pick)choose(hit.pick);
  else{
    const prefix=hit.cluster.slice(0,2),ids=hit.cluster.slice(2).split(',');
    const html=ids.map(k=>{
      const info=prefix==='n:'?'XYZ '+nodes.get(k).map(length).join(', ')+' '+$('units').value+'　'+(held.get(k)||[]).join(' '):
        elements.get(k).i+' → '+elements.get(k).j+'　'+measure(elements.get(k).length);
      return '<button data-key="'+prefix+k+'">'+k+'　·　'+info+'</button>';
    }).join('');
    dialog(tr('투영 중첩','Overlapping items'),html);
  }
};
plot.onlostpointercapture=plot.onpointercancel=e=>{
  if(drag?.pointer===e.pointerId){drag=null;plot.classList.remove('dragging');}
};
plot.addEventListener('wheel',e=>{
  e.preventDefault();
  if(drag)return;
  const r=plot.getBoundingClientRect();
  magnify(zoom*Math.exp(-Math.sign(e.deltaY)*.16),[e.clientX-r.left-width/2,e.clientY-r.top-height/2]);
},{passive:false});
$('view').onchange=()=>{
  [azimuth,elevation]=({iso:[26,26],XY:[0,90],XZ:[0,0],YZ:[90,0]})[$('view').value];
  draw();
};
$('orbit').onclick=()=>mode(false);
$('pan').onclick=()=>mode(true);
$('fit').onclick=()=>{pan=[0,0];zoom=1;draw();};
$('resetZoom').onclick=()=>{zoom=1;draw();};
$('in').onclick=()=>magnify(zoom*1.2,[0,0]);
$('out').onclick=()=>magnify(zoom/1.2,[0,0]);
for(const id of ['nodes','members','supports','axes','supportStyle'])$(id).onchange=()=>{$('supportStyle').disabled=!$('supports').checked;draw();};
$('units').onchange=$('language').onchange=refresh;
$('tree').addEventListener('toggle',e=>{
  if(e.target.isConnected&&e.target.dataset.id){
    if(e.target.open)openGroups.add(e.target.dataset.id);
    else openGroups.delete(e.target.dataset.id);
  }
},true);
$('fold').onclick=()=>{
  if(openGroups.size)openGroups.clear();
  else for(const id of ['columns','beams','nodes','supports'])openGroups.add(id);
  tree();
};
$('tree').onclick=e=>{
  const btn=e.target.closest('button');
  if(btn){
    choose(btn.dataset.key);
    if(sheet&&btn.closest('details').dataset.id==='supports'){tab='s';table();}
  }
};
$('menu').onclick=()=>document.body.classList.toggle(mobile.matches?'open':'collapsed');
$('workspace').addEventListener('pointerdown',()=>document.body.classList.remove('open'));
document.addEventListener('keydown',e=>{if(e.key==='Escape')document.body.classList.remove('open');});
$('scene').onclick=()=>setSheet(false);
$('sheet').onclick=()=>setSheet(true);
for(const [id,t] of Object.entries({nodeTab:'n',memberTab:'m',supportTab:'s'})){
  $(id).onclick=()=>{tab=t;table();};
}
$('rows').onclick=e=>{
  const row=e.target.closest('[data-key]');if(row)choose(row.dataset.key,true);
};
$('rows').ondblclick=e=>{if(e.target.closest('[data-key]'))setSheet(false);};
$('rows').onkeydown=e=>{if(e.key==='Enter'){choose(e.target.dataset.key,true);setSheet(false);}};
$('locate').onclick=()=>setSheet(false);
$('close').onclick=()=>$('popup').close();
$('detail').onclick=e=>{
  const btn=e.target.closest('[data-key]');
  if(btn){choose(btn.dataset.key);$('popup').close();}
};
$('help').onclick=()=>dialog(tr('입력 검토','Input review'),
  '<p>'+tr('절점과 부재를 선택하세요. 표에서 행을 두 번 누르면 3D로 돌아옵니다.','Select a node or member. Double-click a table row to return to 3D.')+'</p>'+
  '<p>'+tr('드래그로 회전하고 Shift 또는 가운데 버튼으로 이동합니다. 휠은 포인터를 기준으로 확대합니다.','Drag to orbit. Shift-drag or middle-drag to pan. Wheel zooms about the pointer.')+'</p>'+
  '<p>'+tr('입력 구속만 표시합니다. 빨강은 병진, 파랑은 회전입니다. 원 안의 ×는 시선 방향, 숫자 ×는 겹친 항목입니다.','Only supplied restraints are shown. Red means translation, blue means rotation. A circled cross marks an end-on axis. A numbered badge opens overlapping items.')+'</p>'+
  '<p>'+tr('자홍색은 부재 중앙의 로컬축입니다. x축은 i에서 j로 향하며 단면 회전은 x축 기준입니다.','Magenta axes are at midspan. Local x follows i to j. Roll is about local x.')+'</p>'+
  '<p>'+tr('해석과 설계 승인을 수행하지 않습니다.','No analysis or design approval.')+'</p><code>SHA-256　'+model.digest+'</code>');
mode(false);
setSheet(false);
refresh();
new ResizeObserver(resize).observe(plot);
})();
