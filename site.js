const select = selector => document.querySelector(selector);
const mint = '#6ce8c4';
const logo = select('.brand canvas').getContext('2d');
logo.strokeStyle = logo.fillStyle = mint;
logo.lineWidth = 4;
const joints = [[35,9],[35,24],[11,19],[35,24],[59,12],[35,24],[31,43],[14,62],[31,43],[54,59]];
logo.beginPath();
for (const point of joints) logo.lineTo(...point);
logo.stroke();
for (const point of joints) {
  logo.beginPath();
  logo.arc(...point,5,0,Math.PI*2);
  logo.fill();
}

// Draw the gallery floor in perspective, with a soft fade at the edges.
const field = select('#field').getContext('2d');
field.scale(2,2);
const fade = field.createRadialGradient(320,403,35,320,403,315);
fade.addColorStop(0,'#68ebc75e');
fade.addColorStop(1,'#68ebc700');
field.strokeStyle = fade;
field.lineWidth = .7;
field.beginPath();
for (let x=-1100;x<1800;x+=80) {
  field.moveTo(320+(x-320)*.15,305);
  field.lineTo(x,482);
}
for(let i=0;i<12;i++){
  const y=305+i*i*1.4;
  field.moveTo(0,y);
  field.lineTo(640,y);
}
field.stroke();
for(const [x,y,r] of [[134,411,77],[320,429,103],[506,411,77]]){
  field.beginPath();
  field.ellipse(x,y,r,r*.18,0,0,Math.PI*2);
  field.strokeStyle=x===320?'#6ce8c4aa':'#6ce8c455';
  field.fillStyle='#4fdfbd0e';
  field.fill();
  field.stroke();
}
for(let i=0;i<1500;i++){
  const x=Math.random()*640;
  const y=Math.random()*425;
  const density=Math.max(0,1-Math.hypot((x-320)/320,(y-245)/240));
  field.globalAlpha=density*Math.random()*.85;
  field.fillStyle=mint;
  field.fillRect(x,y,1.6,1.6);
}

const poses=[23,25,29,31,21];
let active=0;
function showPose(step){
  active=(active+step+poses.length)%poses.length;
  const images=[-1,0,1].map(offset=>{
    const image=new Image();
    image.src='assets/teaser_posedllm'+poses.at((active+offset)%poses.length)+'.png';
    image.alt='';
    return image;
  });
  select('.poses').replaceChildren(...images);
  select('output').textContent='0'+(active+1)+' / 05';
}
showPose(0);
select('.controls button').onclick=()=>showPose(-1);
select('.controls button:last-child').onclick=()=>showPose(1);

const methods=['ChatPose','PoseLLaVA','UniPose','PoseDLLM'];
const datasets={
  'PoseFix · SMPL':[[142.8,105.1,4,19,28],[71.7,52.1,37,56,63],[161.6,97.7,27,52,65],[53.4,39.3,89,97,98]],
  'PoseFix · Image':[[180.5,100.7,3,21,31],[88.8,63.2,14,43,52],[109.6,70,32,61,72],[86.1,62.8,64,82,87]],
  'Posepart · SMPL':[[144.3,107.2,7,23,34],[61.6,42.3,31,56,64],[172.5,95.2,25,46,54],[53.9,37.2,43,67,76]],
  'Posepart · Image':[[181.7,107.3,3,15,28],[189.4,112.1,12,41,60],[110.4,67,34,70,76],[106.1,79.1,36,61,72]],
  'PoseScript':[[214.3,145.1,9,20,24],[237.1,139.9,8,14,22],[169.7,111,11,23,30],[148.4,93.2,28,44,49],[101.3,66.4,48,62,72]]
};
// Full-model results share a single source with the task tables below.
const editStudies=[
  {key:'PoseFix · SMPL',title:'Pose adjustment',coarse:[70.5,76]},
  {key:'Posepart · SMPL',title:'Part editing',coarse:[61.0,38]}
];
for(const {key,title,coarse} of editStudies){
  const scores=datasets[key];
  const rows=scores.map(([mm,,rank],i)=>[methods[i],mm,rank]);
  rows.splice(3,0,['PoseDLLM · coarse',...coarse]);
  const board=document.createElement('div');
  board.className='scoreboard';
  board.innerHTML=`<div class="eyebrow">${key}</div><h3>${title}</h3>
    <div class="measure"><span>Model</span><span>MPJPE ↓</span><span>R@1 ↑</span></div>`;
  for(const [name,mm,rank] of rows){
    const line=document.createElement('div');
    line.className='measure';
    line.innerHTML=`<span>${name}</span>
      <span><b style="width:${100*mm/180}%"></b>${mm.toFixed(1)}</span>
      <span><b style="width:${rank}%"></b>${rank}%</span>`;
    board.append(line);
  }
  select('#editing-charts').append(board);


}

for(const [dataset,rows] of Object.entries(datasets)){
  const names=rows.length===5?['PoseScript',...methods]:methods;
  const block=document.createElement('div');
  block.className='scroll';
  block.innerHTML=`<table><caption>${dataset}</caption><thead><tr><th>Method</th><th>MPJPE ↓</th><th>PA-MPJPE ↓</th><th>R@1 ↑</th><th>R@5 ↑</th><th>R@10 ↑</th></tr></thead><tbody></tbody></table>`;
  select(dataset==='PoseScript'?'#generation-results':'#editing-results').append(block);
  const table=block.querySelector('tbody');
  rows.forEach((scores,index)=>{
    const row=table.insertRow();
    row.insertCell().textContent=names[index];
    scores.forEach((score,column)=>{
      const cell=row.insertCell();
      const lower=column<2;
      const best=lower?Math.min:Math.max;
      if(score===best(...rows.map(values=>values[column]))) cell.style.fontWeight=750;
      cell.textContent=lower?score.toFixed(1):score+'%';
    });
  });
}

const dialog=select('dialog');
const preview=select('dialog img');
const scale=select('#scale');
for(const button of document.querySelectorAll('.zoom')){
  button.onclick=()=>{
    preview.src=button.firstChild.src||button.firstChild.dataset.src;
    preview.alt=button.firstChild.alt;
    preview.classList.remove('large');
    scale.textContent='Zoom in';
    dialog.showModal();
    preview.parentElement.scrollTo(0,0);
  };
}
scale.onclick=()=>scale.textContent=preview.classList.toggle('large')?'Fit figure':'Zoom in';
dialog.onclick=event=>{
  if(event.target===dialog) dialog.close();
};
const links=document.querySelectorAll('nav a');
function updateNavigation(){
  for(const link of links){
    const bounds=select(link.hash).getBoundingClientRect();
    link.classList.toggle('current',bounds.top<=120 && bounds.bottom>120);
  }
}
window.addEventListener('scroll',updateNavigation,{passive:true});
updateNavigation();

// Keep the initial page independent of the 3D viewer and full-resolution diagram.
function nearSection(element,load,margin=280){
  if(!window.IntersectionObserver){load();return}
  const observer=new IntersectionObserver(entries=>{
    if(!entries.some(entry=>entry.isIntersecting))return;
    observer.disconnect();
    load();
  },{rootMargin:margin+'px 0px'});
  observer.observe(element);
}
for(const group of document.querySelectorAll('.failure .models,.architecture')){
  nearSection(group,()=>{
    for(const image of group.querySelectorAll('img[data-src]')){
      image.loading='eager';
      image.src=image.dataset.src;
    }
  },group.matches(".architecture") ? 0 : 120);
}
function showOriginal(host){
  host.classList.add('fallback');
  host.querySelector('.orbit').hidden=true;
  host.querySelector('.view-label').textContent='Original images';
  host.querySelector('.status').hidden=true;
  for(const img of host.querySelectorAll('img[data-fallback]')){
    img.src=img.dataset.fallback;
    img.hidden=false;
  }
  for(const canvas of host.querySelectorAll('canvas'))canvas.hidden=true;
}
let started=false;
function startViewer(){
  if(started)return;
  started=true;
  for(const file of ['three.min','poses','viewer','gallery']){
    const script=document.createElement('script');
    script.async=false;
    script.src=file+'.js?v=5';
    script.onerror=()=>document.querySelectorAll('.demo').forEach(showOriginal);
    document.head.append(script);
  }
}
for(const demo of document.querySelectorAll('.demo'))nearSection(demo.querySelector(".models"),startViewer,120);

const estimation=[
  ['ChatPose',177.8,55.7],['PoseLLaVA',71.7,51.2],['UniPose',69.2,41.8],
  ['SPIN',60.2,41.7],['HMR2.0',52.1,41.0],['PoseDLLM',52.7,37.2]
];
document.querySelectorAll('.bars').forEach((chart,i)=>{
  const column=i+1;
  const max=Math.max(...estimation.map(row=>row[column]));
  chart.innerHTML=estimation.map(row=>
    `<div><span>${row[0]}</span><div class="track"><div style="width:${100*row[column]/max}%"></div></div><b>${row[column].toFixed(1)} mm</b></div>`
  ).join('');
});

// Keep older links to the interactive examples and results usable.
const legacySections={'#examples':'generation','#comparisons':'generation','#benchmarks':'generation-results','#limits':'generation-failure'};
function followLegacySection(){
  const target=legacySections[location.hash];
  if(target)document.getElementById(target).scrollIntoView();
}
window.addEventListener('hashchange',followLegacySection);
followLegacySection();

const video=select('.film-player video');
const cover=select('#play-film');
const chapters=select('.chapters');
video.tabIndex=-1;
cover.hidden=false;
chapters.hidden=false;
function playFilm(start){
  if(start!==undefined)video.currentTime=start;
  cover.hidden=true;
  video.tabIndex=0;
  video.focus({preventScroll:true});
  video.play().catch(()=>{}); // Keep native controls available if another tap is required.
}
cover.onclick=()=>playFilm();
select('#watch').addEventListener('click',event=>{
  if(event.ctrlKey || event.metaKey || event.shiftKey || event.altKey)return;
  playFilm();
});
for(const chapter of chapters.querySelectorAll('button')){
  chapter.onclick=()=>{
    playFilm(Number(chapter.dataset.start));
    video.scrollIntoView({block:'nearest'});
  };
}
