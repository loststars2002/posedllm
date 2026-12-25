async function mountComparison(host){
  const {id}=host.dataset;
  const status=host.querySelector('.status');
  const models=[...host.querySelectorAll('.model')];
  const restore=host.querySelector('.restore');
  if(host.classList.contains('fallback'))return;
  let viewer;
  function focus(selected){
    for(const model of models){
      model.hidden=!!selected && model!==selected && !model.classList.contains('ours');
    }
    restore.hidden=!selected;
    host.classList.toggle('focused',!!selected);
    viewer?.draw();
  }
  restore.onclick=()=>focus(null);
  for(const model of models){
    const caption=model.querySelector('figcaption');
    if(model.classList.contains('ours'))continue;
    const button=document.createElement('button');
    button.textContent=caption.textContent;
    button.title='Compare '+button.textContent+' with PoseDLLM';
    button.onclick=()=>focus(restore.hidden?model:null);
    caption.replaceChildren(button);
  }

  try{
    if(!meshes.cases[id]){
      const response=await fetch('assets/'+id+'.json');
      if(!response.ok)throw new Error(response.status);
      meshes.cases[id]=await response.json();
    }
    viewer=createPoseViewer(host);
    models.forEach((model,i)=>{
      const name=model.querySelector('figcaption').textContent;
      viewer.show(i,meshes.cases[id][name]);
    });
    for(const model of models)model.querySelector('canvas').hidden=false;
    viewer.draw();
    status.hidden=true;
  }catch(error){
    console.error(error);
    showOriginal(host);
  }
}
for(const demo of document.querySelectorAll('.demo')){
  nearSection(demo,()=>mountComparison(demo),150);
}
