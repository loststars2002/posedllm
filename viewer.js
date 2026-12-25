// Embedded browsers may disable WebGL. Rasterize the same indexed mesh on the CPU.
const unpackPose=value=>Uint8Array.from(atob(value),c=>c.charCodeAt(0));
let poseAlbedo;
function readPoseTexture(){
  if(!poseAlbedo)poseAlbedo=new Promise(resolve=>{
    const img=new Image();
    img.onload=()=>{
      const tile=document.createElement('canvas');
      tile.width=tile.height=1024;
      const ctx=tile.getContext('2d');
      ctx.drawImage(img,0,0,1024,1024);
      resolve(ctx.getImageData(0,0,1024,1024).data);
    };
    img.src=meshes.texture;
  });
  return poseAlbedo;
}
function createSoftwarePanel(canvas){
  const ctx=canvas.getContext('2d');
  const map=new Uint16Array(unpackPose(meshes.mapping).buffer);
  const uv=new Float32Array(unpackPose(meshes.uv).buffer);
  const faces=new Uint16Array(unpackPose(meshes.faces).buffer);
  const points=new Float32Array(map.length*3);
  const geom=new THREE.BufferGeometry();
  geom.setAttribute('position',new THREE.BufferAttribute(points,3));
  geom.setIndex(new THREE.BufferAttribute(faces,1));
  const light=new Float32Array(map.length);
  const projected=new Float32Array(points.length);
  const rotation=new THREE.Matrix4();
  const size=480;
  canvas.width=canvas.height=size;
  const pixels=ctx.createImageData(size,size);
  const depth=new Float32Array(size*size);
  let texture,pose,x,y,zoom,frame;
  readPoseTexture().then(data=>{texture=data;schedule()});
  function schedule(){
    if(!frame)frame=requestAnimationFrame(draw);
  }
  function draw(){
    frame=0;
    if(!pose || canvas.hidden || !texture)return;
    const [cx,cy,scale]=pose.camera;
    const focal=meshes.camera[2];
    const M=rotation.makeRotationFromEuler(new THREE.Euler(x,y,0,'XYZ')).elements;
    const normals=geom.attributes.normal.array;
    const p=projected;
    for(let i=0;i<map.length;i++){
      const j=3*i, a=points[j],b=points[j+1],c=points[j+2];
      const z=M[2]*a+M[6]*b+M[10]*c;
      const s=zoom*focal/(focal/scale-z);
      p[j]=(cx+s*(M[0]*a+M[4]*b+M[8]*c))*size/384;
      p[j+1]=(cy-s*(M[1]*a+M[5]*b+M[9]*c))*size/384;
      p[j+2]=z;
      const nx=normals[j],ny=normals[j+1],nz=normals[j+2];
      const X=M[0]*nx+M[4]*ny+M[8]*nz,Y=M[1]*nx+M[5]*ny+M[9]*nz,Z=M[2]*nx+M[6]*ny+M[10]*nz;
      light[i]=.51+.52*Math.max(0,.46*X+.77*Y+.43*Z)+.3*Math.max(0,-.6*X+.4*Y-.7*Z);
    }
    depth.fill(-Infinity);
    const rgba=pixels.data;
    rgba.fill(0);
    for(let t=0;t<faces.length;t+=3){
      const a=faces[t],b=faces[t+1],c=faces[t+2];
      const ax=p[3*a],ay=p[3*a+1],bx=p[3*b],by=p[3*b+1],cx=p[3*c],cy=p[3*c+1];
      const det=(by-cy)*(ax-cx)+(cx-bx)*(ay-cy);
      if(det>=-1e-6)continue;
      const left=Math.max(0,Math.floor(Math.min(ax,bx,cx))),right=Math.min(size-1,Math.ceil(Math.max(ax,bx,cx)));
      const top=Math.max(0,Math.floor(Math.min(ay,by,cy))),bottom=Math.min(size-1,Math.ceil(Math.max(ay,by,cy)));
      for(let row=top;row<=bottom;row++)for(let col=left;col<=right;col++){
        const u=((by-cy)*(col-cx)+(cx-bx)*(row-cy))/det;
        const v=((cy-ay)*(col-cx)+(ax-cx)*(row-cy))/det;
        const w=1-u-v;
        if(Math.min(u,v,w)<-1e-5)continue;
        const i=row*size+col,z=u*p[3*a+2]+v*p[3*b+2]+w*p[3*c+2];
        if(z<=depth[i])continue;
        depth[i]=z;
        const tx=Math.round(1023*(u*uv[2*a]+v*uv[2*b]+w*uv[2*c]));
        const ty=Math.round(1023*(1-u*uv[2*a+1]-v*uv[2*b+1]-w*uv[2*c+1]));
        const index=(ty*1024+tx)*4,L=u*light[a]+v*light[b]+w*light[c];
        for(let k=0;k<3;k++)rgba[i*4+k]=texture[index+k]*L;
        rgba[i*4+3]=255;
      }
    }
    ctx.putImageData(pixels,0,0);
  }
  return {
    show(value){
      pose=value;
      const verts=new Int16Array(unpackPose(value.vertices).buffer);
      for(let i=0;i<map.length;i++)for(let j=0;j<3;j++)points[3*i+j]=verts[map[i]*3+j]/10000;
      geom.computeVertexNormals();
    },
    render(pitch,yaw,magnification){x=pitch;y=yaw;zoom=magnification;schedule()}
  };
}

// Share a single GPU context and both texture maps across every comparison.
let gpu;
function createRenderer(){
  const canvas=document.createElement('canvas');
  const context=canvas.getContext('webgl2',{alpha:true,antialias:true});
  if(!context)throw new Error('WebGL 2 unavailable');
  const renderer=new THREE.WebGLRenderer({canvas,context,alpha:true,antialias:true});
  const listeners=[];
  const redraw=()=>listeners.forEach(draw=>draw());
  const texture=new THREE.TextureLoader().load(meshes.texture,redraw);
  texture.colorSpace=THREE.SRGBColorSpace;
  const normalMap=new THREE.TextureLoader().load(meshes.normalMap,redraw);
  return {renderer,texture,normalMap,listeners};
}
function createPosePanel(canvas){
  if(gpu===undefined){
    try{gpu=createRenderer()}catch{gpu=null}
  }
  if(!gpu)return createSoftwarePanel(canvas);
  const {renderer,texture,normalMap,listeners}=gpu;
  const ctx=canvas.getContext('2d');
  const scene=new THREE.Scene();
  const camera=new THREE.PerspectiveCamera(60,1,.1,12);
  const [pitch,yaw,focal]=meshes.camera;
  const key=new THREE.DirectionalLight(0xffffff,2.35);
  key.position.set(3,5,2.8);
  const rim=new THREE.DirectionalLight(0xccffef,1.4);
  rim.position.set(-3,2,-4);
  scene.add(new THREE.HemisphereLight(0xffffff,0xc5d6e2,.68),key,rim);

  const decode=unpackPose;
  const mapping=new Uint16Array(decode(meshes.mapping).buffer);
  const geometry=new THREE.BufferGeometry();
  const positions=new THREE.BufferAttribute(new Float32Array(mapping.length*3),3);
  geometry.setAttribute('position',positions);
  geometry.setAttribute('uv',new THREE.BufferAttribute(new Float32Array(decode(meshes.uv).buffer),2));
  geometry.setIndex(new THREE.BufferAttribute(new Uint16Array(decode(meshes.faces).buffer),1));
  const material=new THREE.MeshStandardMaterial({
    map:texture,normalMap,normalScale:new THREE.Vector2(.8,.8),roughness:.82
  });
  const body=new THREE.Mesh(geometry,material);
  scene.add(body);
  function draw(){
    if(!camera.position.z || canvas.hidden || !canvas.clientWidth)return;
    const size=Math.min(768,Math.round(canvas.clientWidth*Math.min(2,devicePixelRatio)));
    if(canvas.width!==size || canvas.height!==size)canvas.width=canvas.height=size;
    if(renderer.domElement.width!==size)renderer.setSize(size,size,false);
    renderer.render(scene,camera);
    ctx.clearRect(0,0,size,size);
    ctx.drawImage(renderer.domElement,0,0);
  }
  listeners.push(draw);
  function show(pose){
    const vertices=new Int16Array(decode(pose.vertices).buffer);
    mapping.forEach((vertex,i)=>{
      const start=3*vertex;
      positions.setXYZ(i,vertices[start]/10000,vertices[start+1]/10000,vertices[start+2]/10000);
    });
    positions.needsUpdate=true;
    geometry.computeVertexNormals();
    geometry.computeBoundingSphere();
    // Project onto the original 384 px panel, with the pelvis as the orbit center.
    const [cx,cy,scale]=pose.camera;
    camera.position.z=focal/scale;
    camera.fov=2*Math.atan(192/focal)*180/Math.PI;
    camera.setViewOffset(384,384,192-cx,192-cy,384,384);
  }
  new ResizeObserver(draw).observe(canvas);
  return {show,render(x,y,zoom){
    body.rotation.set(x,y,0,'XYZ');
    camera.zoom=zoom;
    camera.updateProjectionMatrix();
    draw();
  }};
}

function createPoseViewer(host){
  const canvases=[...host.querySelectorAll('canvas')];
  const panels=canvases.map(createPosePanel);
  let x,y,zoom;
  function draw(){panels.forEach(panel=>panel.render(x,y,zoom))}
  function reset(){[x,y]=meshes.camera;zoom=1;draw()}
  function rotate(dx,dy){
    y+=dx;
    x=THREE.MathUtils.clamp(x+dy,-1.35,1.35);
    draw();
  }
  for(const canvas of canvases){
    let pointer;
    canvas.onpointerdown=e=>{
      canvas.setPointerCapture(e.pointerId);
      pointer=[e.clientX,e.clientY];
    };
    canvas.onpointermove=e=>{
      if(!pointer || !canvas.hasPointerCapture(e.pointerId))return;
      rotate((e.clientX-pointer[0])*.014,(e.clientY-pointer[1])*.009);
      pointer=[e.clientX,e.clientY];
    };
    canvas.onlostpointercapture=()=>pointer=null;
    canvas.onkeydown=e=>{
      const delta={ArrowLeft:[-.15,0],ArrowRight:[.15,0],ArrowUp:[0,-.1],ArrowDown:[0,.1]}[e.key];
      if(delta){e.preventDefault();rotate(...delta)}
    };
  }
  host.querySelector('.turn').onclick=()=>rotate(Math.PI/2,0);
  host.querySelector('.reset').onclick=reset;
  for(const button of host.querySelectorAll('[data-zoom]')){
    button.onclick=()=>{
      zoom=THREE.MathUtils.clamp(zoom*Number(button.dataset.zoom),.8,2);
      draw();
    };
  }
  reset();
  return {reset,draw,show(side,pose){
    panels[side].show(pose);
    panels[side].render(x,y,zoom);
  }};
}
