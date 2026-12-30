import { AmbientLight, BackSide, BufferAttribute, BufferGeometry, Color, DirectionalLight,
  DoubleSide, Group, MathUtils, Mesh, SkinnedMesh, ShaderMaterial, MeshBasicMaterial, MeshStandardMaterial, OrthographicCamera, Quaternion,
  NotEqualStencilFunc, ReplaceStencilOp, Scene, Vector3, WebGLRenderer } from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { mergeVertices } from 'three/addons/utils/BufferGeometryUtils.js';

const $ = id => document.getElementById(id);
const canvas = document.querySelector('canvas'), figure = document.querySelector('figure');
const waiting = document.querySelector('figcaption');
const neutral = { framing:'face', mode:'color', gaze:'rest', pose:'study',
  yaw:-22, pitch:-9, roll:0, zoom:1, elbow:0, wrist:0, clear:false, isolated:false, glove:false, play:false, ink:true };
const poses = {study:[-22,-9,0],front:[0,0,0],quarter:[45,0,0],left:[-90,0,0],right:[90,0,0],
  dorsal:[-90,0,0],knuckle:[-51,24,0],palm:[84,-8,0],
  back:[180,0,0],toe:[0,4,0],top:[0,32,0],side:[-90,0,0],fold:[23,-34,0],sole:[0,-90,0]};
const lines = {
  rest:'与导出的模型一致。头部转动时视线随头，虹膜和十字都在眼球表面。',
  camera:'双眼在可动范围内朝向镜头。超出侧视范围，视线自然回正。',
  target:'移动指针，或轻触选定目标。两颗眼球一起转动，眼角与睫毛留在原处。'
};
const notes = {
  color:'彩绘贴图不受现场光照影响。关闭轮廓线，可对照模型原色。',
  pbr:'使用 GLB 原有材质与三点光，检查动态明暗和粗糙度。',
  clay:'去色检查颧面、上睑厚度和下颌转折。收起前发可查看眉弓和发根。',
  zones:'紫色是后发，绿色是鬓发，珊瑚红是前发。颜色只用来检查遮挡。',
  wire:'查看 GLB 的三角化网格。保留四边面和独立部件的源文件为 Blender 工程。'
};
const fabricNotes = {
  color:'「斜底」看前掌的弧形压影与拉伸亮纹；切到灰模可核对实际起伏。',
  clay:'灰模只保留曲面明暗，可与成稿对照，分辨布面起伏与彩绘。'
};
const handNotes = {
  color:'用手背检查指长，斜俯看弯曲和遮挡，掌心看拇指根与指蹼。',
  clay:'看指节前后的收放和指尖圆弧。取消衣袖可单独查看藏在袖内的腕部。'
};
const outfitNotes = {
  color:'扣子沿门襟弧线等距排列。双指或滚轮放大，查看褶边与扣缘。',
  clay:'检查白衬从领口到腰封的弧线，以及黑袖、白袖口和手背的衔接。'
};
const state = {...neutral};
const isFabric = () => state.framing==='feet';
const isHand = () => state.framing==='hands';
const isDetail = () => isHand() || isFabric();
const armParts = new Set(['Hands','Cuffs','Sleeves']);
const isOutfit = () => state.framing==='outfit';
const outfitCenter = new Vector3(0,1.025,0);
const garmentNames = new Set(['Torso','Collar','Jabot','Placket','Skirt','Sleeves','Cuffs','Hands']);
const bodyCenter = new Vector3(0,.832,-.068);
const radians = Math.PI/180, Z = new Vector3(0,0,1), Y = new Vector3(0,1,0), X = new Vector3(1,0,0);
const wrap = a => ((a+540)%360)-180, bound = (x,a,b)=>Math.min(b,Math.max(a,x));
const target = new Vector3(0,0,1.5);
const renderer = new WebGLRenderer({canvas,antialias:true,alpha:true,stencil:true});
renderer.setPixelRatio(Math.min(2,Math.max(1.3,devicePixelRatio)));
const world = new Scene(), joint = new Group(), camera = new OrthographicCamera(-1,1,1,-1,.01,14);
const ambient=new AmbientLight(0xfffaff,2.17);
const studio=[];
world.add(joint,ambient);
for (const [rgb,power,pos] of [[0xfff8f4,1.05,[-2,3,4]],[0xe6e8ff,.68,[3,2,1]],[0xffecf4,1.05,[1,3,-4]]]) {
  const light = new DirectionalLight(rgb,power);
  light.position.set(...pos);
  world.add(light);
  studio.push(light);
}
camera.position.z = 5;
const colors = {HairBack:0x8173b8,HairShell:0x7c6bb1,HairFront:0x55b495,HairSilk:0x71c399,Bangs:0xf28a7e};
const frontNames = new Set(['Bangs','HairFront','HairSilk']);
const meshes=[],eyes=[],arms=[],modes=new Map();
const skinOps=`
  #include <beginnormal_vertex>
  #include <skinbase_vertex>
  #include <skinnormal_vertex>
  #include <begin_vertex>
  #include <skinning_vertex>
`;
const pan={x:0,y:0},touches=new Map();
let model,pivot,headScale,foot,handBox,savedPose,ratio=1,frame=0,last=0,drag=null;

// Orthographic view: one CSS pixel in model metres. Ink is a rear-facing
// hull with normal depth testing, not an edge filter over the colour pass.
const pixel={value:0};
const omitInk=new Set(['EyeLeft','EyeRight','Lashes','HairSilk','Placket']);
// The same linear inks and sheet-unit widths as the Blender preview.
const inks={main:new Color(.016,.012,.021),skin:new Color(.094,.036,.054),
  hair:new Color(.036,.025,.048),linen:new Color(.089,.052,.083)};
const widths={Head:.53,Neck:.45,HairShell:.53,Bangs:.292,HairFront:.38,HairBack:.44,
  Hands:.27,Cuffs:.35,Legs:.25,Jabot:.34,Horns:.52,Ears:.39};
function outline(obj,head) {
  const {name,geometry}=obj;
  // Silhouette normals must agree across UV seams and split hard normals.
  // Weld only the disposable hull. Carry identical joint data at seams.
  const raw=new BufferGeometry().setAttribute('position',geometry.attributes.position);
  if(obj.isSkinnedMesh) {
    for(const key of ['skinIndex','skinWeight'])raw.setAttribute(key,geometry.attributes[key]);
  }
  raw.setIndex(geometry.index);
  const shell=mergeVertices(raw,1e-7);
  shell.computeVertexNormals();
  if(name==='Head') {
    // Fade across both orbital cups, not across the nasal ridge. Keep
    // the midline in drawing units so it also survives an exact profile.
    const {position:p,normal:n}=shell.attributes,unit=head.sphere_radius_m/205;
    const {smoothstep}=MathUtils;
    for(let i=0;i<p.count;i++) {
      const y=(head.eye_line_m-p.getY(i))/unit+75,z=(p.getZ(i)-pivot.z)/unit;
      const x=Math.abs(p.getX(i)-pivot.x)/unit;
      const keep=1-smoothstep(y,18,42)*(1-smoothstep(y,128,168))*
        smoothstep(z,48,88)*smoothstep(x,2,10);
      n.setXYZ(i,n.getX(i)*keep,n.getY(i)*keep,n.getZ(i)*keep);
    }
  }
  const tint=['Head','Neck','Ears'].includes(name)?inks.skin:colors[name]?inks.hair:
    ['Hands','Legs','Cuffs','Jabot'].includes(name)?inks.linen:inks.main;
  const ink=new ShaderMaterial({
    side:BackSide,
    uniforms:{pixel,weight:{value:(widths[name]??.49)*.002},tint:{value:tint}},
    vertexShader:`
      #include <skinning_pars_vertex>
      uniform float pixel, weight;
      void main() {
        ${skinOps}
        vec4 p = modelViewMatrix * vec4(transformed, 1.);
        vec3 n = normalMatrix * objectNormal;
        float width = clamp(weight, .42 * pixel, 1.28 * pixel);
        width *= .94 + .09 * n.x - .16 * n.y;
        p.xy += width * n.xy;
        p.z += width * min(n.z, 0.) - .000045;
        gl_Position = projectionMatrix * p;
      }`,
    fragmentShader:`
      uniform vec3 tint;
      void main() {
        gl_FragColor = vec4(tint, 1.);
        #include <colorspace_fragment>
      }`
  });
  if (!obj.isSkinnedMesh) return new Mesh(shell,ink);
  const stroke=new SkinnedMesh(shell,ink);
  stroke.bind(obj.skeleton,obj.bindMatrix);
  return stroke;
}

// The paired stockings share one continuous mesh up the calves. Keep
// complete triangles through the 71-unit ankle ring, with the original UVs.
// No part of the character above this cut participates in the sole view.
function ankleCut(geometry,cut) {
  const p=geometry.attributes.position,idx=geometry.index.array,halves=[[],[]];
  for(let i=0;i<idx.length;i+=3) {
    const a=idx[i],b=idx[i+1],c=idx[i+2];
    if(Math.max(p.getY(a),p.getY(b),p.getY(c))<=cut+1e-6)
      halves[p.getX(a)<0?0:1].push(a,b,c);
  }
  const pair=geometry.clone().setIndex(halves[0].concat(halves[1])).toNonIndexed();
  pair.clearGroups();
  pair.addGroup(0,halves[0].length,0);
  pair.addGroup(halves[0].length,halves[1].length,1);
  return pair;
}

// Keep the character's left branch (+X at bind), not screen-space right.
// Keep the actual skin attributes and rig. The wrist can turn inside the cuff.
function armHalf(geometry) {
  const p=geometry.attributes.position,idx=geometry.index.array,indices=[];
  for(let i=0;i<idx.length;i+=3)
    if(p.getX(idx[i])>0)indices.push(idx[i],idx[i+1],idx[i+2]);
  const geo=new BufferGeometry().setIndex(indices);
  for(const [name,attribute] of Object.entries(geometry.attributes))geo.setAttribute(name,attribute);
  return geo.toNonIndexed();
}

// On a curved instep, several back-facing triangles can approach the same
// silhouette. Reject ink over its own fabric but allow the nearer stocking
// to outline against the other one. Both passes still use the depth buffer.
function textileMaterials(source,ink=false) {
  return [1,2].map(ref=>{
    const mat=source.clone();
    mat.stencilWrite=true;
    mat.stencilRef=ref;
    if(ink) {
      mat.uniforms=source.uniforms;
      mat.stencilFunc=NotEqualStencilFunc;
    } else mat.stencilZPass=ReplaceStencilOp;
    return mat;
  });
}

// A wireframe-only material also shows the hidden back of the dress and
// every buried hair. Shade the actual visible triangle, using pixel-space
// barycentric edge distances; the depth buffer stays on for the whole model.
const topology = new ShaderMaterial({
  side:DoubleSide,
  vertexShader:`
    #include <skinning_pars_vertex>
    attribute vec3 triCoord;
    varying vec3 bary;
    varying vec3 eyeNormal;
    void main() {
      ${skinOps}
      bary = triCoord;
      eyeNormal = normalMatrix * objectNormal;
      gl_Position = projectionMatrix * modelViewMatrix * vec4(transformed,1.);
    }`,
  fragmentShader:`
    varying vec3 bary;
    varying vec3 eyeNormal;
    void main() {
      vec3 d = bary / max(fwidth(bary), vec3(1.e-6));
      float line = smoothstep(.22, 1.22, min(d.x, min(d.y, d.z)));
      float lit = .68 + .31 * dot(normalize(eyeNormal), normalize(vec3(-.65,.73,.8)));
      vec3 c = mix(vec3(.095,.061,.145),vec3(.83,.77,.9)*lit, .16+.84*line);
      gl_FragColor = vec4(c,1.);
      #include <colorspace_fragment>
    }`
});
function corners(geometry) {
  const copy=geometry.index ? geometry.toNonIndexed() : geometry.clone();
  const n=copy.getAttribute('position').count;
  const bary=new Uint8Array(n*3);
  for(let i=0;i<n;i++) bary[i*3+i%3]=1;
  copy.setAttribute('triCoord',new BufferAttribute(bary,3));
  return copy;
}

function finish(gltf) {
  model=gltf.scene;
  joint.add(model);
  const head=model.getObjectByName('Head');
  if (!head?.userData.cranium_origin_m || !head.userData.sphere_radius_m || !head.userData.eye_line_m)
    throw new Error('缺少头部标尺');
  pivot=new Vector3().fromArray(head.userData.cranium_origin_m);
  headScale=head.userData.sphere_radius_m/(205*57/176*.002);
  let tris=0;
  model.traverse(o=>{
    if(o.isBone) {
      const part=o.userData.name?.split('.')[0];
      if(part==='Forearm'||part==='Hand')
        arms.push({bone:o,rest:o.quaternion.clone(),key:part==='Forearm'?'elbow':'wrist'});
    }
    if(!o.isMesh) return;
    const original=o.material;
    const special=colors[o.name];
    const globe=o.name==='EyeLeft'||o.name==='EyeRight';
    if (globe) eyes.push({mesh:o,rest:o.quaternion.clone()});
    if (!original.map) throw new Error(o.name+' 缺少颜色图');
    original.map.anisotropy=Math.min(8,renderer.capabilities.getMaxAnisotropy());
    const material=color=>new MeshStandardMaterial({color,metalness:0,roughness:.86,side:DoubleSide});
    const gray = material(globe?0x938b9e:o.name==='Lashes'?0x605b67:0xd1ccd6);
    modes.set(o,{
      pbr:original,color:new MeshBasicMaterial({map:original.map,side:original.side}),
      clay:gray,zones:special?material(special):gray,
      wire:topology,baseGeo:o.geometry
    });
    meshes.push(o);
    tris+=(o.geometry.index?.count ?? o.geometry.getAttribute('position').count)/3;
  });
  if(eyes.length!==2) throw new Error('未读到两颗完整眼球');
  // Attach only after traversing the actual delivery. Helpers do not count
  // towards the source mesh or triangle totals.
  let inkTris=0;
  for(const obj of meshes) {
    if(omitInk.has(obj.name))continue;
    const s=modes.get(obj);
    s.ink=outline(obj,head.userData);
    s.inkGeo=s.ink.geometry;
    inkTris+=s.inkGeo.index.count/3;
    obj.add(s.ink);
    if(armParts.has(obj.name)) {
      s.arm={baseGeo:armHalf(s.baseGeo),inkGeo:armHalf(s.inkGeo)};
      if(obj.name==='Hands') {
        s.arm.baseGeo.computeBoundingSphere();
        handBox=s.arm.baseGeo.boundingSphere;
      }
    }
    if(obj.name==='Legs') {
      const cut=obj.userData.stocking_cut_m??.142; // v007 used the same welded ankle ring.
      s.originalInk=s.ink.material;
      s.ink.renderOrder=1;
      foot={baseGeo:ankleCut(s.baseGeo,cut),inkGeo:ankleCut(s.inkGeo,cut),
        color:textileMaterials(s.color),pen:textileMaterials(s.originalInk,true)};
      foot.baseGeo.computeBoundingSphere();
    }
  }
  if(!foot?.baseGeo.boundingSphere.radius)throw new Error('未读到袜面网格');
  $('stats').textContent=meshes.length+' 件 / '+tris.toLocaleString('zh-CN')+' 三角面';
  $('stats').title='仅计 GLB 本体；全身轮廓线另绘 '+inkTris.toLocaleString('zh-CN')+' 三角面。';
  waiting.hidden=true;
  if(location.hash==='#stocking') {
    setFraming('feet');
    setPose('fold');
  } else if(location.hash==='#hands') {
    setFraming('hands');
  } else if(location.hash==='#outfit'||location.hash==='#arms') {
    setFraming('outfit');
    setPose(location.hash==='#arms'?'right':'quarter');
  }
  refresh();
  new ResizeObserver(resize).observe(figure);
  resize();
}

function refresh(){
  const fabric=isFabric(), hand=isHand(), outfit=isOutfit(), local=isDetail()||outfit;
  // Let a raking key reveal relief in the neutral study. In PBR mode
  // restore exactly the three original lights and their ambient fill.
  const clay=state.mode==='clay';
  ambient.intensity=clay ? .86 : 2.17;
  const levels=clay?[2.25,.43,1.32]:[1.05,.68,1.05];
  studio.forEach((light,i)=>{light.intensity=levels[i];});
  $('portraitAngles').hidden=isDetail();
  $('handAngles').hidden=!hand;
  $('fabricAngles').hidden=!fabric;
  $('eyesPanel').hidden=local;
  $('hair').hidden=fabric;
  $('armsPanel').hidden=!(outfit||hand)||!arms.length;
  if(hand)$('construction').textContent='角色左手，正交近景。肘与腕分别转动，白袖口随前臂。';
  if(outfit)$('construction').textContent=state.isolated?
    '接缝随前臂，手套绕腕转。点「恢复全貌」看发束遮挡。':
    '滑动关节观察袖口与手。点「仅看衣装」移开头发。';
  $('cut').hidden=!fabric;
  $('pitch').min=fabric?-90:-36;
  $('pitch').max=fabric?60:36;
  $('ink').checked=state.ink;
  $('ink').parentElement.hidden=state.mode!=='color';
  $('mode').querySelector('[data-id=zones]').hidden=local;
  $('mode').style.setProperty('--columns',local?4:5);
  for(const k of ['pose','mode','framing','gaze']){
    for(const b of $(k).querySelectorAll('[data-id]'))b.setAttribute('aria-pressed',String(state[k]===b.dataset.id));
  }
  $('look').textContent=lines[state.gaze];
  $('notes').textContent=(hand && handNotes[state.mode]) || (fabric && fabricNotes[state.mode]) || (outfit && outfitNotes[state.mode]) || notes[state.mode];
  $('hair').setAttribute('aria-pressed',String(hand?state.glove:outfit?state.isolated:state.clear));
  $('hair').textContent=hand?(state.glove?'穿回衣袖':'隐去衣袖'):outfit?(state.isolated?'恢复全貌':'仅看衣装'):(state.clear?'恢复前发':'收起前发');
  $('play').textContent=state.play?'暂停转台':'自动转台';
  $('play').setAttribute('aria-pressed',String(state.play));
  for (const obj of meshes) {
    obj.visible=hand?(state.glove?obj.name==='Hands':armParts.has(obj.name)):
      fabric?obj.name==='Legs':
      outfit?(!state.isolated||garmentNames.has(obj.name)):!(state.clear && frontNames.has(obj.name));
    if(!obj.visible) continue;
    const surfaces=modes.get(obj);
    const geo=hand?surfaces.arm:fabric?foot:surfaces;
    obj.material=fabric && state.mode==='color' ? foot.color : surfaces[state.mode];
    obj.geometry=state.mode==='wire' ? (geo.triGeo??=corners(geo.baseGeo)) : geo.baseGeo;
    if(surfaces.ink) {
      surfaces.ink.visible=state.ink && state.mode==='color';
      surfaces.ink.geometry=geo.inkGeo;
      if(obj.name==='Legs')surfaces.ink.material=fabric?foot.pen:surfaces.originalInk;
    }
  }
  if (model) model.position.copy(hand?handBox.center:fabric?foot.baseGeo.boundingSphere.center:
    outfit?outfitCenter:state.framing==='body'?bodyCenter:pivot).negate();
  redraw();
}

function track(){
  // A painted meridian is part of the bind pose, not an instruction to
  // converge on the camera. Compose visual motion *before* that meridian.
  for(const {mesh,rest} of eyes) {
    mesh.quaternion.copy(rest);
    if(state.gaze==='rest') continue;
    const c=mesh.getWorldPosition(new Vector3());
    const n=state.gaze==='camera'?Z.clone():target.clone().sub(c).normalize();
    const parent=mesh.parent.getWorldQuaternion(new Quaternion()).invert();
    n.applyQuaternion(parent);
    const weight=bound((n.z+.05)/.47,0,1);
    const f=weight*weight*(3-2*weight);
    const turn=(s,limit)=>bound(Math.atan2(s,Math.max(n.z,1.e-6)),-limit*radians,limit*radians)*f;
    mesh.quaternion.premultiply(new Quaternion().setFromAxisAngle(Y,turn(n.x,18)))
                   .premultiply(new Quaternion().setFromAxisAngle(X,turn(-n.y,11)));
  }
}

function resize(){
  const w=canvas.clientWidth,h=canvas.clientHeight;
  if(!w||!h) return;
  renderer.setSize(w,h,false);ratio=w/h;redraw();
}

function paint(time){
  frame=0;
  if(!model) return;
  if(state.play && last) state.yaw=wrap(state.yaw+(time-last)*.018);
  last=state.play?time:0;
  for(const key of ['yaw','pitch','roll']) {
    $(key).value=Math.round(state[key]);
    $(key).nextElementSibling.value=Math.round(state[key])+'°';
  }
  for(const {bone,rest,key} of arms) {
    bone.quaternion.copy(rest).multiply(new Quaternion().setFromAxisAngle(Z,state[key]*radians));
  }
  for(const key of ['elbow','wrist']) {
    $(key).value=state[key];
    $(key).nextElementSibling.value=state[key]+'°';
  }
  $('zoom').value=state.zoom;
  $('zoom').nextElementSibling.value=Math.round(state.zoom*100)+'%';
  // Yaw first, then nod and roll. Only rotate the two complete globes
  // after this pose; no second scale is applied to the receding eye.
  joint.quaternion.setFromAxisAngle(Z,-state.roll*radians)
    .multiply(new Quaternion().setFromAxisAngle(X,state.pitch*radians))
    .multiply(new Quaternion().setFromAxisAngle(Y,state.yaw*radians));
  joint.updateMatrixWorld(true);
  let horizontal=0,vertical=0,w,h;
  if(isHand()) {
    // Use the full rest glove for a fixed scale. Do not track the fingers.
    w=h=2.72*handBox.radius;
  } else if(isFabric()) {
    // A fixed sphere keeps the same scale during rotation, even at ±90°.
    w=h=2.16*foot.baseGeo.boundingSphere.radius;
  } else {
    track();
    if(state.framing==='body') {
      w=.87+Math.abs(state.roll)*.024;
      h=1.80;
    } else if(isOutfit()) {
      const tilt=Math.abs(Math.sin(state.roll*radians));
      w=.61+.55*tilt;
      h=.744+.21*tilt;
    } else {
      const yaw=Math.sin(state.yaw*radians),pitch=Math.sin(state.pitch*radians);
      horizontal=-.085*yaw*yaw*yaw*headScale;
      vertical=(-.021+.106*pitch)*headScale;
      w=(.54+.14*yaw*yaw)*headScale;
      h=(.565+.12*Math.abs(pitch))*headScale;
    }
  }
  const scale=Math.max(h,w/ratio)/state.zoom;
  horizontal+=pan.x*scale*ratio*state.zoom;
  vertical-=pan.y*scale*state.zoom;
  pixel.value=scale/canvas.clientHeight;
  Object.assign(camera, {left:horizontal-scale*ratio/2,right:horizontal+scale*ratio/2,
    top:vertical+scale/2,bottom:vertical-scale/2});
  camera.updateProjectionMatrix();
  renderer.render(world,camera);
  if(state.play)redraw();
}

function redraw(){if(!frame)frame=requestAnimationFrame(paint);}
function manual(){
  if(!state.pose && !state.play)return redraw();
  state.pose='';state.play=false;refresh();
}
function resetView(){
  state.zoom=1;pan.x=pan.y=0;
  drag=null;touches.clear();
}
function setPose(id){
  state.pose=id;
  [state.yaw,state.pitch,state.roll]=poses[id];
  state.play=false;last=0;resetView();
}
function setFraming(id) {
  // Never carry the inspection-only bottom angle into a portrait.
  const local=id==='feet'||id==='hands';
  if(local && !isDetail()) {
    const {yaw,pitch,roll,pose}=state;
    savedPose={yaw,pitch,roll,pose};
  }
  if(local && state.framing!==id) {
    setPose(id==='hands'?'dorsal':'top');
  } else if(isDetail() && !local) {
    Object.assign(state,savedPose);
    state.play=false;last=0;
  }
  if((id==='outfit'||local) && state.mode==='zones')state.mode='color';
  state.framing=id;resetView();
}
const clampPitch=a=>bound(a,Number($('pitch').min),Number($('pitch').max));
for(const k of ['framing','gaze','pose','mode']) {
  $(k).addEventListener('click',ev=>{
    const b=ev.target.closest('[data-id]');if(!b)return;
    if(k==='framing')setFraming(b.dataset.id);
    else if(k==='pose')setPose(b.dataset.id);
    else state[k]=b.dataset.id;
    refresh();
  });
}
for(const k of ['yaw','pitch','roll']) $(k).oninput=()=>{state[k]=Number($(k).value);manual();};
for(const key of ['elbow','wrist']) $(key).oninput=()=>{state[key]=Number($(key).value);redraw();};
$('relax').onclick=()=>{state.elbow=state.wrist=0;redraw();};
$('zoom').oninput=()=>zoomTo(Number($('zoom').value));
$('ink').onchange=()=>{state.ink=$('ink').checked;refresh();};
$('play').onclick=()=>{state.play=!state.play;state.pose='';last=0;refresh();};
document.addEventListener('visibilitychange',()=>{last=0;});
$('hair').onclick=()=>{const key=isHand()?'glove':isOutfit()?'isolated':'clear';state[key]=!state[key];refresh();};
$('reset').onclick=()=>{resetView();Object.assign(state,neutral);target.set(0,0,1.5);refresh();};
canvas.ondblclick=()=>$('reset').click();
// Pan is a fraction of the unzoomed frame in DOM coordinates. At 1x or
// smaller the view re-centres, so dragging cannot lose the entire model.
function panTo(x,y) {
  const edge=Math.max(0,.5-.5/state.zoom);
  pan.x=bound(x,-edge,edge);pan.y=bound(y,-edge,edge);
  redraw();
}
function zoomTo(value,anchor,dx=0,dy=0) {
  const previous=state.zoom;
  state.zoom=bound(value,.69,3.5);
  if(!anchor)return panTo(pan.x,pan.y);
  // Keep the model point under the wheel or the moving pinch midpoint.
  const box=canvas.getBoundingClientRect();
  const k=1/Math.max(1,previous)-1/state.zoom;
  panTo(pan.x+((anchor.clientX-box.left)/box.width-.5)*k-dx/(box.width*state.zoom),
        pan.y+((anchor.clientY-box.top)/box.height-.5)*k-dy/(box.height*state.zoom));
}
function pinch(){
  const [a,b]=touches.values();
  return {clientX:(a.clientX+b.clientX)/2,clientY:(a.clientY+b.clientY)/2,
    span:Math.max(1,Math.hypot(a.clientX-b.clientX,a.clientY-b.clientY))};
}
canvas.addEventListener('wheel',e=>{
  e.preventDefault();zoomTo(state.zoom*Math.exp(-e.deltaY*.0013),e);
},{passive:false});
function aimAt(e){
  const box=canvas.getBoundingClientRect();
  target.set(((e.clientX-box.x)/box.width-.5)*1.5, (.5-(e.clientY-box.y)/box.height)*1.26,1.50);
  redraw();
}
canvas.onpointerdown=e=>{
  if(e.pointerType==='touch' && touches.size===1) {
    canvas.setPointerCapture(e.pointerId);
    touches.set(e.pointerId,e);
    drag=null;
    return;
  }
  if(drag || touches.size)return;
  if(e.pointerType==='touch')touches.set(e.pointerId,e);
  const startPan=e.shiftKey && state.zoom>1?{...pan}:null;
  if(!startPan && !isDetail() && !isOutfit() && state.gaze==='target')aimAt(e);
  canvas.setPointerCapture(e.pointerId);
  drag={id:e.pointerId,x:e.clientX,y:e.clientY,yaw:state.yaw,pitch:state.pitch,startPan};
};
canvas.onpointermove=e=>{
  if(touches.has(e.pointerId)) {
    const prev=touches.size===2?pinch():null;
    touches.set(e.pointerId,e);
    if(prev) {
      const next=pinch();
      zoomTo(state.zoom*next.span/prev.span,prev,next.clientX-prev.clientX,next.clientY-prev.clientY);
      return;
    }
    if(!drag)return; // Wait for both fingers to lift before starting a new turn.
  }
  if(!drag){if(!isDetail() && !isOutfit() && state.gaze==='target')aimAt(e);return;}
  if(e.pointerId!==drag.id)return;
  const dx=e.clientX-drag.x,dy=e.clientY-drag.y;
  if(!drag.moved && Math.hypot(dx,dy)<3)return;
  drag.moved=true;
  if(drag.startPan)return panTo(drag.startPan.x-dx/(canvas.clientWidth*state.zoom),
    drag.startPan.y-dy/(canvas.clientHeight*state.zoom));
  state.yaw=wrap(drag.yaw+185*dx/canvas.clientWidth);
  state.pitch=clampPitch(drag.pitch+(isFabric()?170:105)*dy/canvas.clientHeight);
  manual();
};
canvas.onlostpointercapture=e=>{
  touches.delete(e.pointerId);
  if(drag?.id===e.pointerId)drag=null;
};
canvas.onkeydown=e=>{
  if(!['ArrowLeft','ArrowRight','ArrowUp','ArrowDown','Home'].includes(e.key))return;
  e.preventDefault();
  if(e.key==='Home')return $('reset').click();
  state.yaw=wrap(state.yaw+(e.key==='ArrowLeft'?-3:e.key==='ArrowRight'?3:0));
  state.pitch=clampPitch(state.pitch+(e.key==='ArrowUp'?-3:e.key==='ArrowDown'?3:0));manual();
};

function unpack(){
  const source=$('model'),data=atob(source.textContent);
  source.remove();
  // Avoid materialising an array of boxed characters for the whole GLB.
  const bytes=new Uint8Array(data.length);
  for(let i=0;i<data.length;i++)bytes[i]=data.charCodeAt(i);
  return bytes.buffer;
}
new GLTFLoader().parseAsync(unpack(),'').then(finish).catch(err=>{
  waiting.hidden=false;waiting.textContent='模型读取失败：'+err.message;console.error(err);
});
