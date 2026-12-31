// Offline player for the exported clips. Never bake the inspection pose back into the model.
import { AlwaysStencilFunc, AmbientLight, AnimationMixer, BackSide, Box3, BufferAttribute, BufferGeometry, Color,
  DirectionalLight, DoubleSide, Group, MathUtils, Mesh, MeshBasicMaterial,
  MeshStandardMaterial, NotEqualStencilFunc, OrthographicCamera, Points, Quaternion, Ray, ReplaceStencilOp, Scene, ShaderMaterial,
  SkinnedMesh, Vector3, WebGLRenderer } from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { mergeVertices } from 'three/addons/utils/BufferGeometryUtils.js';
import { LineSegments2 } from 'three/addons/lines/LineSegments2.js';
import { LineSegmentsGeometry } from 'three/addons/lines/LineSegmentsGeometry.js';
import { LineMaterial } from 'three/addons/lines/LineMaterial.js';

const $=id=>document.getElementById(id), canvas=document.querySelector('canvas');
const waiting=document.querySelector('figcaption');
const fps=30, endFrame=120, sides=['L','R'], poses={front:0,quarter:45,left:-90,right:90,back:180};
const sequence=['Idle','Wave','Peace','Step'];
const locomotion={walk:'Walk',run:'Run',turn:'Turn'};
const neutral={clip:'Idle',frame:0,play:true,framing:'body',side:'L',pose:'front',
  yaw:0,pitch:4,zoom:1,gaze:'rest',mode:'color',ink:true,bones:false,fabric:true,hair:true,
  chain:false,precision:'linked',digit:'Index',inspection:''};
const state={...neutral};
// Stills are real GLB takes, but never travel or participate in the seven-take loop.
const cels=new Map(), still=()=>cels.has(state.clip);
// Camera targets are XYZ on the same 2 mm standing ruler as the garment
// plate. Only these shortcuts set a pose; the framing tabs keep playback.
const windows={
  neck:[0,-22,694,159,121],skirt:[0,0,410,360,397],feet:[0,-21,44,141,120],
  hair:[0,12,537,620,720],
  torso:[0,-15,602,229,211],waist:[0,-20,566,153,135],drape:[0,0,312,327,220],
  jaw:[0,-23,693,155,110],hem:[10.24,0,239.71,384,384*179/321],
  pair:[0,-13,38,100,100],toe:[0,-13,20,100,100],push:[0,-24,45,157,126]
};
// Framing, take, local index, yaw, pitch, optional field and arm.
const inspects={
  jaw:['neck','Idle',0,0,0,'jaw'],profile:['neck','Idle',0,-32,-15,'jaw'],
  bodice:['torso','Idle',0,-24,0],waist:['torso','Idle',0,63,3,'waist'],
  lift:['torso','Idle',0,18,-24],
  fall:['skirt','Idle',0,0,0],hem:['skirt','Idle',40,2.1,-36,'hem'],
  stride:['skirt','Step',56,48,0],
  pair:['feet','Idle',0,0,0,'pair'],toe:['feet','Idle',0,0,51,'toe'],
  push:['feet','Step',56,65,4,'push']
};
const gloveAngles={palm:69,dorsal:-69};
const clothViews={hemMotion:'裙摆',cuffMotion:'袖口',hairMotion:'发尾'};
const takeNames={Idle:'待机',Wave:'挥手',Peace:'比耶',Step:'提步',Walk:'走路',Run:'跑步',Turn:'转身'};
const travelling=()=>state.clip==='Walk'||state.clip==='Run';
const pitchMax=()=>state.framing==='feet'?58:36;
// Degrees relative to each bind rotation; same neutral edits as finger_rig.py.
const flexion={Thumb:[23,35,32],Index:[31,56,33],Middle:[43,58,34],Ring:[45,57,35],Little:[47,55,33]};
const thumbArc=[-17,14,36];
const controls=['elbow','wrist',...Object.keys(flexion)];
const joints=['near','middle','tip'], postureKeys=['nod','turn','torso'];
const adjustment=key=>key==='Thumb'?[4,6,8]:key==='Index'?[6,9,9]:[8,9,9];
const edits={L:{},R:{}},fine={L:{},R:{}},posture={},contacts={};
let limited=false,autoHand=false,automaticLens=false;
function takeLens(){
  if(!automaticLens || state.framing!=='body')return;
  // Only switch between takes. Once the user touches the orbit, preserve it.
  // The turn itself uses a fixed lens so its halfway point is a true back.
  const [a,b]={Walk:[54,6],Run:[67,6],Turn:[0,4],Idle:[-10,3],
    Wave:[-7,2],Peace:[8,2],Step:[31,5]}[state.clip];
  state.yaw=a;state.pitch=b;state.pose=a===0?'front':'';
}
const isHand=()=>state.framing==='hands';
const radians=Math.PI/180, X=new Vector3(1,0,0), Y=new Vector3(0,1,0), Z=new Vector3(0,0,1);
const bound=MathUtils.clamp, wrap=a=>MathUtils.euclideanModulo(a+180,360)-180;
const pan={x:0,y:0},touches=new Map(),target=new Vector3(0,0,1.5);
const renderer=new WebGLRenderer({canvas,antialias:true,alpha:true,stencil:true});
renderer.setPixelRatio(Math.min(2,Math.max(1.3,devicePixelRatio)));
const scene=new Scene(), studio=new Group(), camera=new OrthographicCamera(-1,1,1,-1,.01,14);
const ambient=new AmbientLight(0xfffaff,2.17);
scene.add(studio,ambient);
const lamps=[0xfff8f4,0xe6e8ff,0xffecf4], paperLamps=[0xfffbf8,0xf6f8ff,0xf5f6ff];
for(const [i,position] of [[-2,3,4],[3,2,1],[1,3,-4]].entries()) {
  const light=new DirectionalLight(lamps[i]);
  light.position.set(...position);
  studio.add(light);
}

const meshes=new Map(),bones=new Map(),clips=new Map(),overrides=[],eyes=[],anchors={};
const armParts=new Set(['Hands','Cuffs','Sleeves']);
let model,mixer,action,headScale,pivot,handSpan,guide,head,nape,spine;
let cloth,cuffSpan,gait;
let ratio=1,drag=null,ticket=0,last=null,drawn=-1;

const skinOps=`
  #include <beginnormal_vertex>
  #include <skinbase_vertex>
  #include <skinnormal_vertex>
  #include <begin_vertex>
  #include <skinning_vertex>
`;

// Match the existing turntable's painted edges and visible-only triangle display.
const pixel={value:0};
let paperInk=false,solo=false;
// Separate IDs keep neighbouring cloth silhouettes, e.g. a cuff over a sleeve.
const openSheets={Collar:1,Cuffs:2,Jabot:3,Skirt:4,Sleeves:5,Torso:6,Placket:7};
const omitInk=new Set(['EyeLeft','EyeRight','Lashes','HairSilk','Placket']);
// The same linear inks and sheet-unit widths as the Blender preview.
const inks={main:new Color(.016,.012,.021),skin:new Color(.094,.036,.054),
  hair:new Color(.036,.025,.048),linen:new Color(.089,.052,.083)};
const widths={Head:.53,Neck:.45,HairShell:.53,Bangs:.292,HairFront:.38,HairBack:.44,
  Hands:.27,Cuffs:.35,Legs:.25,Jabot:.34,Horns:.52,Ears:.39};
function outline(obj,head) {
  const {geometry}=obj,name=obj.userData.name;
  // Silhouette normals must agree across UV seams and split hard normals.
  // Weld only the disposable hull. Carry identical joint data at seams.
  const raw=new BufferGeometry().setAttribute('position',geometry.attributes.position);
  if(obj.isSkinnedMesh) {
    for(const key of ['skinIndex','skinWeight'])raw.setAttribute(key,geometry.attributes[key]);
  }
  const {ink_color_linear:rgb,ink_width_grid:width}=obj.userData;
  if(paperInk) {
    // GLTFLoader lowercases custom semantics. The pressure on a point is
    // identical on either side of a UV split, just like its joint weights.
    const pressure=geometry.attributes._ink;
    if(pressure?.itemSize!==1 || !(width>0) || rgb?.length!==3)
      throw Error(name+' 缺少墨线参数');
    raw.setAttribute('pressure',pressure);
  }
  raw.setIndex(geometry.index);
  const shell=mergeVertices(raw,1e-7);
  shell.computeVertexNormals();
  if(!paperInk && name==='Head') {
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
  const tint=paperInk?new Color().fromArray(rgb):
    ['Head','Neck','Ears'].includes(name)?inks.skin:(name.startsWith('Hair')||name==='Bangs')?inks.hair:
    ['Hands','Legs','Cuffs','Jabot'].includes(name)?inks.linen:inks.main;
  const ink=new ShaderMaterial({
    side:BackSide,
    defines:paperInk?{PAPER_INK:1}:{},
    uniforms:{pixel,weight:{value:(paperInk?width:widths[name]??.49)*.002},tint:{value:tint}},
    vertexShader:`
      #include <skinning_pars_vertex>
      uniform float pixel, weight;
      #ifdef PAPER_INK
        attribute float pressure;
      #endif
      void main() {
        ${skinOps}
        vec4 p = modelViewMatrix * vec4(transformed, 1.);
        vec3 n = normalMatrix * objectNormal;
        #ifdef PAPER_INK
          // One pixel/grid ruler for every pen keeps both sides of a sewn
          // cuff equal. Scale first; zero-pressure eye masks stay empty.
          float floorPx = mix(1.28, .96, smoothstep(.0025, .0055, pixel));
          float density = clamp(.002 / pixel, floorPx, 4.);
          float width = pixel * min(2.40, 500. * weight * pressure * density);
        #else
          float width = clamp(weight, .42 * pixel, 1.28 * pixel);
          width *= .94 + .09 * n.x - .16 * n.y;
        #endif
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


// Classify before posing. The character's L side is the +X half at bind time.
function armHalf(source,side) {
  const sign=side==='L'?1:-1, p=source.attributes.position, ids=source.index.array;
  const selected=[];
  for(let i=0;i<ids.length;i+=3)
    if(sign*p.getX(ids[i])>0)selected.push(ids[i],ids[i+1],ids[i+2]);
  const part=new BufferGeometry().setIndex(selected);
  for(const [key,attr] of Object.entries(source.attributes))part.setAttribute(key,attr);
  return part.toNonIndexed();
}

// The welded hull has the same weights and positions as the surface. Its
// display expansion happens only in the shader, not in getVertexPosition().
// Retain the full cage even when the viewport shows an isolated hand.
function contactPart(name,side) {
  const {full,pen}=meshes.get(name), ids=full.hull.index.array, sign=side==='L'?1:-1;
  const mesh=new SkinnedMesh(full.hull,pen.material);
  mesh.bind(pen.skeleton,pen.bindMatrix);
  const vertices=new Map(), triangles=[];
  for(let i=0;i<ids.length;i+=3) {
    if(full.hull.attributes.position.getX(ids[i])*sign<=0)continue;
    const points=[];
    for(let k=i;k<i+3;k++) {
      const id=ids[k];
      if(!vertices.has(id))vertices.set(id,new Vector3());
      points.push(vertices.get(id));
    }
    triangles.push({points,box:new Box3(),glove:name==='Hands'});
  }
  return (list,region)=>{
    mesh.bindMatrixInverse.copy(pen.bindMatrixInverse);
    for(const [i,v] of vertices)mesh.getVertexPosition(i,v).applyMatrix4(pen.matrixWorld);
    for(const t of triangles) {
      t.box.setFromPoints(t.points);
      if(!region || t.box.intersectsBox(region))list.push(t);
    }
  };
}

// The individual slider limits are not sufficient at a pinched thumb or
// when a bent wrist brings the fingers into the skirt. Sweep only on edits.
function contactProbe(side) {
  const hand=contactPart('Hands',side), skirt=contactPart('Skirt',side), cuff=contactPart('Cuffs',side);
  const region=new Box3(), triangles=[];
  const ray=new Ray(), hit=new Vector3();
  function crosses(edges,[a,b,c]) {
    for(let i=0;i<3;i++) {
      ray.origin.copy(edges[i]);
      ray.direction.subVectors(edges[(i+1)%3],ray.origin);
      if(ray.intersectTriangle(a,b,c,false,hit) &&
         hit.distanceToSquared(ray.origin)<=ray.direction.lengthSq())return true;
    }
    return false;
  }
  return ()=>{
    triangles.length=0;
    hand(triangles);
    region.makeEmpty();
    for(const t of triangles)region.union(t.box);
    cuff(triangles,region);
    skirt(triangles,region);
    triangles.sort((a,b)=>a.box.min.y-b.box.min.y);
    for(let i=0;i<triangles.length;i++) {
      const a=triangles[i];
      for(let j=i+1;j<triangles.length;j++) {
        const b=triangles[j];
        if(b.box.min.y>a.box.max.y)break;
        if(!a.glove && !b.glove)continue;
        if(!a.box.intersectsBox(b.box) || a.points.some(p=>b.points.includes(p)))continue;
        if(crosses(a.points,b.points)||crosses(b.points,a.points))
          return a.glove && b.glove?'手指相碰':'触及衣料';
      }
    }
    return false;
  };
}

function makeSurfaces(head) {
  let tris=0,extra=0;
  for(const [name,s] of meshes) {
    const {obj}=s, pbr=obj.material;
    if(!pbr.map)throw Error(name+' 缺少颜色图');
    pbr.map.anisotropy=Math.min(8,renderer.capabilities.getMaxAnisotropy());
    const color=new MeshBasicMaterial({map:pbr.map,side:pbr.side});
    const clay=new MeshStandardMaterial({color:name.startsWith('Eye')?0x938b9e:
      name==='Lashes'?0x605b67:0xd1ccd6,roughness:.86,side:DoubleSide});
    s.materials={color,pbr,clay,wire:topology};
    // Bind bounds are stale once the hand rises into the close-up.
    obj.frustumCulled=false;
    tris+=obj.geometry.index.count/3;
    if(!omitInk.has(name) || (paperInk && name==='Placket')) {
      s.pen=outline(obj,head);
      const stencilRef=paperInk?openSheets[name]:name==='Collar'?1:0;
      if(stencilRef) {
        // Exposed undersides of open cloth are paint, not a black hull.
        // Keep ordinary depth testing for both the sheet and its outline.
        Object.assign(color,{stencilWrite:true,stencilRef,stencilFunc:AlwaysStencilFunc,
          stencilZPass:ReplaceStencilOp});
        Object.assign(s.pen.material,{stencilWrite:true,stencilRef,
          stencilFunc:NotEqualStencilFunc,stencilWriteMask:0});
        s.pen.renderOrder=1;
      }
      s.pen.frustumCulled=false;
      obj.add(s.pen);
      extra+=s.pen.geometry.index.count/3;
    }
    s.full={surface:obj.geometry,hull:s.pen?.geometry};
    if(!armParts.has(name))continue;
    for(const side of sides) {
      const surface=armHalf(obj.geometry,side);
      s[side]={surface,hull:armHalf(s.pen.geometry,side)};
      if(name==='Cuffs') {
        surface.computeBoundingSphere();
        const {center,radius}=surface.boundingSphere;
        anchors['cuff'+side]=anchor('Forearm.'+side,center.clone().applyMatrix4(obj.matrixWorld));
        cuffSpan=2.56*radius;
      }
      if(name!=='Hands')continue;
      surface.computeBoundingSphere();
      const {center,radius}=surface.boundingSphere;
      // Store the neutral glove centre in the moving wrist's local coordinates.
      anchors[side]=anchor('Hand.'+side,center.clone().applyMatrix4(obj.matrixWorld));
      handSpan=(paperInk?2.42:2.72)*radius;
    }
  }
  for(const side of sides)contacts[side]=contactProbe(side);
  $('stats').textContent=meshes.size+' 件 · '+tris.toLocaleString('zh-CN')+' 三角面 · '+bones.size+' 骨';
  $('stats').title='GLB 本体；成稿全身轮廓另绘 '+extra.toLocaleString('zh-CN')+' 三角面。';
}

function showSurfaces() {
  // Neutral fill and lower directional peaks in the lit view only.
  // The unlit paint remains an exact reading of the exported base colour.
  const clay=state.mode==='clay', paper=paperInk && state.mode==='pbr';
  const levels=clay?[2.25,.43,1.32]:paper?[.41,.21,.11]:[1.05,.68,1.05];
  ambient.intensity=clay ? .86 : paper ? 2.71 : 2.17;
  ambient.color.setHex(paper?0xffffff:0xfffaff);
  studio.children.forEach((light,i)=>{
    light.color.setHex((paper?paperLamps:lamps)[i]);
    light.intensity=levels[i];
  });
  for(const s of meshes.values()) {
    const part=isHand()?s[state.side]:s.full;
    s.obj.visible=!!part;
    if(!part)continue;
    s.obj.geometry=state.mode==='wire'?(part.wire??=corners(part.surface)):part.surface;
    s.obj.material=s.materials[state.mode];
    if(s.pen) {
      s.pen.geometry=part.hull;
      s.pen.visible=state.ink && state.mode==='color';
    }
  }
}

// Actual exported heads and tails, including terminal phalanges. Linking
// arbitrary child origins to their parents would draw false ribs in the hair.
function makeGuide() {
  const list=[];
  for(const [name,bone] of bones) {
    const size=bone.userData.stage_length_m;
    if(!(size>0))throw Error('缺少骨长：'+name);
    list.push({bone,size,hand:/^(UpperArm|Forearm|Hand|Thumb|Index|Middle|Ring|Little|CuffMid|CuffEdge)\./.test(name)
      ? name.slice(-1):null});
  }
  const points=new Float32Array(list.length*6);
  const geo=new LineSegmentsGeometry().setPositions(points);
  const group=new Group(), tip=new Vector3();
  for(const [color,linewidth] of [[0xfffaf0,3.4],[0x953054,1.7]]) {
    const mat=new LineMaterial({color,linewidth,depthTest:false,depthWrite:false,transparent:true});
    const lines=new LineSegments2(geo,mat);
    lines.renderOrder=90+group.children.length;
    lines.frustumCulled=false;
    group.add(lines);
  }
  scene.add(group);
  return ()=>{
    group.visible=state.bones && !solo;
    if(!group.visible)return;
    let i=0;
    for(const {bone,size,hand} of list) {
      if(isHand() && hand!==state.side)continue;
      tip.setFromMatrixPosition(bone.matrixWorld).toArray(points,i);
      tip.set(0,size,0).applyMatrix4(bone.matrixWorld).toArray(points,i+3);
      i+=6;
    }
    geo.instanceCount=i/6;
    geo.attributes.instanceStart.data.needsUpdate=true;
  };
}

function anchor(name,point) {
  const bone=bones.get(name);
  const local=bone.worldToLocal(point.clone());
  return out=>out.copy(local).applyMatrix4(bone.matrixWorld);
}

function bindControls(){
  function bind(name,side,key,joint){
    const bone=bones.get(name);
    if(!bone)throw Error('缺少骨骼：'+name);
    const entry={bone,side,key,joint,rest:bone.quaternion.clone(),base:bone.quaternion.clone()};
    overrides.push(entry);
    return entry;
  }
  head=bind('Head');
  spine=bind('Spine');
  nape=bind('HairNape');
  nape.position=nape.bone.position.clone();
  for(const side of sides) {
    eyes.push(bind('Eye.'+side,side));
    bind('Forearm.'+side,side,'elbow');
    bind('Hand.'+side,side,'wrist');
    for(const key of Object.keys(flexion))
      for(let i=0;i<3;i++)bind(key+'.0'+(i+1)+'.'+side,side,key,i);
  }
}

const turn=new Quaternion(),headTurn=new Quaternion();
function editPosture() {
  if(posture.torso)spine.bone.quaternion.multiply(turn.setFromAxisAngle(Y,posture.torso*radians));
  if(!posture.nod && !posture.turn)return;
  headTurn.setFromAxisAngle(Y,(posture.turn||0)*radians)
    .multiply(turn.setFromAxisAngle(X,(posture.nod||0)*radians));
  head.bone.quaternion.multiply(headTurn);
  // Keep the long fall in torso space instead of swinging it into the skirt.
  headTurn.invert();
  nape.bone.position.applyQuaternion(headTurn);
  nape.bone.quaternion.premultiply(headTurn);
}
function editJoint({bone,side,key,joint,rest}) {
  const value=edits[side][key]||0, offset=fine[side][key]?.[joint]||0;
  if(!value && !offset)return;
  const q=bone.quaternion.copy(rest);
  if(joint===undefined) {
    q.multiply(turn.setFromAxisAngle(Z,value*radians));
    return;
  }
  const curl=value/100;
  let angle=flexion[key][joint]*curl+offset;
  if(key==='Thumb') {
    // Sweep around the index fingertip before the final opposition.
    const arc=Math.sin(Math.PI*curl);
    angle+=thumbArc[joint]*arc;
    if(joint===0)q.multiply(turn.setFromAxisAngle(Z,(side==='L'?1:-1)*21.5*arc*radians));
  }
  q.multiply(turn.setFromAxisAngle(X,angle*radians));
}

// Pick the largest actual displacement on each free edge. Aim near the
// moving panel, not down the direction of travel where its motion disappears.
function clothMarkers({bones:names,moves,heading}) {
  const peaks={};
  for(const take of sequence) {
    moves[take].forEach((rows,f)=>rows.forEach(([x,y,z],i)=>{
      const name=names[i], key=name.startsWith('SkirtHem.')?'hemMotion':
        name.startsWith('CuffEdge.')?'cuffMotion':
        name==='HairTail'||name.startsWith('HairTip.')?'hairMotion':null;
      if(!key)return;
      const d=x*x+y*y+z*z;
      if(!peaks[key] || d>peaks[key].d)peaks[key]={d,name,take,f,x,y};
    }));
  }
  const sectors=['Front','Front.L','Side.L','Back.L','Back','Back.R','Side.R','Front.R'];
  for(const [key,{name,take,f,x,y}] of Object.entries(peaks)) {
    const hem=key==='hemMotion', hair=key==='hairMotion';
    const back=name.endsWith('.L')?-148:name.endsWith('.R')?148:180;
    // Only aim a frozen inspection shot. During playback Root already
    // performs the entire turn; the camera must not unwind that rotation.
    const local=hem?-45*sectors.indexOf(name.slice('SkirtHem.'.length)):hair?back:0;
    const facing=local-(heading?.[take][f]??0);
    const angle=MathUtils.euclideanModulo(Math.atan2(-y,x)/radians-facing+90,180)-90;
    const yaw=Math.round(wrap(facing+bound(angle,-35,35)));
    inspects[key]=hair?['hair',take,f,yaw,3]:
      hem?['skirt',take,f,yaw,0,'drape']:['hands',take,f,yaw,0,'cuff',name.slice(-1)];
  }
}

function bindCloth(data) {
  if(data.fps!==fps)throw Error('布料与动作采样率不符');
  const parents=new Map(), delta=new Vector3(), changed=[];
  const members=data.bones.map((name,i)=>{
    const bone=bones.get(name);
    if(!bone)throw Error('缺少布料骨骼：'+name);
    if(!parents.has(bone.parent))parents.set(bone.parent,new Quaternion());
    return {bone,base:new Vector3(),inverse:parents.get(bone.parent),
      hair:name.startsWith('Hair'),upstream:data.parents?.[i]??-1};
  });
  clothMarkers(data);
  return {
    restore(){
      for(const {bone,base} of changed)bone.position.copy(base);
      changed.length=0;
    },
    subtract(take,frame){
      // All the translations are baked into the GLB. The sidecar is only
      // the additional world-space motion in 2 mm, Z-up standing coordinates.
      for(const [parent,inverse] of parents)parent.getWorldQuaternion(inverse).invert();
      const frame0=Math.floor(frame), f=frame-frame0;
      const rows=data.moves[take][frame0], following=data.moves[take][frame0+1];
      members.forEach((member,i)=>{
        const {bone,base,inverse,hair,upstream}=member;
        if(hair?state.hair:state.fabric)return;
        const [x,y,z]=rows[i];
        // Total world offsets already include the parent's motion and
        // heading. Subtract only this link's residual in its parent frame.
        const parent=rows[upstream];
        delta.set(x,z,-y);
        if(upstream>=0) {
          delta.x-=parent[0];delta.y-=parent[2];delta.z+=parent[1];
        }
        if(f){
          const v=following[i], up=following[upstream];
          const x1=v[0]-(up?.[0]??0), y1=v[1]-(up?.[1]??0), z1=v[2]-(up?.[2]??0);
          delta.set(MathUtils.lerp(delta.x,x1,f),MathUtils.lerp(delta.y,z1,f),MathUtils.lerp(delta.z,-y1,f));
        }
        base.copy(bone.position);
        bone.position.sub(delta.multiplyScalar(.002).applyQuaternion(inverse));
        changed.push(member);
      });
    }
  };
}

// The camera travels with the gait. Two rows of unlit survey marks move
// towards sheet +Y (glTF -Z); the actor itself remains on its authored path.
function makeTravel({travel,heading,plant}) {
  const positions=[],major=[];
  for(const side of [-1,1])for(let i=-10;i<=8;i++){
    positions.push(side*.157,-.008,-i*.2);
    major.push(i%3===0?1:0);
  }
  const geometry=new BufferGeometry();
  geometry.setAttribute('position',new BufferAttribute(new Float32Array(positions),3));
  geometry.setAttribute('major',new BufferAttribute(new Float32Array(major),1));
  const uniforms={pixel,phase:{value:0},opacity:{value:1},dpi:{value:renderer.getPixelRatio()}};
  const marks=new Points(geometry,new ShaderMaterial({
    transparent:true,depthWrite:false,uniforms,
    vertexShader:`
      attribute float major;
      uniform float pixel, phase, dpi;
      varying float accent, fade;
      void main() {
        vec3 p=position;
        p.z-=phase;
        accent=major;
        fade=1.-smoothstep(.48,1.15,abs(p.z));
        // Cap the radius at 5.5 mm, below the sole even on a grazing view.
        gl_PointSize=dpi*min(mix(2.6,4.4,major),.011/pixel);
        gl_Position=projectionMatrix*modelViewMatrix*vec4(p,1.);
      }`,
    fragmentShader:`
      uniform float opacity;
      varying float accent, fade;
      void main() {
        float coverage=1.-smoothstep(.26,.5,length(gl_PointCoord-vec2(.5)));
        vec3 ink=mix(vec3(.124,.106,.168),vec3(.29,.058,.085),accent);
        gl_FragColor=vec4(ink,coverage*fade*opacity*mix(.39,.69,accent));
        #include <colorspace_fragment>
      }`
  }));
  marks.frustumCulled=false;
  scene.add(marks);
  const info=$('stride');
  return frame=>{
    const take=state.clip, moving=travelling();
    if(still()){marks.visible=false;info.hidden=true;return;}
    const tick=Math.floor(frame);
    const read=series=>MathUtils.lerp(series[take][tick],series[take][Math.ceil(frame)],frame-tick);
    const distance=read(travel)*.002;
    info.hidden=!moving && take!=='Turn';
    if(!info.hidden){
      info.textContent=moving?'行程 '+distance.toFixed(2)+' m':'转身 '+Math.round(read(heading))+'°';
      const [left,right]=plant[take][Math.round(frame)];
      info.title=left?(right?'双脚着地':'左脚支撑'):(right?'右脚支撑':'腾空');
    }
    marks.visible=!solo && moving && (state.framing==='body' || state.framing==='feet') && state.pitch>=0;
    if(!marks.visible)return;
    // A whole three-mark repeat is visually identical. Fade at rest so
    // restarting or chaining takes never teleports a partial interval.
    uniforms.phase.value=distance%.6;
    const projected=Math.hypot(Math.sin(state.yaw*radians),Math.sin(state.pitch*radians));
    uniforms.opacity.value=MathUtils.smootherstep(Math.min(frame,endFrame-frame),1,10)*
      MathUtils.smoothstep(projected*.2/pixel.value,1,5);
  };
}

// Use the actual GLB local translations at the two ends of the Idle blink.
// The head carries the whole basis; no gaze or camera vector enters the edit.
const lids=[];
const lidEdited=()=>lids.some(l=>l.hold!==null);
function clearLids(){for(const l of lids)l.hold=null;}
function bindLids(){
  const tracks=clips.get('Idle').getClip().tracks;
  for(const side of sides) {
    const stops=['Upper','Lower','Inner','Outer'].map(part=>{
      const bone=bones.get('Lid'+part+'.'+side);
      const curve=tracks.find(t=>t.name===bone.name+'.position').createInterpolant();
      const at=t=>new Vector3().fromArray(curve.evaluate(t));
      return {bone,base:bone.position.clone(),open:at(0),shut:at(inspects.closed[2]/fps)};
    });
    const lid={id:'lid'+side,stops,hold:null};
    lids.push(lid);
    $(lid.id).oninput=()=>{
      if(still())return;
      if(drawn>=0)state.frame=drawn;
      state.play=false;last=null;
      lid.hold=Number($(lid.id).value)/100;
      refresh();
    };
  }
  $('lidReset').onclick=()=>{clearLids();refresh();};
}

function sample(frame) {
  for(const lid of lids)for(const s of lid.stops)s.bone.position.copy(s.base);
  // The mixer skips unchanged properties. Restore the previous *unmodified*
  // sample first so repeated seeks, gaze and finger edits never accumulate.
  for(const entry of overrides)entry.bone.quaternion.copy(entry.base);
  nape.bone.position.copy(nape.position);
  cloth?.restore();
  const next=clips.get(state.clip);
  if(next!==action) {
    action?.stop();
    action=next.reset().play();
  }
  action.time=frame/fps;
  mixer.update(0);
  for(const {id,hold,stops} of lids) {
    for(const {bone,base,open,shut} of stops) {
      base.copy(bone.position);
      if(hold!==null)bone.position.lerpVectors(open,shut,hold);
    }
    if(state.framing==='face') {
      const {bone,open,shut}=stops[0];
      const t=bound((bone.position.y-open.y)/(shut.y-open.y),0,1);
      const pct=Math.round(100*t);
      // A seek can cancel a drag before the next animation frame. In that
      // case the numeric output may still match while the thumb is stale.
      if($(id).valueAsNumber!==pct || $(id).nextElementSibling.value!==pct+'%')
        readout(id,pct,pct+'%');
    }
  }
  nape.position.copy(nape.bone.position);
  if(!still() && (!state.fabric || !state.hair))cloth.subtract(state.clip,frame);
  for(const entry of overrides) {
    entry.base.copy(entry.bone.quaternion);
    if(entry.key)editJoint(entry);
  }
  editPosture();
  model.updateMatrixWorld(true);
}

function look(){
  if(state.gaze==='rest' || isHand())return;
  const aim=target.clone().applyQuaternion(camera.quaternion).add(focus);
  for(const {bone,rest} of eyes) {
    // The sight axis is local -Y. Rotate the whole eye bone; the painted
    // cant of the child sphere is not a gaze correction.
    const direction=state.gaze==='camera'?Z.clone().applyQuaternion(camera.quaternion):
      aim.clone().sub(bone.getWorldPosition(new Vector3())).normalize();
    const basis=bone.parent.getWorldQuaternion(new Quaternion()).multiply(rest);
    const n=direction.applyQuaternion(basis.invert());
    const f=MathUtils.smoothstep(-n.y,-.05,.42);
    const yaw=bound(Math.atan2(n.x,-n.y),-18*radians,18*radians)*f;
    const pitch=-bound(Math.atan2(n.z,Math.hypot(n.x,n.y)),-11*radians,11*radians)*f;
    bone.quaternion.copy(rest).multiply(turn.setFromAxisAngle(Z,yaw))
      .multiply(turn.setFromAxisAngle(X,pitch));
    bone.updateMatrixWorld(true);
  }
}

// The printed head used a 44.1-grid pupil span; the new one may be larger.
let portraitGain=1;
// Bind the paper windows once, in the same 2 mm units as the cutting sheet.
// Track joint origins, not simulated fabric, so off/on comparisons stay still.
function bindPaperWindows() {
  const point=(x,y,z)=>new Vector3(x,z,-y).multiplyScalar(.002);
  portraitGain=headScale*57/44.1;
  anchors.face=anchor('Head',pivot.clone().addScaledVector(point(0,33,-4.493),portraitGain));
  for(const side of sides)
    anchors['seat'+side]=anchor('Clavicle.'+side,point(side==='L'?54:-54,-5,634));
  for(const [name,joint,x,y,z,w,h] of [
    ['neck','Neck',0,-18,687,190,152],['jaw','Neck',0,-22,695,166,120],
    ['torso','Chest',0,-15,600,204,196],['waist','Spine',0,-18,570,156,150]
  ]) {
    windows[name]=[x,y,z,w,h];
    anchors[name]=anchor(joint,point(x,y,z));
  }
  // First closed samples, in clip ticks: 1 + 30 = F31, 241 + 65 = F306.
  Object.assign(inspects,{closed:['face','Idle',30,2,1],wink:['face','Peace',65,4,-6]});
  windows.fan=[0,23,574,574,629];
  // The shoulder leaf uses the portrait lens in editorial16, reframed
  // without rotating the model. Both cuts share Idle time 57 (F58).
  windows.layers=[86,58,630,190,218];
  windows.cascade=[0,94,574,574,629];
  Object.assign(inspects,{
    locks:['hair','Idle',0,0,4,'fan'],curl:['hair','Peace',65,3,-4,'fan'],
    layers:['hair','Idle',57,-5.5,-1,'layers'],cascade:['hair','Idle',57,180,0,'cascade']
  });
  Object.assign(gloveAngles,{dorsal:-79,palm:101}); // opposite ends of one axis
}

// Orbit the lens, never the armature root. Framing follows the head or
// selected wrist, but uses a constant field size throughout each action.
const focus=new Vector3(), cuffFocus=new Vector3(), tilt=new Quaternion();
function project(){
  let w,h,dx=0,dy=0;
  if(isHand()) {
    const cuff=state.inspection==='cuffMotion';
    anchors[cuff?'cuff'+state.side:state.side](focus);
    if(cuff) {
      // Keep the actual fingers and the sewn rim together in portrait
      // and landscape. Neither anchor depends on the fabric toggle.
      anchors[state.side](cuffFocus);
      focus.lerp(cuffFocus,.46);
      w=h=Math.max(cuffSpan*1.16,handSpan*1.04);
    } else {
      if(paperInk) {
        anchors['cuff'+state.side](cuffFocus);
        focus.lerp(cuffFocus,.12);
      }
      w=h=handSpan;
    }
  } else if(paperInk && state.framing==='shoulder') {
    anchors['seat'+state.side](focus);
    w=.254;h=.206;
  } else if(state.framing==='shoulder') {
    // Use the original fitting camera in the v012 standing coordinate frame.
    // Keep the entire avatar visible to the depth buffer; this is a crop,
    // not a hand-isolation pass. One drawing unit is 2 mm.
    focus.set(state.side==='L' ? .110 : -.110,1.272,.010);
    w=.236;h=.190;
  } else if(state.framing==='feet' && (travelling() || state.clip==='Turn')) {
    focus.set(0,.177,0);
    w=.37+.86*Math.abs(Math.sin(state.yaw*radians));
    h=.46+.9*Math.abs(Math.sin(state.pitch*radians));
  } else if(windows[state.framing]) {
    const marker=inspects[state.inspection];
    const key=marker?.[5]||state.framing,field=windows[key];
    if(anchors[key])anchors[key](focus);
    else focus.set(field[0],field[2],-field[1]).multiplyScalar(.002);
    w=field[3]*.002;h=field[4]*.002;
  } else if(paperInk && state.framing==='face') {
    anchors.face(focus);
    const yaw=state.yaw*radians, front=MathUtils.smoothstep(Math.cos(yaw),.90,1);
    const wave=state.clip==='Wave';
    w=.544*portraitGain+(wave ? .088*front : 0);
    h=(.476+.24*Math.abs(Math.sin(state.pitch*radians)))*portraitGain;
    if(wave || state.clip==='Peace') {
      // Lead the raised glove without following every little wrist flick.
      // Ease out of the two-subject shot when the user orbits to profile.
      anchors[wave?'R':'L'](cuffFocus);
      const lift=MathUtils.smoothstep(cuffFocus.y-focus.y,-.53,-.166);
      const shift=(wave?-.126:.038)*lift*front;
      focus.x+=shift*Math.cos(yaw);
      focus.z+=shift*Math.sin(yaw);
    }
  } else if(state.framing==='face') {
    anchors.face(focus);
    const yaw=Math.sin(state.yaw*radians),pitch=Math.sin(state.pitch*radians);
    dx=-.085*yaw*yaw*yaw*headScale;
    dy=(-.021+.106*pitch)*headScale;
    w=(.54+.14*yaw*yaw)*headScale;
    h=(.565+.12*Math.abs(pitch))*headScale;
  } else {
    focus.set(0,paperInk?.874:.845,-.058);
    // At a narrow aspect Wave reaches 0.616 m from the turn axis.
    w=paperInk?(still()?1.01:1.26):1.36;
    h=paperInk?1.944:1.84;
  }
  const span=Math.max(h,w/ratio), height=span/state.zoom, width=height*ratio;
  dx+=pan.x*span*ratio;dy-=pan.y*span;
  pixel.value=height/canvas.clientHeight;
  Object.assign(camera,{left:dx-width/2,right:dx+width/2,top:dy+height/2,bottom:dy-height/2});
  camera.quaternion.setFromAxisAngle(Y,-state.yaw*radians)
    .multiply(tilt.setFromAxisAngle(X,-state.pitch*radians));
  camera.position.set(0,0,5).applyQuaternion(camera.quaternion).add(focus);
  studio.quaternion.copy(camera.quaternion);
  camera.updateProjectionMatrix();
}

function readout(key,value,label){
  const el=$(key);
  el.value=value;
  el.nextElementSibling.value=label;
}
function schedule(){if(!ticket)ticket=requestAnimationFrame(paint);}
function redraw(){drawn=-1;schedule();}
function chooseClip(id) {
  state.clip=id;
  takeLens();
  if(id==='Wave')state.side='R';
  if(id==='Peace')state.side='L';
}
function advance(delta) {
  const cursor=state.frame+delta*fps/1000;
  state.frame=cursor%endFrame;
  if(!state.chain || cursor<endFrame)return;
  // Preserve the fractional overshoot. Each take already ends on the first
  // pose of the next one, so the shared closing key is not played twice.
  const next=sequence.indexOf(state.clip)+Math.floor(cursor/endFrame);
  chooseClip(sequence[next%sequence.length]);
  pressed('clip');pressed('side');
  if(automaticLens)readView();
  if(isHand()){orientHand();showSurfaces();readView();}
  drawn=-1;
}
function paint(now){
  ticket=0;
  if(state.play && last!==null)advance(now-last);
  last=state.play?now:null;
  const frame=gait?Math.floor(state.frame*2)*.5:Math.floor(state.frame);
  if(frame!==drawn) {
    sample(frame);
    project();
    gait?.(frame);
    look();
    guide();
    renderer.render(scene,camera);
    readout('time',Math.floor(frame),frame+' / '+endFrame);
    $('time').title=(frame/fps).toFixed(2)+' s';
    drawn=frame;
  }
  if(state.play)schedule();
}
function resize(){
  const w=canvas.clientWidth,h=canvas.clientHeight;
  if(!w||!h)return;
  ratio=w/h;
  // Integer supersampling resolves the sub-pixel iris, angled seams and
  // light outlines in the full figure. Cap large canvases to 6 MP.
  if(paperInk)renderer.setPixelRatio(Math.max(1,Math.min(2,Math.sqrt(6000000/(w*h)))));
  renderer.setSize(w,h,false);
  redraw();
}

const groups=['clip','framing','pose','side','mode','gaze','precision','digit'];
function pressed(id){
  for(const b of $(id).querySelectorAll('[data-id]')){
    b.setAttribute('aria-pressed',String(b.dataset.id===state[id]));
    if(id==='gaze')b.disabled=isHand() || still();
  }
}
function fitMarkers() {
  const box=$('fitKeys');
  box.hidden=state.framing==='hair' || (!windows[state.framing] && !isHand());
  box.dataset.group=state.framing;
  let fabricNote='定格后开关对比',hairNote='观察发尾回摆';
  for(const b of document.querySelectorAll('[data-key]')){
    const key=b.dataset.key, fabric=Object.hasOwn(clothViews,key);
    const glove=Object.hasOwn(gloveAngles,key);
    if(!glove && !inspects[key])continue;
    const [view,take,f,yaw,pitch]=glove?['hands',state.clip,0,gloveYaw(key),0]:inspects[key];
    b.hidden=!fabric && view!==state.framing;
    const active=state.inspection===key && !state.play && state.clip===take &&
      (view!=='face' || !lidEdited()) &&
      state.frame===f && state.yaw===yaw && state.pitch===pitch &&
      (glove || (!bodyEdited() && !sides.some(handEdited)));
    b.setAttribute('aria-pressed',String(active));
    if(active && fabric) {
      const label=clothViews[key]+' · '+takeNames[take]+' F'+f;
      if(key==='hairMotion')hairNote=label;
      else fabricNote=label;
    }
  }
  if(cloth && $('fabricNote').textContent!==fabricNote)$('fabricNote').textContent=fabricNote;
  if(gait && $('hairNote').textContent!==hairNote)$('hairNote').textContent=hairNote;
}
function readView(){
  $('pitch').max=pitchMax();
  fitMarkers();
  for(const key of ['yaw','pitch']){
    const angle=still() || state.inspection==='layers'?Number(state[key].toFixed(1)):Math.round(state[key]);
    readout(key,angle,angle+'°');
  }
  readout('zoom',state.zoom,Math.round(state.zoom*100)+'%');
  pressed('pose');
  redraw();
}
const handEdited=side=>controls.some(k=>edits[side][k] || fine[side][k]?.some(Boolean));
const bodyEdited=()=>postureKeys.some(k=>posture[k]);
function refresh(){
  if(cels.size) {
    const fixed=still();
    document.body.classList.toggle('still',fixed);
    $('celHelp').hidden=!fixed;
    $('chain').disabled=$('time').disabled=fixed;
    $('play').title=fixed?'从待机开始顺播七段动作':'';
    $('yaw').step=$('pitch').step=fixed || state.inspection==='layers'?'.1':'1';
    $('timing').textContent=fixed?'立绘  /  '+state.clip:'每段 4 秒';
    for(const b of $('cels').querySelectorAll('[data-cel]'))
      b.setAttribute('aria-pressed',String(state.clip===b.dataset.cel));
  }
  for(const k of groups)if(k!=='pose')pressed(k);
  $('play').textContent=state.play?'暂停':'播放';
  $('play').setAttribute('aria-pressed',String(state.play));
  $('ink').checked=state.ink;
  $('ink').disabled=state.mode!=='color';
  $('bones').checked=state.bones;
  $('chain').checked=state.chain;
  if(cloth)$('fabric').checked=state.fabric;
  if(gait)$('hair').checked=state.hair;
  $('hairKeys').hidden=!paperInk || state.framing!=='hair';
  $('lidPanel').hidden=$('eyeKeys').hidden=!paperInk || state.framing!=='face';
  if(lids.length) {
    for(const lid of lids)$(lid.id).disabled=still();
    $('lidNote').textContent=still()?'立绘锁定 · 可切至眨眼':'拖动暂停，换帧还原';
    $('lidReset').disabled=!lidEdited();
  }
  $('shoulderKeys').hidden=state.framing!=='shoulder';
  $('linkedPanel').hidden=state.precision!=='linked';
  $('jointPanel').hidden=state.precision!=='joint';
  const local=fine[state.side][state.digit]||[0,0,0];
  $('manual').hidden=!bodyEdited() && !sides.some(handEdited) && !lidEdited();
  $('contact').hidden=!limited;
  if(limited)$('contact').textContent=limited+'，保留上次角度';
  $('postureReset').disabled=!bodyEdited();
  $('jointReset').disabled=!local.some(Boolean);
  $('relax').disabled=!handEdited(state.side);
  const bounds=adjustment(state.digit);
  joints.forEach((id,i)=>{
    $(id).min=-bounds[i];$(id).max=bounds[i];
    readout(id,local[i],local[i]+'°');
  });
  for(const k of postureKeys)readout(k,posture[k]||0,(posture[k]||0)+'°');
  for(const key of controls) {
    const value=edits[state.side][key]||0;
    readout(key,value,value+(key in flexion?'%':'°'));
  }
  showSurfaces();
  readView();
}
function resetView(){
  state.zoom=1;pan.x=pan.y=0;
  drag=null;touches.clear();
}
function setPose(id){
  state.pose=id;
  state.yaw=poses[id];state.pitch=state.framing==='body' && id==='front'?4:0;
  resetView();
}
function orientHand(editing=false){
  if(!autoHand)return;
  const gesture=(state.clip==='Wave' && state.side==='R') || (state.clip==='Peace' && state.side==='L');
  // The neutral hand is edge-on from the front. Face its back for manual
  // adjustments, unless the user has explicitly turned the view.
  state.pose=gesture && !editing?'front':state.side==='L'?'left':'right';
  state.yaw=poses[state.pose];
}
function center(){
  state.inspection='';
  autoHand=isHand();
  setPose('front');
  automaticLens=Boolean(gait) && state.framing==='body';
  if(still() && state.framing!=='hair') {
    autoHand=false;state.pose='';
    [state.yaw,state.pitch]=cels.get(state.clip);
    return;
  }
  takeLens();
  if(state.framing==='hair') {
    state.pose='';state.yaw=-148;state.pitch=3;
  } else if(state.framing==='feet' && travelling()) {
    state.pose='';state.yaw=62;state.pitch=6;
  }
  if(paperInk && isHand())state.pitch=-4;
  orientHand(bodyEdited() || sides.some(handEdited));
}
function clearHand(side){edits[side]={};fine[side]={};limited=false;}
function clearPosture(){for(const key of postureKeys)posture[key]=0;}
function clearEdits(){sides.forEach(clearHand);clearPosture();clearLids();}
function showCel(id) {
  clearEdits();
  Object.assign(state,{clip:id,framing:'body',gaze:'rest',frame:0,play:false,chain:false});
  last=null;
  $('handPanel').open=$('trunkPanel').open=false;
  center();refresh();
}
function select(k,id){
  limited=false;
  state[k]=id;
  if(k==='clip') {
    clearEdits();
    state.play=true;state.frame=0;last=null;
    chooseClip(id);
    if(isHand())center();
  }
  if(k==='framing' && isHand() && !still()) {
    $('handPanel').open=true;
    $('trunkPanel').open=false;
  }
  if(k==='pose'){automaticLens=false;autoHand=false;state.inspection='';setPose(id);}
  if(k==='side' && Object.hasOwn(gloveAngles,state.inspection))return fitKey(state.inspection);
  if(k==='framing'||(k==='side' && isHand()))center();
  refresh();
}
function seek(frame){
  last=null;
  state.play=false;state.frame=frame;
  clearEdits();orientHand();refresh();
}
function togglePlay(){
  if(still()) {
    state.chain=true;
    return select('clip','Idle');
  }
  if(!state.play) {
    clearEdits();
    orientHand();
    if(state.frame>=endFrame)state.frame=0;
  }
  last=null;state.play=!state.play;
  refresh();
}
function manual(){
  clearLids();
  state.play=false;state.frame=0;last=null;limited=false;
  orientHand(true);
}
function checkEdit(both=false) {
  sample(0);
  limited=both?(contacts.L()||contacts.R()):contacts[state.side]();
  return limited;
}
function setDigit(key,curl,offsets) {
  manual();
  state.digit=key;
  const {side}=state;
  const old=edits[side][key],prev=fine[side][key];
  edits[side][key]=curl;
  fine[side][key]=offsets;
  if(checkEdit()) {
    // Reject only this attempted change. Preserve the other fingers and
    // both sides; never silently straighten a neighbour to make space.
    edits[side][key]=old;
    fine[side][key]=prev;
  }
  refresh();
}
function shoulderKey(id,frame) {
  chooseClip(id);
  state.framing='shoulder';
  center();
  state.pose='';
  state.yaw=id==='Wave'?-6.107:6.1074803;
  state.pitch=1;
  seek(frame);
}
const gloveYaw=key=>gloveAngles[key]*(state.side==='L'?1:-1);
function fitKey(key) {
  if(Object.hasOwn(gloveAngles,key)) {
    // Isolate the selected arm in the reference pose without clearing edits.
    clearLids();
    state.framing='hands';state.inspection=key;
    state.frame=0;state.play=false;last=null;autoHand=false;
    state.pose='';state.yaw=gloveYaw(key);state.pitch=0;
    resetView();refresh();
    return;
  }
  const [view,take,f,yaw,pitch,,side]=inspects[key];
  chooseClip(take);
  if(side)state.side=side;
  state.framing=view;
  center();autoHand=false;
  state.inspection=key;
  state.pose=yaw===0 && pitch===0?'front':'';
  state.yaw=yaw;state.pitch=pitch;
  if(view==='face'){state.gaze='rest';state.zoom=2;}
  if(view==='hair' && paperInk)state.gaze='rest';
  seek(f);
}
function bindSolo() {
  const button=$('solo');
  function toggle(){
    solo=!solo;
    document.body.classList.toggle('solo',solo);
    button.setAttribute('aria-pressed',String(solo));
    button.textContent=solo?'返回':'只看角色';
    button.title=solo?'返回调节 (F / Esc)':'只看角色 (F)';
    (solo?canvas:button).focus({preventScroll:true});
    // ResizeObserver handles the new field; keep the pose, orbit and clock.
    redraw();
  }
  button.onclick=toggle;
  document.addEventListener('keydown',e=>{
    if(e.defaultPrevented || e.repeat || e.isComposing || e.ctrlKey || e.altKey || e.metaKey)return;
    if(e.key.toLowerCase()!=='f' && !(solo && e.key==='Escape'))return;
    e.preventDefault();toggle();
  });
}

function bindUI(){
  if(gait) {
    for(const b of $('clip').querySelectorAll('[data-id]'))b.hidden=false;
    $('framing').querySelector('[data-id=hair]').hidden=false;
    $('hairPanel').hidden=false;
    $('hair').onchange=()=>{state.hair=$('hair').checked;redraw();};
  }
  if(cloth) {
    $('fabricPanel').hidden=false;
    $('fabric').onchange=()=>{state.fabric=$('fabric').checked;redraw();};
  }
  for(const button of document.querySelectorAll('[data-key]')){
    if(!inspects[button.dataset.key] && !Object.hasOwn(gloveAngles,button.dataset.key))continue;
    button.onclick=()=>fitKey(button.dataset.key);
  }
  for(const button of $('shoulderKeys').querySelectorAll('button')){
    button.onclick=()=>shoulderKey(button.dataset.take,Number(button.dataset.frame));
  }
  for(const k of groups)$(k).addEventListener('click',e=>{
    const button=e.target.closest('[data-id]');
    if(button)select(k,button.dataset.id);
  });
  for(const key of ['yaw','pitch'])$(key).oninput=()=>{
    automaticLens=false;autoHand=false;state.pose='';state[key]=Number($(key).value);readView();
  };
  for(const key of controls)$(key).oninput=()=>{
    const value=Number($(key).value);
    if(key in flexion)return setDigit(key,value,null);
    manual();
    const old=edits[state.side][key];
    edits[state.side][key]=value;
    if(checkEdit())edits[state.side][key]=old;
    refresh();
  };
  joints.forEach((id,i)=>$(id).oninput=()=>{
    const {side,digit}=state;
    const angles=fine[side][digit]?.slice()||[0,0,0];
    angles[i]=Number($(id).value);
    setDigit(digit,edits[side][digit],angles);
  });
  for(const key of postureKeys)$(key).oninput=()=>{
    manual();
    const old=posture[key];
    posture[key]=Number($(key).value);
    if(key==='torso' && checkEdit(true))posture[key]=old;
    refresh();
  };
  for(const key of ['bones','ink'])$(key).onchange=()=>{
    state[key]=$(key).checked;refresh();
  };
  $('play').onclick=togglePlay;
  $('chain').onchange=()=>{
    state.chain=$('chain').checked;
    if(state.chain && !state.play)togglePlay();
  };
  $('time').onpointerdown=()=>seek(Number($('time').value));
  $('time').oninput=()=>seek(Number($('time').value));
  $('zoom').oninput=()=>zoomTo(Number($('zoom').value));
  $('relax').onclick=()=>{clearHand(state.side);refresh();};
  $('jointReset').onclick=()=>setDigit(state.digit,edits[state.side][state.digit],null);
  $('postureReset').onclick=()=>{
    const old={...posture};
    clearPosture();
    if(checkEdit(true))Object.assign(posture,old);
    refresh();
  };
  $('center').onclick=()=>{center();readView();};
  $('reset').onclick=()=>{
    Object.assign(state,neutral,{play:false});
    target.set(0,0,1.5);last=null;autoHand=false;automaticLens=Boolean(gait);
    $('handPanel').open=$('trunkPanel').open=false;
    clearEdits();resetView();refresh();
  };
  document.addEventListener('visibilitychange',()=>{last=null;});
  canvas.ondblclick=$('center').onclick;
  canvas.onkeydown=e=>{
    if(!['ArrowLeft','ArrowRight','ArrowUp','ArrowDown','Home',' '].includes(e.key))return;
    e.preventDefault();
    if(e.key==='Home')return $('center').click();
    if(e.key===' ')return togglePlay();
    state.yaw=wrap(state.yaw+(e.key==='ArrowLeft'?-3:e.key==='ArrowRight'?3:0));
    state.pitch=bound(state.pitch+(e.key==='ArrowUp'?-3:e.key==='ArrowDown'?3:0),-36,pitchMax());
    automaticLens=false;autoHand=false;state.pose='';readView();
  };
  bindPointer();
}

// Pan is a fraction of the unzoomed frame in DOM coordinates. At 1x or
// smaller the view re-centres, so dragging cannot lose the entire model.
function panTo(x,y) {
  const edge=Math.max(0,.5-.5/state.zoom);
  pan.x=bound(x,-edge,edge);pan.y=bound(y,-edge,edge);
  readView();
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

function bindPointer(){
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
    if(!startPan && !isHand() && state.gaze==='target')aimAt(e);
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
    if(!drag){if(!isHand() && state.gaze==='target')aimAt(e);return;}
    if(e.pointerId!==drag.id)return;
    const dx=e.clientX-drag.x,dy=e.clientY-drag.y;
    if(!drag.moved && Math.hypot(dx,dy)<3)return;
    drag.moved=true;
    if(drag.startPan)return panTo(drag.startPan.x-dx/(canvas.clientWidth*state.zoom),
      drag.startPan.y-dy/(canvas.clientHeight*state.zoom));
    state.yaw=wrap(drag.yaw+185*dx/canvas.clientWidth);
    state.pitch=bound(drag.pitch+105*dy/canvas.clientHeight,-36,pitchMax());
    automaticLens=false;autoHand=false;state.pose='';readView();
  };
  canvas.onlostpointercapture=e=>{
    touches.delete(e.pointerId);
    if(drag?.id===e.pointerId)drag=null;
  };
}

function openTake() {
  const key=location.hash.slice(1);
  if(cels.has(key||'I04'))return showCel(key||'I04');
  if(gait && (!key || Object.hasOwn(locomotion,key))) {
    Object.assign(state,{framing:'body',inspection:'',chain:!key});
    automaticLens=true;resetView();
    if(key==='turn')$('trunkPanel').open=false;
    select('clip',locomotion[key]||'Walk');
  } else if(key==='wave')shoulderKey('Wave',39);
  else if(key==='peace')shoulderKey('Peace',62);
  else if(Object.hasOwn(inspects,key) || Object.hasOwn(gloveAngles,key)) {
    if(still())chooseClip('Idle');
    fitKey(key);
  } else refresh();
}

function finish(gltf,clothData) {
  let views;
  model=gltf.scene;
  scene.add(model);
  model.updateMatrixWorld(true);
  // Three sanitizes node.name and resolves collisions such as the two
  // Head entries. Use the original glTF names in separate dictionaries.
  model.traverse(obj=>{
    const name=obj.userData.name;
    if(obj.userData.atelier_edition===16)paperInk=true;
    if(name==='ArmGuide')views=obj.userData.cel_views;
    if(obj.isBone)bones.set(name,obj);
    if(obj.isMesh)meshes.set(name,{obj});
  });
  if(paperInk)document.body.classList.add('silver');
  const head=meshes.get('Head').obj.userData;
  pivot=new Vector3().fromArray(head.cranium_origin_m);
  headScale=head.sphere_radius_m/(205*57/176*.002);
  if(paperInk)bindPaperWindows();
  else anchors.face=anchor('Head',pivot);
  makeSurfaces(head);
  guide=makeGuide();
  bindControls();
  mixer=new AnimationMixer(model);
  for(const clip of gltf.animations)clips.set(clip.name,mixer.clipAction(clip));
  if(paperInk)bindLids();
  if(clips.has('Walk')) {
    sequence.push(...Object.values(locomotion));
    gait=makeTravel(clothData);
  }
  if(clothData)cloth=bindCloth(clothData);
  if(paperInk && (views || clips.has('I00') || clips.has('I04'))) {
    if(!clips.has('I00') || !clips.has('I04') || views?.length!==4 || !views.every(Number.isFinite))
      throw Error('立绘姿态或参考视角不完整');
    cels.set('I00',views.slice(0,2));cels.set('I04',views.slice(2));
    $('cels').hidden=false;
    for(const b of $('cels').querySelectorAll('[data-cel]'))b.onclick=()=>showCel(b.dataset.cel);
    bindSolo();
    window.addEventListener('hashchange',openTake);
  }
  bindUI();
  openTake();
  resize();
  new ResizeObserver(resize).observe(canvas);
  waiting.hidden=true;
}

function unpack(source){
  const data=atob(source.textContent);
  source.remove();
  // Avoid materialising an array of boxed characters for the whole GLB.
  const bytes=new Uint8Array(data.length);
  for(let i=0;i<data.length;i++)bytes[i]=data.charCodeAt(i);
  return bytes.buffer;
}
async function loadCloth(){
  const source=$('cloth');
  if(!source)return null;
  const stream=new Response(unpack(source)).body.pipeThrough(new DecompressionStream('gzip'));
  return new Response(stream).json();
}
Promise.all([new GLTFLoader().parseAsync(unpack($('model')),''),loadCloth()]).then(([gltf,data])=>finish(gltf,data)).catch(err=>{
  waiting.hidden=false;waiting.textContent='模型读取失败：'+err.message;console.error(err);
});
