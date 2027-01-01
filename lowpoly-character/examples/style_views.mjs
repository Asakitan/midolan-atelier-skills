// Companion to style_views.py. Neutral GLBs only; no interpolation or new geometry in the file.
import * as T from 'three';
import {GLTFLoader} from 'three/addons/loaders/GLTFLoader.js';
import {mergeVertices} from 'three/addons/utils/BufferGeometryUtils.js';

// v016b's original paper-ink pass (scripts/atelier/stage.mjs), without the
// player's pose editor, earlier models' fallback pens or animation mixer.
const sheets={Collar:1,Cuffs:2,Jabot:3,Skirt:4,Sleeves:5,Torso:6,Placket:7};
const noInk=new Set(['EyeLeft','EyeRight','Lashes','HairSilk']);
const legacyCore=new Set(['Face','Stroke.Face','Globe.R','Globe.L','Cornea.R','Cornea.L',
                          'Head','EyeLeft','EyeRight','Lashes']);
// Use original node names, not the period-stripped names in Object3D.
// head.Face has multiple primitives; head.Contour is its authored ink.
const glmCore=new Set(['head.Face','head.Contour','head.Eye.R','head.Eye.L']);
function paper(obj,name,pixel,renderer) {
  const {map,side}=obj.material;
  if(!map || side!==T.DoubleSide) throw Error('Expected the original opaque atlas');
  map.anisotropy=Math.min(8,renderer.capabilities.getMaxAnisotropy());
  obj.material=new T.MeshBasicMaterial({map,side});
  if(noInk.has(name))return;
  const {ink_width_grid:width,ink_color_linear:tint}=obj.userData;
  const {attributes:a,index}=obj.geometry;
  if(!(width>0) || tint?.length!==3 || a._ink?.itemSize!==1 || !obj.isSkinnedMesh)
    throw Error('Not the v016b paper-ink mesh: '+name);
  const raw=new T.BufferGeometry().setIndex(index);
  for(const k of ['position','skinIndex','skinWeight'])raw.setAttribute(k,a[k]);
  raw.setAttribute('pressure',a._ink);
  const geom=mergeVertices(raw,1e-7);
  geom.computeVertexNormals();
  const pen=new T.ShaderMaterial({
    side:T.BackSide,
    uniforms:{pixel,width:{value:width},tint:{value:new T.Color().fromArray(tint)}},
    vertexShader:`
      #include <skinning_pars_vertex>
      uniform float pixel,width;
      attribute float pressure;
      void main(){
        #include <beginnormal_vertex>
        #include <skinbase_vertex>
        #include <skinnormal_vertex>
        #include <begin_vertex>
        #include <skinning_vertex>
        vec4 p=modelViewMatrix*vec4(transformed,1.);
        vec3 n=normalMatrix*objectNormal;
        float floorPx=mix(1.28,.96,smoothstep(.0025,.0055,pixel));
        float density=clamp(.002/pixel,floorPx,4.);
        float w=pixel*min(2.40,width*pressure*density);
        p.xy+=w*n.xy;
        p.z+=w*min(n.z,0.)-.000045;
        gl_Position=projectionMatrix*p;
      }`,
    fragmentShader:`
      uniform vec3 tint;
      void main(){
        gl_FragColor=vec4(tint,1.);
        #include <colorspace_fragment>
      }`
  });
  const hull=new T.SkinnedMesh(geom,pen);
  hull.bind(obj.skeleton,obj.bindMatrix);
  const stencilRef=sheets[name];
  if(stencilRef){
    Object.assign(obj.material,{stencilWrite:true,stencilRef,stencilFunc:T.AlwaysStencilFunc,
                                stencilZPass:T.ReplaceStencilOp});
    Object.assign(pen,{stencilWrite:true,stencilRef,stencilFunc:T.NotEqualStencilFunc,stencilWriteMask:0});
    hull.renderOrder=1;
  }
  hull.frustumCulled=false;
  obj.add(hull);
}

window.loadStudy=async ({bytes,edition,count})=>{
  const manager=new T.LoadingManager();
  manager.setURLModifier(url=>{
    if(!url.startsWith('blob:')&&!url.startsWith('data:'))throw Error('Not embedded');
    return url;
  });
  const {scene,parser}=await new GLTFLoader(manager).parseAsync(
    Uint8Array.from(atob(bytes),c=>c.charCodeAt(0)).buffer,'');
  const renderer=new T.WebGLRenderer({alpha:true,antialias:true,stencil:true,preserveDrawingBuffer:true});
  const gl=renderer.getContext(),camera=new T.OrthographicCamera(),pixel={value:0};
  const roots=new Map(),primitives=[];
  scene.traverse(obj=>{
    const id=parser.associations.get(obj)?.nodes;
    if(id!==undefined && parser.json.nodes[id].mesh!==undefined)roots.set(obj,parser.json.nodes[id].name);
    if(obj.isMesh){
      obj.frustumCulled=false;
      primitives.push(obj);
    }
  });
  if(roots.size!==count || !gl.getContextAttributes().antialias) throw Error('Mesh count or MSAA mismatch');
  const core=edition==='Z'?glmCore:legacyCore;
  const retained=[...roots.values()].filter(n=>core.has(n));
  if(edition==='Z' && new Set(retained).size!==core.size)throw Error('Incomplete GLM face');
  if(edition==='M')for(const [obj,name]of roots)paper(obj,name,pixel,renderer);
  else if(primitives.some(p=>!p.material.isMeshBasicMaterial))throw Error('Expected unlit colour and ink');
  if(edition==='Z')for(const p of primitives){
    if(p.material.map)p.material.map.anisotropy=Math.min(8,renderer.capabilities.getMaxAnisotropy());
  }
  window.studyFrame=({mode,size,angles,center,span})=>{
    const [w,h]=size,[a,b,c]=angles.map(n=>n*Math.PI/180);
    if(renderer.domElement.width!==w || renderer.domElement.height!==h)renderer.setSize(w,h,false);
    for(const [obj,name]of roots)obj.visible=mode!=='bare'||core.has(name);
    const d=.5*span;
    Object.assign(camera,{left:-d*w/h,right:d*w/h,top:d,bottom:-d,near:.01,far:10});
    camera.quaternion.setFromEuler(new T.Euler(b,a,-c,'ZXY')).invert();
    camera.position.set(0,0,5).applyQuaternion(camera.quaternion).add(new T.Vector3(...center));
    camera.updateProjectionMatrix();
    pixel.value=span/h;
    renderer.render(scene,camera);
    const png=renderer.domElement.toDataURL('image/png').split(',')[1];
    return {png,error:gl.getError(),size:[gl.drawingBufferWidth,gl.drawingBufferHeight],
            triangles:renderer.info.render.triangles,draws:renderer.info.render.calls};
  };
  return {three:T.REVISION,meshes:roots.size,primitives:primitives.length,msaa:gl.getParameter(gl.SAMPLES),
          core:retained};
};
