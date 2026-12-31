// One orthographic film gate. Only the camera moves; take data and materials
// are the ones in the embedded GLB, including any intentional outline meshes.
import {AmbientLight, AnimationMixer, Box3, DirectionalLight, Euler, LoadingManager,
  MathUtils, OrthographicCamera, Scene, Vector3, WebGLRenderer} from 'three';
import {GLTFLoader} from 'three/addons/loaders/GLTFLoader.js';

const $=id=>document.getElementById(id);
const canvas=document.querySelector('canvas');
const {name,views}=JSON.parse($('parameters').textContent);
const axes=['yaw','pitch','roll'];
const directions=[
  ['正面',0,0],['左侧',-90,0],['右侧',90,0],['背面',180,0],
  ['左斜',-45,0],['右斜',45,0],['俯视',0,28],['仰视',0,-28]
];
const degrees=Math.PI/180;
const wrap=value=>Math.abs(value)<=180?value:MathUtils.euclideanModulo(value+180,360)-180;
const tidy=value=>Number(value.toPrecision(8));

function fail(error){
  document.body.dataset.ready='false';
  canvas.hidden=true;
  $('message').hidden=false;
  $('message').textContent='观察镜：'+error.message;
  console.error(error);
}

async function readModel(){
  const source=$('model'), binary=atob(source.textContent);
  source.remove();
  const bytes=new Uint8Array(binary.length);
  for(let i=0;i<binary.length;i++)bytes[i]=binary.charCodeAt(i);
  const manager=new LoadingManager();
  let failed=false;
  manager.onError=()=>{failed=true;};
  manager.setURLModifier(url=>{
    if(!/^(blob|data):/i.test(url))throw Error('检测到外部资源');
    return url;
  });
  const model=await new GLTFLoader(manager).parseAsync(bytes.buffer,'');
  if(failed)throw Error('内嵌贴图读取失败');
  return model;
}

async function start(){
  $('name').textContent=name;
  document.title=name+' · 正交观察镜';
  const {scene:root,animations}=await readModel();
  const renderer=new WebGLRenderer({canvas,alpha:true,antialias:true,preserveDrawingBuffer:true});
  const camera=new OrthographicCamera(),scene=new Scene(),mixer=new AnimationMixer(root);
  scene.add(root);
  // Supply neutral light only if none was exported. Unlit has no light response.
  let lit=false;
  root.traverse(o=>{
    if(o.isLight)lit=true;
    if(o.isSkinnedMesh || o.morphTargetInfluences)o.frustumCulled=false;
  });
  if(!lit){
    const key=new DirectionalLight(0xffffff,.7);
    key.position.set(-.4,.8,.6);
    scene.add(new AmbientLight(0xffffff,1),key);
  }
  root.updateMatrixWorld(true);
  const box=new Box3().setFromObject(root,true);
  if(box.isEmpty())throw Error('默认场景中没有模型');
  const center=box.getCenter(new Vector3()), size=box.getSize(new Vector3());
  // Measure the file's default pose once, before selecting any action.
  const defaults={anchor:center.toArray().map(tidy),size:[1024,1024],
    span:tidy(1.12*Math.max(size.x,size.y,size.z)),yaw:0,pitch:0,roll:0,
    clip:animations.length?0:-1,t:0};
  const gl=renderer.getContext(), limit=gl.getParameter(gl.MAX_RENDERBUFFER_SIZE);
  const duration=clip=>animations[clip]?.duration??0;
  function checked(p){
    const v={...defaults};
    for(const k of Object.keys(v))if(p[k]!==undefined)v[k]=p[k];
    if(v.anchor.length!==3 || !v.anchor.every(Number.isFinite) ||
       !Number.isFinite(v.span) || v.span<=0)throw Error('锚点须为三个数，跨度须大于零');
    if(v.size.length!==2 || !v.size.every(x=>Number.isInteger(x)&&x>0&&x<=limit) ||
       v.size[0]*v.size[1]>16777216)throw Error('画幅超出可用范围');
    if(!Number.isInteger(v.clip) || v.clip< -1 || v.clip>=animations.length)
      throw Error('无此动作编号');
    if(!Number.isFinite(v.t)||v.t<0||v.t>duration(v.clip)+1e-6)throw Error('秒数超出动作范围');
    v.t=Math.min(v.t,duration(v.clip));
    for(const k of axes){
      if(!Number.isFinite(v[k]))throw Error('视角须为有限数');
      v[k]=wrap(v[k]);
    }
    return v;
  }
  function address(){
    const hash=new URLSearchParams(location.hash.slice(1)),p={};
    for(const k of [...axes,'span','clip','t'])if(hash.has(k))p[k]=Number(hash.get(k));
    if(hash.has('size'))p.size=hash.get('size').split('x').map(Number);
    if(hash.has('anchor'))p.anchor=hash.get('anchor').split(',').map(Number);
    return {...views[0],...p};
  }

  let v,action,ticket=0,previous=0;
  function record(){
    const fragment='anchor='+v.anchor.join(',')+'&size='+v.size.join('x')+
      ['span',...axes,'clip','t'].map(k=>'&'+k+'='+v[k]).join('');
    if(location.hash!=='#'+fragment)history.replaceState(null,'','#'+fragment);
  }
  function sample(t){
    v.t=t;
    if(action){
      // Absolute glTF seconds. In particular, the last clip key is not
      // silently wrapped to its first sample on a paused seek.
      action.time=t;
      mixer.update(0);
    }
    renderer.render(scene,camera);
    $('scrub').value=t;
    $('time').value=ticket?t.toFixed(3):String(t);
    canvas.dataset.state=JSON.stringify(v);
  }
  function pause(){
    if(!ticket)return;
    cancelAnimationFrame(ticket);ticket=0;
    $('play').textContent='播放';
    $('time').value=v.t;
    record();
  }
  function tick(now){
    const t=(v.t+Math.max(0,now-previous)/1000)%duration(v.clip);
    previous=now;sample(t);
    ticket=requestAnimationFrame(tick);
  }
  function show(settings,index=-1,live=false){
    const next=checked(settings);
    pause();
    if(next.clip!==v?.clip){
      action?.stop();
      action=next.clip<0?null:mixer.clipAction(animations[next.clip]).reset().play();
    }
    v=next;
    const [w,h]=v.size,ppm=Math.max(w,h)/v.span;
    if(canvas.width!==w || canvas.height!==h)renderer.setSize(w,h,false);
    if(gl.drawingBufferWidth!==w || gl.drawingBufferHeight!==h)throw Error('当前设备无法建立指定画幅');
    canvas.style.setProperty('--aspect',w/h);
    // World to eye is Rz(-roll) Rx(pitch) Ry(yaw). A Three camera stores
    // the inverse. No lookAt here: it would discard the calibrated roll.
    const pivot=new Vector3(...v.anchor);
    const distance=2*(pivot.distanceTo(center)+size.length()+v.span);
    camera.quaternion.setFromEuler(new Euler(v.pitch*degrees,v.yaw*degrees,-v.roll*degrees,'ZXY')).invert();
    camera.position.set(0,0,distance).applyQuaternion(camera.quaternion).add(pivot);
    Object.assign(camera,{left:-w/(2*ppm),right:w/(2*ppm),top:h/(2*ppm),bottom:-h/(2*ppm),
      near:0,far:2*distance});
    camera.updateProjectionMatrix();
    $('views').value=index;
    $('scale').textContent=w+' × '+h+'   /   '+tidy(ppm)+' px/m';
    for(const k of axes)$(k).value=$(k+'Range').value=v[k];
    for(const b of $('angles').children){
      const [,yaw,pitch]=directions[+b.value];
      b.setAttribute('aria-pressed',String(v.yaw===yaw && v.pitch===pitch && v.roll===0));
    }
    ['x','y','z'].forEach((k,i)=>$(k).value=v.anchor[i]);
    $('span').value=v.span;$('width').value=w;$('height').value=h;
    $('clip').value=v.clip;
    const end=duration(v.clip);
    $('duration').textContent=end?tidy(end)+' s':'静态';
    $('time').max=$('scrub').max=end;
    $('time').disabled=$('scrub').disabled=$('play').disabled=!end;
    sample(v.t);
    if(!live)record();
  }
  const edit=(change,live=false)=>show({...v,...change},-1,live);
  $('views').add(new Option('自定机位','-1'));
  $('views').options[0].disabled=true;
  views.forEach((p,i)=>{
    checked(p);
    $('views').add(new Option(p.name,i));
  });
  $('views').hidden=!views.length;
  $('views').onchange=e=>show(views[+e.target.value],+e.target.value);
  directions.forEach(([label,yaw,pitch],i)=>{
    const b=document.createElement('button');
    b.textContent=label;b.value=i;
    b.onclick=()=>edit({yaw,pitch,roll:0});
    $('angles').append(b);
  });
  for(const k of axes)$(k+'Range').oninput=e=>edit({[k]:e.target.valueAsNumber},true);
  document.querySelectorAll('input[type=range]').forEach(el=>{el.onchange=record;});
  document.querySelectorAll('input[type=number]').forEach(el=>{
    el.onfocus=pause;
    el.oninput=()=>el.setCustomValidity('');
    el.onkeydown=e=>{if(e.key==='Enter')el.blur();};
    el.onchange=()=>{
      const n=el.valueAsNumber,k=el.id;
      const val=id=>$(id).valueAsNumber;
      try {
        if(['x','y','z'].includes(k))edit({anchor:['x','y','z'].map(val)});
        else if(k==='width'||k==='height')edit({size:[val('width'),val('height')]});
        else edit({[k==='time'?'t':k]:n});
      }catch(e){
        el.value={...v,x:v.anchor[0],y:v.anchor[1],z:v.anchor[2],
          time:v.t,width:v.size[0],height:v.size[1]}[k];
        el.setCustomValidity(e.message);el.reportValidity();
      }
    };
  });
  $('clip').add(new Option('文件初始姿势',-1));
  animations.forEach((clip,i)=>$('clip').add(new Option(i+' · '+clip.name,i)));
  $('clip').disabled=!animations.length;
  $('clip').onchange=e=>{
    const clip=+e.target.value;
    edit({clip,t:Math.min(v.t,duration(clip))});
  };
  $('scrub').oninput=e=>edit({t:e.target.valueAsNumber},true);
  $('play').onclick=()=>{
    if(ticket)return pause();
    $('views').value=-1;
    previous=performance.now();
    $('play').textContent='暂停';
    ticket=requestAnimationFrame(tick);
  };
  document.addEventListener('visibilitychange',()=>{if(document.hidden)pause();});
  $('save').onclick=()=>{
    pause();
    const a=document.createElement('a');
    a.href=canvas.toDataURL();a.download=name+'-view.png';a.click();
  };

  let drag,wheel;
  canvas.onpointerdown=e=>{
    if(!e.isPrimary)return;
    pause();canvas.setPointerCapture(e.pointerId);
    drag={x:e.clientX,y:e.clientY,id:e.pointerId,pan:e.shiftKey,start:v};
  };
  canvas.onlostpointercapture=e=>{if(e.pointerId===drag?.id){drag=null;record();}};
  canvas.onpointermove=e=>{
    if(e.pointerId!==drag?.id)return;
    const d=Math.max(canvas.clientWidth,canvas.clientHeight);
    const dx=(e.clientX-drag.x)/d,dy=(e.clientY-drag.y)/d;
    if(drag.pan){
      const shift=new Vector3(-dx,dy,0).multiplyScalar(drag.start.span).applyQuaternion(camera.quaternion);
      edit({anchor:shift.add(new Vector3(...drag.start.anchor)).toArray().map(tidy)},true);
    }else edit({yaw:tidy(drag.start.yaw+dx*180),pitch:tidy(drag.start.pitch+dy*180)},true);
  };
  canvas.addEventListener('wheel',e=>{
    e.preventDefault();edit({span:tidy(v.span*Math.exp(MathUtils.clamp(e.deltaY*.001,-.5,.5)))},true);
    clearTimeout(wheel);wheel=setTimeout(record,120);
  },{passive:false});
  canvas.onkeydown=e=>{
    if(e.key===' '){e.preventDefault();$('play').click();}
    if(e.key==='Home')$('reset').click();
  };

  const home=views[0]??defaults;
  $('reset').onclick=()=>show(home,views.length?0:-1);
  window.onhashchange=()=>show(address());
  show(address(),!location.hash && views.length?0:-1);
  $('save').disabled=$('reset').disabled=false;
  document.querySelector('aside').inert=false;
  $('message').hidden=true;
  canvas.hidden=false;
  document.body.dataset.ready='true';
}
start().catch(fail);
