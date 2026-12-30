// Run from the project with Three.js and esbuild installed. Nothing is fetched at runtime.
import {readFile, writeFile} from 'node:fs/promises';
import {createRequire} from 'node:module';
import {basename, resolve} from 'node:path';
import {gzipSync} from 'node:zlib';

const [, , model, output] = process.argv;
if(!model || !/\.glb$/i.test(model))throw Error('Usage: node stage-pack.mjs MODEL.glb [OUT.html]');
const out=output || model.replace(/\.glb$/i,'.html');
if(!/\.html$/i.test(out))throw Error('Expected an HTML output path');
const {build}=createRequire(resolve('package.json'))('esbuild');
const source=name=>readFile(new URL(name,import.meta.url),'utf8');
const [page, code, glb, license]=await Promise.all([
  source('stage.html'), source('stage.mjs'), readFile(model), readFile('node_modules/three/LICENSE','utf8')
]);
if(glb.toString('ascii',0,4)!=='glTF' || glb.readUInt32LE(8)!==glb.length)
  throw Error('Invalid GLB header');
const data=JSON.parse(glb.toString('utf8',20,20+glb.readUInt32LE(12)));
if([...data.buffers,...data.images].some(item=>item.uri && !item.uri.startsWith('data:')))
  throw Error('The offline stage requires an embedded mesh and textures');
const takes=['Idle','Wave','Peace','Step'];
const kinetic=data.nodes.some(n=>n.extras?.kinetic_version===15) ||
  data.animations?.some(a=>['Walk','Run','Turn'].includes(a.name));
if(kinetic)takes.push('Walk','Run','Turn');
for(const name of takes)
  if(!data.animations?.some(a=>a.name===name))throw Error('Missing clip: '+name);

// A v013 GLB has no cuff cage. It stays self-contained without a sidecar.
async function packCloth() {
  const names=new Set(data.nodes.map(n=>n.name).filter(name=>/^(Skirt(Upper|Mid|Hem)|Cuff(Mid|Edge))\./.test(name)));
  if(!kinetic && !names.has('CuffEdge.00.L'))return '';
  if(kinetic)for(const node of data.nodes) {
    if(/^Hair(Nape|Upper|Middle|Tail|(Sweep|Tip|Temple)\.[LR])$/.test(node.name))names.add(node.name);
  }
  const path=model.replace(/\.glb$/i,'_cloth.json');
  const {bones,fps,moves,parents,travel,heading,plant}=JSON.parse(await readFile(path,'utf8'));
  if(fps!==30 || names.size!==(kinetic?66:56) || bones.length!==names.size ||
     new Set(bones).size!==bones.length || !bones.every(name=>names.has(name)))
    throw Error('Cloth rig does not match GLB: '+path);
  const packed={bones,fps,moves:{}};
  if(kinetic) {
    // Parent indices refer to the sidecar order, not to GLB joint indices.
    const upstream=new Map();
    for(const node of data.nodes)for(const child of node.children||[])
      upstream.set(data.nodes[child].name,node.name);
    if(parents?.length!==bones.length ||
       bones.some((name,i)=>parents[i]!==bones.indexOf(upstream.get(name))))
      throw Error('Cloth hierarchy does not match GLB: '+path);
    Object.assign(packed,{parents,travel:{},heading:{},plant:{}});
  }
  for(const take of takes) {
    const frames=moves[take];
    if(frames?.length!==121 || frames.some(frame=>frame.length!==bones.length ||
       frame.some(d=>d.length!==3 || !d.every(Number.isFinite))))
      throw Error('Invalid cloth displacements: '+take);
    packed.moves[take]=frames;
    if(kinetic) {
      const valid=(values,test)=>values?.length===121 && values.every(test);
      if(!valid(travel[take],Number.isFinite) || !valid(heading[take],Number.isFinite) ||
         !valid(plant[take],pair=>pair.length===2 && pair.every(x=>typeof x==='boolean')))
        throw Error('Invalid gait samples: '+take);
      packed.travel[take]=travel[take];
      packed.heading[take]=heading[take];
      packed.plant[take]=plant[take];
    }
  }
  const bytes=gzipSync(JSON.stringify(packed),{level:9});
  return '<script type="application/octet-stream" id="cloth">'+bytes.toString('base64')+'</script>';
}
const cloth=await packCloth();
const bundle=await build({stdin:{contents:code,resolveDir:process.cwd(),sourcefile:'stage.mjs'},
  platform:'browser',format:'iife',bundle:true,write:false,minify:true,legalComments:'inline',target:'es2021'});
const version=basename(model).replace(/\.glb$/i,'').split('_').pop().replace(/[^\w.-]/g,'');
const html=page.replace('VERSION',()=>version)
  .replace('<!--LICENSE-->',()=>'<!--\n'+license+'\n-->\n'+cloth)
  .replace('BINARY',()=>glb.toString('base64'))
  .replace('JAVASCRIPT',()=>bundle.outputFiles[0].text.replace(/<\/script/gi,'<\\/script'));
await writeFile(out,html);
console.log(out,glb.length,'GLB bytes;',Buffer.byteLength(html),'total bytes');
