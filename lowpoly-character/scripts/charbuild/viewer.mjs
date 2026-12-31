// Run from the package root (or a project with Three and esbuild installed).
import {readFile, writeFile, mkdir} from 'node:fs/promises';
import {basename, dirname, extname, resolve} from 'node:path';
import {createRequire} from 'node:module';

const [input,output,flag,shots,...extra]=process.argv.slice(2);
if(!/\.glb$/i.test(input) || !/\.html$/i.test(output) || extra.length ||
   (flag!==undefined && (flag!=='--views' || !shots))) {
  throw Error('Usage: node viewer.mjs INPUT.glb OUTPUT.html [--views VIEWS.json]');
}
const require=createRequire(resolve('package.json'));
const {build}=require('esbuild');
const source=name=>readFile(new URL(name,import.meta.url),'utf8');
const [bytes,page,client,license,presets]=await Promise.all([
  readFile(input),source('viewer.html'),source('viewer-client.mjs'),
  readFile(resolve(dirname(require.resolve('three')),'../LICENSE'),'utf8'),
  shots ? readFile(shots,'utf8') : '[]'
]);

// Do not copy a broken or externally dependent glTF into a "standalone" page.
if(bytes.length<20 || bytes.toString('ascii',0,4)!=='glTF' ||
   bytes.readUInt32LE(4)!==2 || bytes.readUInt32LE(8)!==bytes.length ||
   bytes.toString('ascii',16,20)!=='JSON') throw Error('Expected a GLB 2.0 file');
const n=bytes.readUInt32LE(12);
if(n%4 || n+20>bytes.length)throw Error('Invalid GLB JSON chunk');
const doc=JSON.parse(bytes.toString('utf8',20,20+n));
if(doc.asset?.version!=='2.0' || !doc.scenes?.length)throw Error('No glTF 2.0 scene');
for(const entry of [...(doc.buffers||[]),...(doc.images||[])]) {
  if(entry.uri!==undefined && !/^data:/i.test(entry.uri))
    throw Error('Embed all images and buffers in the GLB first');
}

const views=JSON.parse(presets.replace(/^\uFEFF/,''));
const tuple=(a,k)=>Array.isArray(a) && a.length===k && a.every(Number.isFinite);
if(!Array.isArray(views))throw Error('Expected a JSON array of views');
for(const [i,v] of views.entries()){
  if(!v || typeof v.name!=='string' || !v.name.trim() ||
     (v.anchor!==undefined && !tuple(v.anchor,3)) ||
     (v.size!==undefined && !(tuple(v.size,2) && v.size.every(x=>Number.isInteger(x)&&x>0) &&
       v.size[0]*v.size[1]<=16777216)) ||
     (v.span!==undefined && !(Number.isFinite(v.span) && v.span>0)) ||
     (v.clip!==undefined && !(Number.isInteger(v.clip) && v.clip>=-1 && v.clip<(doc.animations?.length??0))) ||
     (v.t!==undefined && !(Number.isFinite(v.t) && v.t>=0)) ||
     ['yaw','pitch','roll'].some(k=>v[k]!==undefined && !Number.isFinite(v[k])))
    throw Error('Invalid view at index '+i);
}

const app=await build({
  stdin:{contents:client,sourcefile:'viewer-client.mjs',resolveDir:process.cwd()},
  bundle:true,platform:'browser',format:'iife',target:'es2021',write:false,
  charset:'utf8',minify:true,legalComments:'inline'
});
const labels={name:basename(input,extname(input)),views};
const chunks={
  LICENSE:license,MODEL:bytes.toString('base64'),
  PARAMS:JSON.stringify(labels).replace(/</g,'\\u003c'),
  SCRIPT:app.outputFiles[0].text.replace(/<\/script/gi,'<\\/script')
};
const html=page.replace(/@@(LICENSE|PARAMS|MODEL|SCRIPT)@@/g,(_,key)=>chunks[key]);
await mkdir(dirname(output),{recursive:true});
await writeFile(output,html,{flag:'wx'});
console.log(output,bytes.length,'GLB bytes;',views.length,'views;',Buffer.byteLength(html),'HTML bytes');
