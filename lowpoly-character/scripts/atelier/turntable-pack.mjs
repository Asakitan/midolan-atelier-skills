// One self-contained, no-network inspector. The embedded GLB is the actual delivery.
import {readFile,writeFile} from 'node:fs/promises';
import {fileURLToPath} from 'node:url';
import {resolve,basename} from 'node:path';
import {createRequire} from 'node:module';
const {build}=createRequire(resolve('package.json'))('esbuild');

const here=fileURLToPath(new URL('.',import.meta.url));
const model=process.argv[2];
if(!model || !/\.glb$/i.test(model)) throw Error('Expected a versioned GLB');
const [page,mesh,license,app] = await Promise.all([
  readFile(resolve(here,'turntable.html'),'utf8'),
  readFile(model),
  readFile(resolve('node_modules/three/LICENSE'),'utf8'),
  build({stdin:{contents:await readFile(resolve(here,'turntable.mjs'),'utf8'),resolveDir:process.cwd(),sourcefile:'turntable.mjs'},bundle:true,platform:'browser',
    format:'iife',minify:true,write:false,legalComments:'inline',target:'es2021'})
]);
if(mesh.toString('ascii',0,4)!=='glTF'||mesh.readUInt32LE(8)!==mesh.length)
  throw Error('GLB header does not match file');
const out = model.replace(/\.glb$/i,'.html');
const html=page.replace('VERSION',()=>basename(model,'.glb').split('_').pop())
  .replace('<!--LICENSE-->',()=>'<!--\n'+license+'\n-->')
  .replace('BINARY',()=>mesh.toString('base64'))
  .replace('JAVASCRIPT',()=>app.outputFiles[0].text.replace(/<\/script/gi,'<\\/script'));
await writeFile(out,html);
console.log(out,mesh.length,'GLB bytes;',Buffer.byteLength(html),'total bytes');
