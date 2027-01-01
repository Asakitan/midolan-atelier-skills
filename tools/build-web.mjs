// The Pages source is docs/. Bundle locally so viewing needs no third-party scripts.
import { build } from 'esbuild';
import { readFile, writeFile } from 'node:fs/promises';
import { fileURLToPath } from 'node:url';

process.chdir(fileURLToPath(new URL('..', import.meta.url)));
await build({
  entryPoints: ['web/main.js'], outfile: 'docs/viewer.js',
  bundle: true, minify: true, format: 'iife', target: 'es2021', legalComments: 'inline',
  banner: { js: '/*! Midolan Atelier · Asakitan · MITNC-1.1 | Three.js · MIT | See NOTICE.txt */' },
});
const licenses = await Promise.all(['LICENSE', 'node_modules/three/LICENSE'].map(p => readFile(p, 'utf8')));
await writeFile('docs/NOTICE.txt', licenses.map((s, i) =>
  (i ? 'Three.js' : 'Midolan Atelier') + '\n\n' + s.trim().replace(/[ \t]+$/gm, '')
).join('\n\n--------------------\n\n') + '\n');
