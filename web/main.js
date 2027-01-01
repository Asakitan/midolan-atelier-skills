import { OrthographicCamera, Vector3, WebGLRenderer } from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { makeOrbit } from './orbit.js';
import { makeRig } from './rig.js';
import { prepareSurfaces } from './surfaces.js';

const $ = id => document.getElementById(id);
const canvas = $('scene'), timeline = $('timeline');
const cast = [...$('people').children];
const roman = { midolan: 'MIDOLAN', gentian: 'GEN', reen: 'YUJI', glm: 'NOCTURNE' };
$('total').textContent = String(cast.length).padStart(2, '0');
const camera = new OrthographicCamera();
const headPosition = new Vector3(), rootPosition = new Vector3();
let renderer, orbit, request, model, action, expression;
let playing = !matchMedia('(prefers-reduced-motion: reduce)').matches;
let spinning = false, speed = 1, elapsed = 0, last = 0;
// A finite half-turn ends facing the other way. Remember its loop setting
// separately so inspecting the landing doesn't change the walk cycle.
const repeat = { cycle: true, turn: false };
let dirty = false, poseChanged = false;

function press(button, yes) {
  button.setAttribute('aria-pressed', String(yes));
}
function select(group, key, value) {
  for (const button of $(group).children) press(button, button.dataset[key] === value);
}
function icon(button, name, text) {
  button.querySelector('use').setAttribute('href', '#i-' + name);
  button.title = text;
  button.setAttribute('aria-label', text);
}

function eyeIcon(id) {
  const paths = {
    open: '<path d="M1 7Q6 2 11 6"/><ellipse fill="currentColor" stroke="none" cx="6" cy="8" rx="2.4" ry="3.4"/>',
    soft: '<path d="M1 8Q6 6 11 7"/><path fill="currentColor" d="M4 8q2 5 4-.5"/>',
    closed: '<path d="M1 8Q6 12 11 8l1-1"/>',
  };
  if (id === 'happy' || id === 'smile') {
    const eyes = id === 'happy' ? '<path d="M2 9Q7 1 12 9M20 9Q25 1 30 9"/>'
      : '<g transform="scale(.9)">' + paths.open + '<g transform="translate(22)">' + paths.open + '</g></g>';
    return '<svg aria-hidden="true" viewBox="0 0 32 20">' + eyes
      + '<path d="M11 13Q16 14 21 13Q16 23 11 13Z"/></svg>';
  }
  const eye = side => {
    if (id === 'wink-' + side) return paths.closed;
    if (id.startsWith('look')) return paths.open.replace('cx="6"', id === 'look-l' ? 'cx="8"' : 'cx="4"');
    return paths[id] || paths.open;
  };
  const shape = id === 'auto'
    ? '<path d="M14 1Q14 9 6 10Q14 11 14 19Q15 11 22 10Q15 9 14 1ZM24 1v6m-3-3h6"/>'
    : '<g transform="translate(1 2)">' + eye('r') + '</g><g transform="translate(18 2)">' + eye('l') + '</g>';
  return '<svg aria-hidden="true" viewBox="0 0 32 20">' + shape + '</svg>';
}
function choices(group, items, click) {
  $(group).replaceChildren(...items.map(item => {
    const button = document.createElement('button');
    button.dataset.id = item.id;
    if (group === 'expressions') button.innerHTML = eyeIcon(item.id);
    button.append(item.label);
    button.onclick = () => click(item);
    return button;
  }));
}

function setLook(id) {
  expression = id;
  canvas.dataset.expression = id;
  select('expressions', 'id', id);
  poseChanged = true;
}
function updatePlay() {
  press($('loop'), repeat[action?.repeatMode ?? 'cycle']);
  for (const control of [timeline, $('play'), $('speed'), $('loop')]) control.disabled = !action?.duration;
  if (playing && action?.duration) icon($('play'), 'pause', '暂停');
  else icon($('play'), 'play', '播放');
}
function seek(time) {
  elapsed = time;
  timeline.value = time;
  timeline.style.setProperty('--at', 100 * time / (action.duration || 1) + '%');
  $('time').value = action.duration ? time.toFixed(2) + ' / ' + action.duration.toFixed(2) : '定格';
  poseChanged = true;
}
function activate(clip, play = true) {
  const still = ['I00', 'I04'].includes(clip.id);
  const halfTurn = model.root && (clip.id === 'Turn' || clip.id === 'Arrival');
  if (model.root) model.scene.rotation.y = 0;
  action = { ...clip, duration: still ? 0 : clip.duration, repeatMode: halfTurn ? 'turn' : 'cycle' };
  canvas.dataset.action = action.id;
  select('actions', 'id', action.id);
  $('current').textContent = action.label.split(' ·')[0];
  timeline.max = action.duration || 1;
  // An explicit wink or glance would otherwise be masked by a previous lid override.
  setLook('auto');
  seek(0);
  playing = play;
  last = 0;
  updatePlay();
}
function spin(on) {
  spinning = on;
  press($('spin'), on);
}
function cameraChanged() {
  dirty = true;
  const { frame, yaw, pitch, zoom } = orbit.state;
  $('stage').toggleAttribute('data-close', zoom > 1.25);
  $('stage').dataset.frame = frame;
  select('frames', 'frame', frame);
  select('stageAngles', 'angle', pitch ? '' : String(yaw));
}
function draw(now) {
  const dt = last ? Math.min(.15, (now - last) / 1000) : 0;
  last = now;
  if (!model || document.hidden) return;
  if (playing && action.duration && dt > 0) {
    const next = elapsed + dt * speed;
    if (next < action.duration) seek(next);
    else if (!repeat[action.repeatMode]) {
      playing = false;
      updatePlay();
      seek(action.duration);
    } else {
      // GLM's two authored 180° takes are not periodic in world space.
      // Carry their heading across the boundary. Root translation is
      // already tracked by the camera; never invert the pose or the view.
      if (action.repeatMode === 'turn') {
        model.scene.rotation.y = model.scene.rotation.y === 0 ? Math.PI : 0;
      }
      seek(next % action.duration);
    }
  }
  if (spinning) orbit.angle(orbit.state.yaw + 24 * dt, orbit.state.pitch);
  if (poseChanged) model.rig.sample(action.id, elapsed, expression);
  if (!dirty && !poseChanged) return;
  orbit.focusOn(model.head.getWorldPosition(headPosition), model.root?.getWorldPosition(rootPosition));
  model.surfaces.setPixel((camera.top - camera.bottom) / canvas.height);
  renderer.render(model.scene, camera);
  dirty = poseChanged = false;
}
function resize() {
  const w = canvas.clientWidth, h = canvas.clientHeight;
  if (!w || !h) return;
  const ratio = Math.min(Math.max(1.5, devicePixelRatio), 2, Math.sqrt(3200000 / (w * h)));
  renderer.setSize(Math.round(w * ratio), Math.round(h * ratio), false);
  orbit.resize(w, h);
}

async function readModel(id, signal) {
  const response = await fetch('assets/' + id + '.glb.gz', { signal });
  if (!response.ok) throw Error('HTTP ' + response.status);
  const size = Number(response.headers.get('Content-Length'));
  const chunks = [], reader = response.body.getReader();
  let doneBytes = 0;
  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    chunks.push(value);
    doneBytes += value.length;
    if (size && !signal.aborted) $('meter').value = Math.min(.94, .94 * doneBytes / size);
  }
  signal.throwIfAborted();
  $('status').textContent = '正在准备材质和骨骼…';
  // Some static hosts send Content-Encoding: gzip; fetch then returns raw glTF.
  const blob = new Blob(chunks);
  const prefix = new Uint8Array(await blob.slice(0, 2).arrayBuffer());
  if (prefix[0] === 31 && prefix[1] === 139) {
    return new Response(blob.stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer();
  }
  return blob.arrayBuffer();
}
function release() {
  model?.rig.dispose();
  model?.surfaces.dispose();
  model = action = null;
  renderer.renderLists.dispose();
  renderer.clear();
  delete canvas.dataset.model;
}
function fail(message) {
  $('load').hidden = $('retry').hidden = false;
  $('meter').hidden = true;
  $('status').textContent = message;
}
async function choose(person) {
  const { id } = person.dataset;
  if (document.body.dataset.person === id && model) return;
  request?.abort();
  request = new AbortController();
  const { signal } = request;
  release();
  spin(false);
  updatePlay();
  orbit.select(id);
  document.body.dataset.person = id;
  history.replaceState(null, '', '#' + id);
  select('people', 'id', id);
  $('personName').textContent = person.textContent;
  $('number').textContent = String(cast.indexOf(person) + 1).padStart(2, '0');
  $('roman').textContent = roman[id];
  $('load').hidden = $('meter').hidden = false;
  $('meter').removeAttribute('value');
  $('retry').hidden = true;
  $('status').textContent = '正在载入' + person.textContent + '…';
  $('actions').replaceChildren();
  $('expressions').replaceChildren();
  $('scope').textContent = id === 'midolan' ? '全身 · 7 动作 / 2 定格'
    : id === 'glm' ? '全身与眼神 · 8 动作' : '头部与眼睛 · 身体静止';
  $('current').textContent = '—';
  $('time').value = '—';
  timeline.value = 0;
  timeline.style.setProperty('--at', '0%');
  let surfaces;
  try {
    const bytes = await readModel(id, signal);
    signal.throwIfAborted();
    const gltf = await new GLTFLoader().parseAsync(bytes, '');
    surfaces = prepareSurfaces(gltf, signal.aborted ? null : id, renderer);
    if (signal.aborted) return surfaces.dispose();
    const rig = makeRig(gltf, id);
    let head, root;
    gltf.scene.traverse(obj => {
      if (!obj.isBone) return;
      if (obj.userData.name === 'Head') head = obj;
      if (id === 'glm' && obj.userData.name === 'Root') root = obj;
    });
    model = { scene: gltf.scene, head, root, rig, surfaces };
    choices('actions', rig.actions, a => activate(a));
    choices('expressions', rig.expressions, e => setLook(e.id));
    // Open on GLM's signature gesture. An explicit action selection still
    // starts at the beginning so the complete hand motion can be inspected.
    if (id === 'glm') {
      activate(rig.actions.find(a => a.id === 'Heart'), playing);
      seek(1.65);
    } else activate(rig.actions[0], playing);
    draw(performance.now());
    canvas.dataset.model = id;
    $('load').hidden = true;
  } catch (error) {
    if (signal.aborted) return;
    if (model) release();
    else surfaces?.dispose();
    console.error(error);
    fail('模型载入失败，请检查网络或浏览器版本。');
  }
}
function fromLink() {
  return cast.find(button => button.dataset.id === location.hash.slice(1)) || cast[0];
}
function step(direction) {
  choose(cast[(cast.indexOf(fromLink()) + direction + cast.length) % cast.length]);
}
function focusMode() {
  const on = document.body.classList.toggle('focus');
  press($('focus'), on);
  icon($('focus'), on ? 'exit' : 'enter', on ? '退出专注模式' : '专注模式');
}
function bind() {
  for (const button of cast) button.onclick = () => choose(button);
  $('prev').onclick = () => step(-1);
  $('next').onclick = () => step(1);
  window.onhashchange = () => choose(fromLink());
  $('retry').onclick = () => choose(fromLink());
  $('focus').onclick = focusMode;
  $('spin').onclick = () => spin(!spinning);
  canvas.addEventListener('pointerdown', () => spin(false));
  $('plus').onclick = () => orbit.zoomBy(1.25);
  $('minus').onclick = () => orbit.zoomBy(.8);
  $('reset').onclick = () => { spin(false); orbit.reset(); };
  for (const b of $('stageAngles').children) b.onclick = () => { spin(false); orbit.angle(+b.dataset.angle); };
  for (const b of $('frames').children) b.onclick = () => orbit.frame(b.dataset.frame);
  $('play').onclick = () => {
    if (elapsed >= action.duration) seek(0);
    playing = !playing;
    updatePlay();
  };
  timeline.oninput = () => { playing = false; updatePlay(); seek(+timeline.value); };
  $('speed').onclick = () => {
    const speeds = [1, 1.5, 2, .25, .5];
    speed = speeds[(speeds.indexOf(speed) + 1) % speeds.length];
    $('speed').textContent = speed + '×';
  };
  $('loop').onclick = () => {
    const key = action.repeatMode;
    press($('loop'), repeat[key] = !repeat[key]);
  };
  window.addEventListener('keydown', event => {
    if ($('tips').open || event.ctrlKey || event.metaKey || event.altKey) return;
    if (event.target === timeline && event.key !== 'Escape') return;
    if (event.key === ' ' && event.target.matches('button:focus-visible')) return;
    const { yaw, pitch } = orbit.state;
    const keys = {
      ' ': () => $('play').click(), '+': $('plus').onclick, '=': $('plus').onclick, '-': $('minus').onclick,
      Home: $('reset').onclick, Escape: () => { if (document.body.classList.contains('focus')) focusMode(); },
      ArrowLeft: () => orbit.angle(yaw - 10, pitch), ArrowRight: () => orbit.angle(yaw + 10, pitch),
      ArrowUp: () => orbit.angle(yaw, pitch - 10), ArrowDown: () => orbit.angle(yaw, pitch + 10),
    };
    if (Object.hasOwn(keys, event.key)) {
      event.preventDefault();
      if (event.key.startsWith('Arrow')) spin(false);
      keys[event.key]();
    }
  });
  document.addEventListener('visibilitychange', () => { last = 0; });
  new ResizeObserver(resize).observe(canvas);
  canvas.addEventListener('webglcontextrestored', () => { dirty = true; });
}
$('help').onclick = () => $('tips').showModal();
$('retry').onclick = () => location.reload();
try {
  renderer = new WebGLRenderer({ canvas, alpha: true, antialias: true, stencil: true });
  orbit = makeOrbit(canvas, camera, cameraChanged);
  bind();
  resize();
  renderer.setAnimationLoop(draw);
  choose(fromLink());
} catch (error) {
  console.error(error);
  fail('需要支持 WebGL 2 的浏览器，请启用硬件加速或查看例图库。');
}
