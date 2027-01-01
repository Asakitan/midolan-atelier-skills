import { Euler, MathUtils, Vector3 } from 'three';

// Metres, +X right, +Y up, +Z near. Include hair tips and ink,
// not just the cap-to-sole ruler. Radius is max hypot(x,z-pivotZ) over
// the actual vertices, so a narrow viewport still fits during a full turn.
const subjects = {
  midolan: { bottom: 0, top: 1.72999, pivotZ: -.07, radius: .525,
    eyeY: 1.472103, chin: .089965, headY: 1.38, headZ: -.002 },
  gentian: { bottom: -1.44391, top: .22450, pivotZ: -.035, radius: .475,
    eyeY: 0, chin: .071692, headY: -.063120, headZ: 0 },
  reen: { bottom: -1.31583, top: .28369, pivotZ: -.035, radius: .346,
    eyeY: 0, chin: .072919, headY: -.065933, headZ: 0 },
  // Full motion envelope about Root (not the bind pose): the raised ear
  // reaches 1.679 m in Heart, the fox tail sweeps a 0.658 m radius in Turn.
  glm: { bottom: 0, top: 1.684, pivotZ: 0, radius: .66,
    eyeY: 1.431677, headY: 1.374, headZ: .012 },
};

export function makeOrbit(canvas, camera, onChange) {
  let subject = subjects.midolan, mode = 'full';
  let yaw = 0, pitch = 0, zoom = 1;
  let width = canvas.clientWidth || 1, height = canvas.clientHeight || 1;
  const target = new Vector3(), pan = new Vector3(), follow = new Vector3(), travel = new Vector3();
  const rotation = new Euler(0, 0, 0, 'ZXY');
  const pointers = new Map();

  function position() {
    camera.position.set(0, 0, 5).applyQuaternion(camera.quaternion).add(target).add(pan);
    camera.position.add(mode === 'full' ? travel : follow);
    camera.updateMatrixWorld();
  }

  function update(notify = true) {
    const { bottom, top, pivotZ, radius, eyeY, chin } = subject;
    const body = top - bottom, aspect = width / height;
    let span;
    if (subject === subjects.glm && mode !== 'full') {
      // The moving ears fit a 22 cm ball swept over a horizontal 6 cm
      // disc. Its vertical span gains 12|sin(pitch)| cm; no dependence
      // on pose or yaw, so turning and walking never pump the framing.
      const face = mode === 'face';
      const tilt = Math.abs(Math.sin(MathUtils.degToRad(pitch)));
      span = face ? Math.max(.44 + .12 * tilt, .49 / aspect) : Math.max(.91, .79 / aspect);
      target.set(0, eyeY + (face ? .059 : -.172 - .32 * (span - .91)), 0);
    } else if (mode === 'face') {
      // Match the registered face view on square canvases; keep the eye
      // datum at the same screen height across portraits.
      span = chin * Math.max(4.15, 3.9 / aspect);
      target.set(0, eyeY + span * (.65 / 4.15), .10 * chin);
    } else if (mode === 'bust') {
      span = body * Math.max(.54, .32 / aspect);
      target.set(0, top - .435 * span, 0);
    } else {
      span = Math.max(body / .89, 2.1 * radius / aspect);
      target.set(0, (top + bottom) / 2, pivotZ);
    }
    const d = span / (2 * zoom);
    Object.assign(camera, { left: -d * aspect, right: d * aspect, top: d,
      bottom: -d, zoom: 1, near: .01, far: 10 });
    camera.updateProjectionMatrix();
    rotation.set(MathUtils.degToRad(pitch), MathUtils.degToRad(yaw), 0);
    camera.quaternion.setFromEuler(rotation).invert();
    position();
    if (notify) onChange();
  }

  function frame(name) {
    mode = name;
    pan.set(0, 0, 0);
    zoom = 1;
    update();
  }

  function reset() {
    yaw = pitch = 0;
    frame('full');
  }

  function angle(yawDeg, pitchDeg = 0) {
    yaw = MathUtils.euclideanModulo(yawDeg, 360);
    if (yaw > 180) yaw -= 360;
    pitch = MathUtils.clamp(pitchDeg, -90, 90);
    update();
  }

  // The same world point should move from (x,y) to (x+dx,y+dy).
  // CSS pixels, not drawing-buffer pixels: independent of display density.
  function transform(factor, x, y, dx = 0, dy = 0) {
    const next = MathUtils.clamp(zoom * factor, .5, 12);
    const unit = (camera.top - camera.bottom) / height;
    const scaled = unit * zoom / next;
    pan.add(new Vector3(x * (unit - scaled) - dx * scaled,
      -y * (unit - scaled) + dy * scaled, 0).applyQuaternion(camera.quaternion));
    zoom = next;
    update();
  }

  function anchor(factor, x, y, dx, dy) {
    const rect = canvas.getBoundingClientRect();
    transform(factor, x - rect.left - rect.width / 2, y - rect.top - rect.height / 2, dx, dy);
  }

  function wheel(event) {
    event.preventDefault();
    const unit = event.deltaMode === 1 ? 16 : event.deltaMode === 2 ? height : 1;
    anchor(Math.exp(-event.deltaY * unit * .0015), event.clientX, event.clientY);
  }

  function down(event) {
    if (pointers.size >= 2) return;
    canvas.setPointerCapture(event.pointerId);
    pointers.set(event.pointerId, event);
  }

  function move(event) {
    const previous = pointers.get(event.pointerId);
    if (!previous) return;
    const x = previous.clientX, y = previous.clientY;
    const dx = event.clientX - x, dy = event.clientY - y;
    pointers.set(event.pointerId, event);
    if (pointers.size === 2) {
      const [a, b] = pointers.values();
      const other = a === event ? b : a;
      const ox = other.clientX, oy = other.clientY;
      const oldDist = Math.max(1, Math.hypot(x - ox, y - oy));
      const newDist = Math.max(1, Math.hypot(x + dx - ox, y + dy - oy));
      anchor(newDist / oldDist, (x + ox) / 2, (y + oy) / 2, dx / 2, dy / 2);
    } else if (event.shiftKey || (event.buttons & 6)) {
      transform(1, 0, 0, dx, dy);
    } else {
      const speed = 180 / Math.min(width, height);
      angle(yaw + dx * speed, pitch + dy * speed);
    }
  }

  const up = event => pointers.delete(event.pointerId);
  const listeners = { pointerdown: down, pointermove: move, pointerup: up,
    pointercancel: up, lostpointercapture: up, wheel, dblclick: reset,
    contextmenu: event => event.preventDefault() };
  const touchAction = canvas.style.touchAction;
  canvas.style.touchAction = 'none';
  for (const [type, handler] of Object.entries(listeners))
    canvas.addEventListener(type, handler, { passive: false });

  update(false);
  return {
    select(id) {
      subject = subjects[id];
      follow.set(0, 0, 0);
      travel.set(0, 0, 0);
      reset();
    },
    frame, angle, reset,
    zoomBy(factor) { transform(factor, 0, 0); },
    resize(w, h) {
      if (w <= 0 || h <= 0) return;
      width = w;
      height = h;
      update();
    },
    // Sample the bones after posing. Follow only absolute Root translation
    // for travelling full shots, never its rotation or the bob of the head.
    focusOn(head, root) {
      follow.set(head.x, head.y - subject.headY, head.z - subject.headZ);
      if (root) travel.copy(root);
      if (root || mode !== 'full') position();
    },
    get state() { return { yaw, pitch, zoom, frame: mode }; },
    dispose() {
      for (const [type, handler] of Object.entries(listeners))
        canvas.removeEventListener(type, handler);
      for (const id of pointers.keys())
        if (canvas.hasPointerCapture(id)) canvas.releasePointerCapture(id);
      pointers.clear();
      canvas.style.touchAction = touchAction;
    },
  };
}
