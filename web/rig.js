import { PropertyBinding } from 'three';

const fullBody = {
  midolan: {
    source: 'Idle', gaze: { 'look-l': 72 / 30, 'look-r': 20 / 30 },
    takes: {
      Idle: '待机', Wave: '挥手', Peace: '比耶', Step: '提步', Walk: '走路',
      Run: '跑步', Turn: '转身', I00: '拢手 · 定格', I04: '侧首 · 定格',
    },
  },
  glm: {
    // Extremes of GLM's authored binocular sweep, not mirrored offsets.
    source: 'Eyes', gaze: { 'look-l': 58 / 120, 'look-r': 146 / 120 },
    takes: {
      Idle: '待机', Heart: '比心', Eyes: '眼神', Tails: '摇尾',
      Walk: '走路', Run: '跑步', Turn: '转身', Arrival: '行进急停',
    },
  },
};
const portraitProfile = { source: 'Scene', gaze: { 'look-l': 32 / 24, 'look-r': 52 / 24 } };

// bench.py: the export starts at F1, not F0. Padding a short gesture
// holds its endpoints; the blink itself still runs at the original speed.
const portraits = [
  ['scene', '自然眼动', 1, 97],
  ['blink', '眨眼', 1, 22, 1.5],
  ['scan', '环顾', 22, 69],
  ['wink-l', '左眼单眨', 63, 75, 1.5],
  ['wink-r', '右眼单眨', 75, 87, 1.5],
  ['nod', '轻点头', 1, 22, 1.75],
  ['turn', '左右转头', 22, 69, 2.5],
];

const looks = {
  auto: '随动作', open: '睁眼', soft: '半睁', closed: '闭眼',
  'wink-l': '闭左眼', 'wink-r': '闭右眼', 'look-l': '向左看', 'look-r': '向右看',
};

// Bind each path once. Evaluate every channel at absolute time, even on
// repeated seeks: manual lids, gaze and head offsets never feed the next pose.
function bindClips(scene, animations) {
  const paths = new Map();
  const clips = new Map();
  for (const clip of animations) {
    const curves = new Map();
    for (const track of clip.tracks) {
      const name = track.name;
      if (!paths.has(name)) {
        const binding = new PropertyBinding(scene, name);
        const rest = [];
        binding.getValue(rest, 0);
        paths.set(name, { binding, rest });
      }
      curves.set(name, track.createInterpolant());
    }
    clips.set(clip.name, curves);
  }
  function play(name, seconds) {
    const curves = clips.get(name);
    for (const [path, { binding, rest }] of paths) {
      // Missing channels (e.g. GLM's gaze outside Idle/Eyes) return to bind pose.
      binding.setValue(curves.get(path)?.evaluate(seconds) ?? rest, 0);
    }
  }
  function dispose() {
    for (const { binding, rest } of paths.values()) {
      binding.setValue(rest, 0);
      binding.unbind();
    }
    paths.clear();
    clips.clear();
  }
  return { clips, paths, play, dispose };
}

function midolanLids(idle, bones, morphs) {
  // stage.mjs: all four lid translations per eye share the same closure
  // fraction. The Idle open / shut endpoints are ticks 0 and 30 at 30 Hz.
  const stops = ['L', 'R'].map(side => ['Upper', 'Lower', 'Inner', 'Outer'].map(part => {
    const bone = bones.get('Lid' + part + '.' + side);
    const curve = idle.get(bone.name + '.position');
    const at = t => bone.position.clone().fromArray(curve.evaluate(t));
    return { bone, open: at(0), closed: at(1) };
  }));
  const amounts = { open: [0, 0], soft: [.5, .5], closed: [1, 1],
    'wink-l': [1, 0], 'wink-r': [0, 1] };
  return expression => {
    const levels = amounts[expression];
    // I00 corrects the ordinary full closure. Its offset is invalid on
    // open or asymmetrically posed lashes; retain it only on full closure.
    if (expression !== 'closed') {
      for (const { binding } of morphs) binding.setValue([0], 0);
    }
    stops.forEach((side, i) => {
      for (const { bone, open, closed } of side) {
        bone.position.lerpVectors(open, closed, levels[i]);
      }
    });
  };
}

function portraitLids(morphs) {
  // Read the real Seal.L/R corrective weights on every Face primitive.
  // Half closure is the F12 shape, not half the fully closed displacement.
  const frames = { open: 1, soft: 12, closed: 15, 'wink-l': 69, 'wink-r': 81 };
  return expression => {
    const time = Math.fround(frames[expression] / 24);
    for (const { binding, curve } of morphs) binding.setValue(curve.evaluate(time), 0);
  };
}

function glmFace(morphs) {
  // Both face primitives have these three targets. Never overwrite Bend.L/R
  // on the bishop sleeves or their animated ink when changing expressions.
  const targets = [];
  for (const { binding: { node } } of morphs) {
    for (const [slot, key] of ['Blink.L', 'Blink.R', 'Smile'].entries()) {
      const index = node.morphTargetDictionary[key];
      if (index !== undefined) targets.push({ node, index, slot });
    }
  }
  const levels = {
    open: [0, 0, 0], soft: [.52, .52, 0], closed: [1, 1, 0],
    'wink-l': [1, 0, .84], 'wink-r': [0, 1, .84],
    smile: [0, 0, 1], happy: [1, 1, 1],
    glance: [0, 0], // Expose both irises but keep the motion's mouth shape.
  };
  return expression => {
    const weights = levels[expression];
    for (const { node, index, slot } of targets) {
      if (slot < weights.length) node.morphTargetInfluences[index] = weights[slot];
    }
  };
}

export function makeRig({ scene, animations }, id) {
  const { source, gaze, takes } = fullBody[id] ?? portraitProfile;
  const { clips, paths, play, dispose } = bindClips(scene, animations);
  const original = clips.get(source);
  const bones = new Map();
  scene.traverse(obj => {
    if (obj.isBone) bones.set(obj.userData.name, obj);
  });
  const morphs = [];
  for (const [path, { binding }] of paths) {
    if (binding.parsedPath.propertyName === 'morphTargetInfluences') {
      morphs.push({ binding, curve: original.get(path) });
    }
  }
  const lids = id === 'midolan' ? midolanLids(original, bones, morphs)
    : id === 'glm' ? glmFace(morphs) : portraitLids(morphs);
  // Sample both local eye rotations independently, preserving their bind
  // axes. Left / right are the character's, not the observer's.
  const eyes = ['L', 'R'].map(side => {
    const bone = bones.get('Eye.' + side);
    return { bone, curve: original.get(bone.name + '.quaternion') };
  });
  function aim(time) {
    for (const { bone, curve } of eyes) bone.quaternion.fromArray(curve.evaluate(Math.fround(time)));
  }

  const actions = takes
    ? Object.entries(takes).map(([id, label]) => ({
      id, label, duration: animations.find(clip => clip.name === id).duration,
    }))
    : portraits.map(([id, label, start, end, duration = (end - start) / 24]) =>
      ({ id, label, duration }));
  const options = id === 'glm' ? { ...looks, smile: '微笑', happy: '眯眼笑' } : looks;
  const expressions = Object.entries(options).map(([id, label]) => ({ id, label }));

  function portrait(action, t) {
    const [, , start, end] = portraits.find(([id]) => id === action.id);
    const frame = (start + end) / 2 + 24 * (t - action.duration / 2);
    play(source, Math.fround(Math.max(start, Math.min(frame, end)) / 24));
    if (action.id === 'scene') return;
    // The end of the upward glance overlaps the first single wink.
    if (action.id === 'scan' || action.id === 'turn') lids('open');
    else aim(1 / 24);

    // Preview-only accents on the existing head pivot. The body is static.
    const head = bones.get('Head');
    const phase = Math.PI * 2 * t / action.duration;
    if (action.id === 'nod') head.rotateX(.035 * (1 - Math.cos(phase)));
    if (action.id === 'turn') head.rotateY(.135 * Math.sin(phase));
  }

  function sample(actionId, seconds, expressionId = 'auto') {
    const action = actions.find(a => a.id === actionId);
    const t = Math.max(0, Math.min(seconds, action.duration));
    if (takes) play(action.id, Math.fround(t));
    else portrait(action, t);
    if (Object.hasOwn(gaze, expressionId)) {
      if (action.id === 'I00') lids('open');
      if (id === 'glm') lids('glance');
      aim(gaze[expressionId]);
    } else if (expressionId !== 'auto') {
      lids(expressionId);
    }
    scene.updateMatrixWorld(true);
  }
  return { actions, expressions, sample, dispose };
}
