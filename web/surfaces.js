import * as T from 'three';
import { mergeVertices } from 'three/addons/utils/BufferGeometryUtils.js';

// Match lowpoly-character/examples/style_views.mjs at the actual drawing-buffer scale.
const sheets = { Collar: 1, Cuffs: 2, Jabot: 3, Skirt: 4, Sleeves: 5, Torso: 6, Placket: 7 };
const noInk = new Set(['EyeLeft', 'EyeRight', 'Lashes', 'HairSilk']);

function paperInk(mesh, pixel) {
  const { ink_width_grid: width, ink_color_linear: tint } = mesh.userData;
  const { attributes: a, index } = mesh.geometry;
  if (!(width > 0) || tint?.length !== 3 || a._ink?.itemSize !== 1 || !mesh.isSkinnedMesh) {
    throw Error('Missing v016b ink data: ' + mesh.name);
  }

  // Weld UV seams on a separate hull; never weld across different weights or pressure.
  const raw = new T.BufferGeometry().setIndex(index);
  for (const key of ['position', 'skinIndex', 'skinWeight']) raw.setAttribute(key, a[key]);
  raw.setAttribute('pressure', a._ink);
  const geometry = mergeVertices(raw, 1e-7);
  geometry.computeVertexNormals();
  const pen = new T.ShaderMaterial({
    side: T.BackSide,
    uniforms: { pixel, width: { value: width }, tint: { value: new T.Color().fromArray(tint) } },
    vertexShader: `
      #include <skinning_pars_vertex>
      uniform float pixel, width;
      attribute float pressure;
      void main() {
        #include <beginnormal_vertex>
        #include <skinbase_vertex>
        #include <skinnormal_vertex>
        #include <begin_vertex>
        #include <skinning_vertex>
        vec4 p = modelViewMatrix * vec4(transformed, 1.);
        vec3 n = normalMatrix * objectNormal;
        float floorPx = mix(1.28, .96, smoothstep(.0025, .0055, pixel));
        float density = clamp(.002 / pixel, floorPx, 4.);
        float w = pixel * min(2.40, width * pressure * density);
        p.xy += w * n.xy;
        p.z += w * min(n.z, 0.) - .000045;
        gl_Position = projectionMatrix * p;
      }`,
    fragmentShader: `
      uniform vec3 tint;
      void main() {
        gl_FragColor = vec4(tint, 1.);
        #include <colorspace_fragment>
      }`
  });
  const hull = new T.SkinnedMesh(geometry, pen);
  hull.bind(mesh.skeleton, mesh.bindMatrix);
  hull.frustumCulled = false;
  const stencilRef = sheets[mesh.name];
  if (stencilRef) {
    // Leave the underside painted; only reject ink over this same piece of cloth.
    Object.assign(mesh.material, { stencilWrite: true, stencilRef, stencilFunc: T.AlwaysStencilFunc,
      stencilZPass: T.ReplaceStencilOp });
    Object.assign(pen, { stencilWrite: true, stencilRef, stencilFunc: T.NotEqualStencilFunc,
      stencilWriteMask: 0 });
    hull.renderOrder = 1;
  }
  return hull;
}

export function prepareSurfaces(gltf, id, renderer) {
  const pixel = { value: .002 };
  const meshes = [];
  const materials = new Set(), geometries = new Set(), skeletons = new Set();
  function own(mesh) {
    geometries.add(mesh.geometry);
    if (mesh.skeleton) skeletons.add(mesh.skeleton);
    materials.add(mesh.material);
  }
  // Collect before attaching children or replacing the original shared atlas material.
  gltf.scene.traverse(mesh => {
    if (!mesh.isMesh) return;
    mesh.frustumCulled = false; // Bind-pose bounds miss raised hands and moving hair.
    meshes.push(mesh);
    own(mesh);
  });
  function dispose() {
    const textures = new Set(), images = new Set();
    for (const material of materials) {
      for (const value of Object.values(material)) if (value?.isTexture) textures.add(value);
    }
    for (const texture of textures) {
      images.add(texture.image);
      texture.dispose();
    }
    for (const image of images) image?.close?.();
    for (const group of [materials, geometries, skeletons]) {
      for (const resource of group) resource.dispose();
      group.clear();
    }
  }
  try {
    // GLM comes with its own unlit Pen.* shells and a few inward culled
    // surfaces. Keep their sidedness and use the offline player's filtering.
    if (id === 'glm') {
      const anisotropy = Math.min(8, renderer.capabilities.getMaxAnisotropy());
      for (const { map } of materials) if (map) map.anisotropy = anisotropy;
    } else if (id === 'midolan') {
      const anisotropy = Math.min(8, renderer.capabilities.getMaxAnisotropy());
      for (const mesh of meshes) {
        const { map, side } = mesh.material;
        if (!map || side !== T.DoubleSide) throw Error('Missing v016b atlas: ' + mesh.name);
        map.anisotropy = anisotropy;
        mesh.material = new T.MeshBasicMaterial({ map, side });
        materials.add(mesh.material);
        if (noInk.has(mesh.name)) continue;
        const hull = paperInk(mesh, pixel);
        own(hull);
        mesh.add(hull);
      }
    }
  } catch (error) {
    dispose();
    throw error;
  }
  return {
    setPixel(metresPerPixel) { pixel.value = metresPerPixel; },
    dispose
  };
}
