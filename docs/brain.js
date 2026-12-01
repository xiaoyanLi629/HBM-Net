// 3D view of the Braak-inspired region groups. Geometry: fsaverage6 cortex and Harvard-Oxford subcortical
// structures (data/brain.bin, described by data/brain.json). No participant data.
import * as THREE from 'three';
import { OrbitControls } from './vendor/OrbitControls.js';

const $ = s => document.querySelector(s);
const STAGES = ['I-II', 'III-IV', 'V-VI'];
const SETS = {
  all: { stages: STAGES, row: 'HBM-Net (full)', title: 'All three groups' },
  'I-II': { stages: ['I-II'], row: 'stage I–II only' }, 'III-IV': { stages: ['III-IV'], row: 'stage III–IV only' },
  'V-VI': { stages: ['V-VI'], row: 'stage V–VI only' }, 'I-IV': { stages: ['I-II', 'III-IV'], row: 'stages I–IV' },
  'III-VI': { stages: ['III-IV', 'V-VI'], row: 'stages III–VI' },
};
let selected = 'all';

const [meta, bin, results] = await Promise.all([
  fetch('data/brain.json').then(r => r.json()), fetch('data/brain.bin').then(r => r.arrayBuffer()), fetch('data/results.json').then(r => r.json()),
]);

// ---------------------------------------------------------------- read-out
function readout() {
  const set = SETS[selected];
  $('#readout').innerHTML = ['OASIS-1', 'ADNI-1'].map(c => {
    const r = results.ablation.find(q => q.cohort === c && q.name === set.row);
    let cmp = 'full model', sig = false;
    if (r.delta) { sig = r.p.startsWith('<') || +r.p < 0.05; const v = -r.delta[0]; cmp = `${v > 0 ? '+' : ''}${(100 * v).toFixed(1)} points vs full, p ${r.p.startsWith('<') ? r.p : '= ' + r.p}${sig ? '' : ' (not significant)'}`; }
    return `<div><div class="num">${r.auc[0].toFixed(1)}</div><div class="cap">AUC (%) on ${c}</div><div class="cmp${sig ? ' sig' : ''}">${cmp}</div></div>`;
  }).join('');
  $('#regions').innerHTML = set.stages.map(s => {
    const names = [...new Set(meta.regions.filter(r => r.stage === s).map(r => r.name.replace(/^(Left|Right) (.)/, (_, a, b) => b.toUpperCase())))];
    return `<h4>Stages ${s.replace('-', '–')}</h4><p>${names.join('; ')}</p>`;
  }).join('');
}
readout();

// ---------------------------------------------------------------- scene
const canvas = $('#gl');
let renderer;
try { renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true }); }
catch (e) { $('#loading').textContent = 'This browser cannot show 3D graphics. The numbers and region lists still work.'; }
if (renderer) {
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  const scene = new THREE.Scene(), camera = new THREE.PerspectiveCamera(28, 1, 1, 4000);
  scene.add(new THREE.HemisphereLight(0xffffff, 0x25304a, 1.7));
  const key = new THREE.DirectionalLight(0xffffff, 1.5); camera.add(key); key.position.set(120, 160, 200); scene.add(camera);
  const controls = new OrbitControls(camera, canvas);
  controls.enableDamping = true; controls.enablePan = false; controls.minDistance = 240; controls.maxDistance = 1100;
  controls.enableZoom = matchMedia('(pointer: coarse)').matches;           // keep the mouse wheel for scrolling the page
  controls.autoRotateSpeed = 1.1; controls.autoRotate = !matchMedia('(prefers-reduced-motion: reduce)').matches;
  $('#spin').setAttribute('aria-pressed', controls.autoRotate);
  const home = () => { camera.position.set(-0.80, 0.22, -0.56).multiplyScalar(450); controls.target.set(0, 0, 0); controls.update(); };
  home();

  const colour = {}; for (const [k, v] of Object.entries(meta.colors)) colour[k] = new THREE.Color(v);
  const meshes = [];
  for (const part of meta.parts) {
    const raw = new Int16Array(bin, part.pos, part.nv * 3), pos = new Float32Array(raw.length);
    for (let i = 0; i < raw.length; i++) pos[i] = raw[i] * meta.scale;
    const idx = new Uint16Array(bin, part.idx, part.nf * 3), region = new Uint8Array(bin, part.region, part.nv), shade = new Uint8Array(bin, part.shade, part.nv);
    const col = new Float32Array(part.nv * 3);
    for (let i = 0; i < part.nv; i++) { const c = colour[meta.regions[region[i]].stage], k = 1 - 0.34 * shade[i] / 255; col.set([c.r * k, c.g * k, c.b * k], 3 * i); }
    const whole = new THREE.BufferGeometry();
    whole.setAttribute('position', new THREE.BufferAttribute(pos, 3)); whole.setAttribute('color', new THREE.BufferAttribute(col, 3));
    whole.setIndex(new THREE.BufferAttribute(idx.slice(), 1)); whole.computeVertexNormals();
    // one mesh per stage group, so that groups can be shown solid or as glass independently
    const faces = {};
    for (let f = 0; f < part.nf; f++) {
      const a = idx[3 * f], b = idx[3 * f + 1], c = idx[3 * f + 2];
      const pick = meta.regions[region[b]].stage === meta.regions[region[c]].stage ? b : a;
      (faces[meta.regions[region[pick]].stage] ||= []).push(a, b, c);
    }
    for (const [stage, list] of Object.entries(faces)) {
      const g = new THREE.BufferGeometry();
      for (const n of ['position', 'color', 'normal']) g.setAttribute(n, whole.getAttribute(n));
      g.setIndex(list); g.computeBoundingSphere();
      const mesh = new THREE.Mesh(g, new THREE.MeshStandardMaterial({ roughness: 0.72, metalness: 0.02, transparent: true }));
      mesh.userData = { stage, kind: part.kind, side: /^left/i.test(part.name) ? 'left' : 'right', region };
      meshes.push(mesh); scene.add(mesh);
    }
  }

  function paint() {
    const set = SETS[selected], all = selected === 'all', outer = +$('#opacity').value / 100, hemi = $('#hemi').value;
    for (const m of meshes) {
      const { stage, kind, side } = m.userData, on = set.stages.includes(stage), mat = m.material;
      let opacity;
      if (!on) opacity = kind === 'cortex' ? 0.07 : 0.05;
      else if (stage === 'V-VI') opacity = all || set.stages.length > 1 ? outer : Math.max(outer, 0.96);
      else if (stage === 'III-IV') opacity = all ? Math.max(0.62, outer) : 0.92;
      else opacity = 1;
      mat.vertexColors = on; mat.color.set(on ? 0xffffff : 0x8d9bb5); mat.opacity = opacity;
      mat.depthWrite = opacity > 0.9; mat.needsUpdate = true; m.renderOrder = opacity > 0.9 ? 0 : opacity > 0.5 ? 1 : 2;
      m.visible = hemi === 'both' || side === hemi;
    }
  }
  paint();

  const resize = () => { const { clientWidth: w, clientHeight: h } = canvas; renderer.setSize(w, h, false); camera.aspect = w / h; camera.zoom = Math.min(1, camera.aspect / 0.82); camera.updateProjectionMatrix(); };
  new ResizeObserver(resize).observe(canvas); resize();

  document.querySelectorAll('[data-set]').forEach(b => b.addEventListener('click', () => {
    selected = b.dataset.set; document.querySelectorAll('[data-set]').forEach(o => o.setAttribute('aria-pressed', o === b)); readout(); paint();
  }));
  $('#hemi').addEventListener('change', paint); $('#opacity').addEventListener('input', paint);
  $('#spin').addEventListener('click', () => { controls.autoRotate = !controls.autoRotate; $('#spin').setAttribute('aria-pressed', controls.autoRotate); });
  const zoom = f => { camera.position.sub(controls.target).multiplyScalar(f).clampLength(controls.minDistance, controls.maxDistance).add(controls.target); controls.update(); };
  $('#zin').addEventListener('click', () => zoom(0.82)); $('#zout').addEventListener('click', () => zoom(1.22)); $('#reset').addEventListener('click', () => { home(); });

  // hover: prefer a shown group over the glass in front of it
  const ray = new THREE.Raycaster(), p = new THREE.Vector2(), tip = $('#tip'); let pending = null, down = false;
  canvas.addEventListener('pointerdown', () => { down = true; tip.hidden = true; }); addEventListener('pointerup', () => (down = false));
  canvas.addEventListener('pointerleave', () => { pending = null; tip.hidden = true; });
  canvas.addEventListener('pointermove', e => { if (!down) pending = e; });
  function probe(e) {
    const r = canvas.getBoundingClientRect(); p.set(((e.clientX - r.left) / r.width) * 2 - 1, -((e.clientY - r.top) / r.height) * 2 + 1);
    ray.setFromCamera(p, camera);
    const hits = ray.intersectObjects(meshes.filter(m => m.visible), false);
    const hit = hits.find(h => h.object.material.opacity > 0.12) || hits[0];
    if (!hit) { tip.hidden = true; return; }
    const reg = meta.regions[hit.object.userData.region[hit.face.a]];
    tip.innerHTML = `<b>${reg.name}</b><br>${reg.stage === 'none' ? 'not assigned to a stage group' : 'stages ' + reg.stage.replace('-', '–')}`;
    tip.hidden = false; tip.style.left = `${Math.min(e.clientX - r.left + 14, r.width - tip.offsetWidth - 8)}px`; tip.style.top = `${Math.min(e.clientY - r.top + 14, r.height - tip.offsetHeight - 8)}px`;
  }

  let onScreen = true; new IntersectionObserver(([e]) => (onScreen = e.isIntersecting)).observe(canvas);
  renderer.setAnimationLoop(() => { if (!onScreen) return; if (pending) { probe(pending); pending = null; } controls.update(); renderer.render(scene, camera); });
  $('#loading').remove();
  window.__brainReady = meshes.length;
}
