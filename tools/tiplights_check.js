// The drones' rotor tip lights (robotnav/tiplights.js), run under Node, so tests/test_tiplights.py can hold them to
// numbers: each ring's axis and radius against its rotor's for several nacelle angles, the ring's strength with the
// rotors stopped and spinning up, the ground wash against height, and the switch that takes the lights off.
//   node tools/tiplights_check.js cases.json > results.json
// cases.json: { rotor: { R, spins, hub: [x, y, z], disc: { y, rx } }, cases: [{ kind, ... }] }
//
// Under Node there is no three.js, so this file carries the few pieces of it the lights use: objects with a position,
// an XYZ Euler rotation and a scale in a tree (three.js composes them the same way: T R S, with R = Rx Ry Rz), buffer
// geometry and plain materials. The drone it builds is the page's: a group, a body, a nacelle on each wingtip turning
// about the wing's axis, and on each nacelle a rotor disc turned flat (the page's numbers, from the test).
"use strict";
const fs = require("fs"), path = require("path");
const TIPLIGHTS = require(path.join(__dirname, "..", "robotnav", "tiplights.js"));

// ---------------------------------------------------------------- just enough of three.js
const mul = (a, b) => {                             // 4x4, row-major
  const o = new Array(16).fill(0);
  for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) for (let k = 0; k < 4; k++) o[i * 4 + j] += a[i * 4 + k] * b[k * 4 + j];
  return o;
};
const apply = (m, p) => [0, 1, 2].map(i => m[i * 4] * p[0] + m[i * 4 + 1] * p[1] + m[i * 4 + 2] * p[2] + m[i * 4 + 3]);
class Vec3 {
  constructor(x = 0, y = 0, z = 0) { this.x = x; this.y = y; this.z = z; }
  set(x, y, z) { this.x = x; this.y = y; this.z = z; return this; }
  setScalar(s) { return this.set(s, s, s); }
  copy(v) { return this.set(v.x, v.y, v.z); }
  distanceTo(v) { return Math.hypot(this.x - v.x, this.y - v.y, this.z - v.z); }
}
class Euler { constructor() { this.x = 0; this.y = 0; this.z = 0; this.order = "XYZ"; } set(x, y, z) { this.x = x; this.y = y; this.z = z; return this; } copy(e) { this.x = e.x; this.y = e.y; this.z = e.z; this.order = e.order; return this; } }
class Object3D {
  constructor() { this.position = new Vec3(); this.rotation = new Euler(); this.scale = new Vec3(1, 1, 1); this.children = []; this.parent = null; this.visible = true; this.userData = {}; }
  add(...os) { for (const o of os) { if (o.parent) o.parent.remove(o); o.parent = this; this.children.push(o); } return this; }
  remove(o) { const i = this.children.indexOf(o); if (i >= 0) { this.children.splice(i, 1); o.parent = null; } return this; }
  local() {
    const { x, y, z } = this.rotation, cx = Math.cos(x), sx = Math.sin(x), cy = Math.cos(y), sy = Math.sin(y), cz = Math.cos(z), sz = Math.sin(z);
    const Rx = [1, 0, 0, 0, 0, cx, -sx, 0, 0, sx, cx, 0, 0, 0, 0, 1], Ry = [cy, 0, sy, 0, 0, 1, 0, 0, -sy, 0, cy, 0, 0, 0, 0, 1], Rz = [cz, -sz, 0, 0, sz, cz, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1];
    const T = [1, 0, 0, this.position.x, 0, 1, 0, this.position.y, 0, 0, 1, this.position.z, 0, 0, 0, 1];
    const S = [this.scale.x, 0, 0, 0, 0, this.scale.y, 0, 0, 0, 0, this.scale.z, 0, 0, 0, 0, 1];
    return mul(T, mul(mul(Rx, mul(Ry, Rz)), S));
  }
  world() { return this.parent ? mul(this.parent.world(), this.local()) : this.local(); }
  inScene(root) { let o = this; while (o.parent) o = o.parent; return o === root; }
}
class BufferAttribute { constructor(array, itemSize) { this.array = array; this.itemSize = itemSize; this.count = array.length / itemSize; } }
class BufferGeometry {
  constructor() { this.attributes = {}; this.index = null; this.drawRange = { start: 0, count: Infinity }; }
  setAttribute(k, a) { this.attributes[k] = a; return this; }
  setIndex(i) { this.index = i; return this; }
  setDrawRange(start, count) { this.drawRange = { start, count }; }
}
class Material { constructor(p) { Object.assign(this, { opacity: 1, transparent: false }, p); } }
class Mesh extends Object3D { constructor(geometry, material) { super(); this.geometry = geometry; this.material = material; } }
class Color { constructor(r, g, b) { this.r = r; this.g = g; this.b = b; } }
const THREE = {
  Group: class extends Object3D {}, Mesh, LineSegments: class extends Mesh {}, Points: class extends Mesh {},
  BufferGeometry, BufferAttribute, Color, MeshBasicMaterial: Material, LineBasicMaterial: Material, PointsMaterial: Material,
  CanvasTexture: class {}, AdditiveBlending: 2, DoubleSide: 2,
};

// ---------------------------------------------------------------- the page's drone, as far as the lights see it
const spec = JSON.parse(fs.readFileSync(process.argv[2], "utf8"));
const RT = spec.rotor;
function drone(tl, scene) {
  const group = new THREE.Group(), body = new THREE.Group(), rotors = [], nacelles = [];
  for (const sx of [1, -1]) {
    const pivot = new THREE.Group(); pivot.position.set(sx * RT.hub[0], RT.hub[1], RT.hub[2]); body.add(pivot); nacelles.push(pivot);
    const disc = new Mesh(new BufferGeometry(), new Material({}));
    disc.rotation.x = RT.disc.rx; disc.position.y = RT.disc.y; pivot.add(disc); rotors.push(disc);
    disc.userData.tips = new Mesh(new BufferGeometry(), new Material({}));
  }
  group.add(body); scene.add(group);
  const m = { group, body, rotors, nacelles };
  tl.addDrone(m, RT.R, RT.spins);
  return m;
}
const col = (m, j) => [m[j], m[4 + j], m[8 + j]];
const norm = v => { const l = Math.hypot(...v); return v.map(x => x / l); };
const sub = (a, b) => a.map((x, i) => x - b[i]);
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const drawn = g => Math.min(g.drawRange.count, g.index ? g.index.length : g.attributes.position.count);

function ringInWorld(r) {                          // the ring as drawn: its centre line (the thin lines' points) in the world
  const w = r.thin.world(), a = r.thin.geometry.attributes.position, pts = [];
  for (let i = 0; i < a.count; i++) pts.push(apply(w, [a.array[i * 3], a.array[i * 3 + 1], a.array[i * 3 + 2]]));
  const c = [0, 1, 2].map(k => pts.reduce((s, p) => s + p[k], 0) / pts.length);
  let n = [0, 0, 0];                                // the plane's normal: summed crosses of consecutive radii
  for (let i = 0; i + 1 < pts.length; i += 2) { const x = cross(sub(pts[i], c), sub(pts[i + 1], c)); n = n.map((v, k) => v + x[k]); }
  n = norm(n);
  const radii = pts.map(p => Math.hypot(...sub(p, c))), off = pts.map(p => Math.abs(dot(sub(p, c), n)));
  // the tube: every vertex within its thickness of the centre circle
  const tw = r.tube.world(), ta = r.tube.geometry.attributes.position;
  let tubeErr = 0;
  for (let i = 0; i < ta.count; i++) {
    const p = sub(apply(tw, [ta.array[i * 3], ta.array[i * 3 + 1], ta.array[i * 3 + 2]]), c), h = dot(p, n);
    const inPlane = Math.hypot(...p.map((v, k) => v - h * n[k]));
    tubeErr = Math.max(tubeErr, Math.abs(Math.hypot(inPlane - RT.R, h) - TIPLIGHTS.TUBE));
  }
  return { c, n, rMin: Math.min(...radii), rMax: Math.max(...radii), off: Math.max(...off), tubeErr };
}

const results = spec.cases.map(cs => {
  const scene = new THREE.Group(), tl = TIPLIGHTS.make(THREE, scene, null), m = drone(tl, scene);
  if (cs.kind === "axes") {                         // each ring against its rotor, the drone leaning and the nacelles tilted
    m.group.position.set(...cs.at); m.group.rotation.set(...cs.lean);
    m.nacelles[0].rotation.x = cs.nac[0]; m.nacelles[1].rotation.x = cs.nac[1];
    m.rotors.forEach((d, i) => { d.rotation.z = cs.spin[i]; });
    tl.pose(m, [cs.W, cs.W], cs.Wref, cs.at[1] - 0.33, "calm");
    return m.lights.rigs.map((r, i) => {
      const dw = m.rotors[i].world(), axis = norm(col(dw, 2)), hub = col(dw, 3), ring = ringInWorld(r);
      return { axis, hub, ringAxis: ring.n, centre: ring.c, rMin: ring.rMin, rMax: ring.rMax, offPlane: ring.off, tubeErr: ring.tubeErr,
               rigOnNacelle: r.rig.parent === m.nacelles[i], spinWithBlades: r.spin.rotation.z === m.rotors[i].rotation.z,
               full: drawn(r.tube.geometry) === r.tube.geometry.index.length && drawn(r.thin.geometry) === r.thin.geometry.attributes.position.count };
    });
  }
  if (cs.kind === "spin") {                         // a rotor from stopped to past the reference speed
    return cs.W.map(W => {
      tl.pose(m, [W, W], cs.Wref, -100, "calm");
      const r = m.lights.rigs[0];
      return { W, strength: r.strength, arc: r.arc, tubeDrawn: drawn(r.tube.geometry) / r.tube.geometry.index.length,
               thinDrawn: drawn(r.thin.geometry) / r.thin.geometry.attributes.position.count,
               tubeOpacityIfDrawn: drawn(r.tube.geometry) ? r.tube.material.opacity : 0, thinOpacity: r.thin.material.opacity,
               haloOpacity: r.halo.material.opacity, dotOpacity: r.dots.material.opacity, dots: r.dots.geometry.attributes.position.count,
               drawn: { tube: r.tube.visible, thin: r.thin.visible, halo: r.halo.visible, dots: r.dots.visible } };
    });
  }
  if (cs.kind === "wash") {                         // the ground wash against height, rotors at full speed
    return cs.h.map(h => {
      m.group.position.set(0, h, 0);
      tl.pose(m, [cs.Wref, cs.Wref], cs.Wref, 0, cs.weather || "calm");
      return { h, visible: m.lights.wash.visible, opacity: m.lights.wash.visible ? m.lights.wash.material.opacity : 0 };
    });
  }
  if (cs.kind === "hidden") {                       // the drone put away after a low pose: its wash goes too
    m.group.position.set(0, 1, 0);
    tl.pose(m, [cs.Wref, cs.Wref], cs.Wref, 0, "calm");
    const shown = m.lights.wash.visible;
    m.group.visible = false; m.lights.wash.onBeforeRender();
    return { shown, after: m.lights.wash.visible, opacity: m.lights.wash.material.opacity };
  }
  if (cs.kind === "weather") {
    return cs.weathers.map(w => { tl.pose(m, [cs.Wref, cs.Wref], cs.Wref, -100, w); const r = m.lights.rigs[0]; return { w, halo: r.halo.material.opacity, thin: r.thin.material.opacity }; });
  }
  if (cs.kind === "switch") {                       // off, then on again
    const state = () => ({
      on: tl.on,
      rigsOnNacelles: m.lights.rigs.map((r, i) => r.rig.parent === m.nacelles[i]),
      lightsInScene: m.lights.rigs.map(r => r.rig.inScene(scene)),
      washInScene: m.lights.wash.parent === scene,
      plainTips: m.rotors.map(d => d.userData.tips.visible),
      nacelleChildren: m.nacelles.map(p => p.children.length),
    });
    m.group.position.set(0, 1, 0);
    tl.pose(m, [cs.Wref, cs.Wref], cs.Wref, 0, "calm");
    const before = state();
    tl.setOn(false); tl.pose(m, [cs.Wref, cs.Wref], cs.Wref, 0, "calm");
    const off = Object.assign(state(), { washVisible: m.lights.wash.visible });
    tl.setOn(true); tl.pose(m, [cs.Wref, cs.Wref], cs.Wref, 0, "calm");
    const back = state();
    return { before, off, back };
  }
  throw new Error("unknown case " + cs.kind);
});
process.stdout.write(JSON.stringify(results));
