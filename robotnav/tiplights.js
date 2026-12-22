// The drones' rotor tip lights (display only): a green light at each blade tip of each proprotor, so a turning rotor
// draws a thin ring of light round itself, the way a rotor looks photographed at night. Stopped, a rotor shows only
// its tip dots; as it spins up the dots stretch into arcs behind the blades and close into a full ring. A soft green
// halo sits round the ring, and a faint green wash lights the ground under a drone that flies low.
//
// Nothing here is measured: it reads a rotor's speed and pose and draws. Plain three.js r128 objects, no lights: the
// ring and its halo are unlit meshes (MeshBasicMaterial and additive blending), so they cost a few draw calls and
// nothing per lit material. Each rotor's lights hang from its nacelle (the rotor disc's parent), so they tilt with
// the nacelle and lean with the drone.
//
//   const tl = TIPLIGHTS.make(THREE, scene, view)   view = { camera, height(), ground(x, z), half() }: the camera, the view's
//                                        height in pixels, the ground's height, and half the map's width and depth (m)
//   tl.addDrone(model, radius, spins)    model = { group, rotors: [disc], ... }: each disc's parent is its nacelle
//   tl.pose(model, W, Wref, groundY, weatherKey)   once a frame: W, the rotors' speeds; Wref, the speed of a full ring
//   tl.setOn(on)                         take the lights off every drone (and the ground), or put them back
//
// tools/tiplights_check.js runs it under Node for tests/test_tiplights.py. The page inlines it (robotnav/scene3d.py).
"use strict";
const TIPLIGHTS = (() => {
  const CORE = "#E6FFE6", EDGE = "#97CB97", GLOW = "#60FF40";   // the ring's core and edge, and its glow's hue at full brightness
  const SEGS = 40, SIDES = 6, TUBE = 0.005;        // each half of the ring in 40 pieces; the tube 6 sides round, 5 mm thick
  const HALO = 0.1, WASH = 2.2, WASH_TOP = 6;       // the halo's half-width (m); the ground wash's radius, and how high it reaches (m)
  const LIFT = 0.05, CELLS = 2 * Math.ceil(WASH * 1.3) + 1;   // the wash lies 5 cm over the ground, on this many 1 m cells a side
  const FULL = 0.7;                                 // the ring closes at 70% of the reference speed
  const TIP0 = -0.225;                              // where the blade tips sit on the rotor's disc (the middle of each blade)
  const STORM = 1.6;                                // a storm's spray and dark make the glow stronger
  const DOT = 0.18, HALO_PX = 10, DOT_PX = 4;       // a tip dot's size (m); from far off, the halo and the dots keep this many pixels

  const toLin = hex => {                            // "#rrggbb" to linear rgb, as the page's colours are
    const c = [1, 3, 5].map(i => parseInt(hex.slice(i, i + 2), 16) / 255);
    return c.map(v => (v < 0.04045 ? v * 0.0773993808 : Math.pow(v * 0.9478672986 + 0.0521327014, 2.4)));
  };
  const clamp01 = v => (v > 0 ? (v < 1 ? v : 1) : 0);   // (and 0 for NaN)

  // One rotor's ring: both tips' arcs in one tube, their pieces interleaved (tip A's first, tip B's first, tip A's
  // second, ...) so drawing the first 2k pieces draws k behind each tip, and the ring closes when all are drawn.
  // Each arc runs back from its tip against the rotor's spin; the tube is coloured core on its faces and edge at its
  // rims, so seen across the disc it is near-white down the middle and pale green at the sides.
  function ringGeometry(THREE, R, dir) {
    const core = toLin(CORE), edge = toLin(EDGE);
    const pos = [], col = [], idx = [], line = [];
    const at = (tip, i) => TIP0 + tip * Math.PI - dir * Math.PI * i / SEGS;
    let base = 0;
    for (let i = 0; i < SEGS; i++) for (let tip = 0; tip < 2; tip++) {
      const a0 = at(tip, i), a1 = at(tip, i + 1);
      for (const a of [a0, a1]) for (let j = 0; j < SIDES; j++) {
        const p = j / SIDES * Math.PI * 2, rr = R + TUBE * Math.cos(p), k = Math.pow(Math.abs(Math.sin(p)), 0.6);
        pos.push(rr * Math.cos(a), rr * Math.sin(a), TUBE * Math.sin(p));
        col.push(edge[0] + (core[0] - edge[0]) * k, edge[1] + (core[1] - edge[1]) * k, edge[2] + (core[2] - edge[2]) * k);
      }
      for (let j = 0; j < SIDES; j++) {
        const j1 = (j + 1) % SIDES, a = base + j, b = base + j1, c = base + SIDES + j, d = base + SIDES + j1;
        idx.push(a, c, b, b, c, d);
      }
      base += 2 * SIDES;
      line.push(R * Math.cos(a0), R * Math.sin(a0), 0, R * Math.cos(a1), R * Math.sin(a1), 0);
    }
    const tube = new THREE.BufferGeometry();
    tube.setAttribute("position", new THREE.BufferAttribute(new Float32Array(pos), 3));
    tube.setAttribute("color", new THREE.BufferAttribute(new Float32Array(col), 3));
    tube.setIndex(idx);
    const thin = new THREE.BufferGeometry();          // the same arcs as 1-pixel lines, so the ring still shows from far off
    thin.setAttribute("position", new THREE.BufferAttribute(new Float32Array(line), 3));
    return { tube, thin };
  }
  function haloGeometry(THREE, R) {                 // a flat ring from R - HALO to R + HALO, its texture across its square
    const r0 = R - HALO, r1 = R + HALO, n = 64, pos = [], uv = [], idx = [];
    for (let i = 0; i <= n; i++) {
      const a = i / n * Math.PI * 2, c = Math.cos(a), s = Math.sin(a);
      for (const r of [r0, r1]) { pos.push(r * c, r * s, 0); uv.push((r * c / r1 + 1) / 2, (r * s / r1 + 1) / 2); }
      if (i < n) { const k = 2 * i; idx.push(k, k + 1, k + 2, k + 1, k + 3, k + 2); }
    }
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.BufferAttribute(new Float32Array(pos), 3));
    g.setAttribute("uv", new THREE.BufferAttribute(new Float32Array(uv), 2));
    g.setIndex(idx);
    return g;
  }
  function patchGeometry(THREE) {                   // the ground wash: a patch of 1 m cells, split along the same diagonal as the terrain's
    const n = CELLS + 1, idx = [];
    for (let j = 0; j < CELLS; j++) for (let i = 0; i < CELLS; i++) { const a = j * n + i, b = a + n; idx.push(a, b, a + 1, b + 1, a + 1, b); }
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.BufferAttribute(new Float32Array(n * n * 3), 3));
    g.setAttribute("uv", new THREE.BufferAttribute(new Float32Array(n * n * 2), 2));
    g.setIndex(idx);
    return g;
  }
  // Lays the patch on the ground round (x, z). Its corners are the terrain's own grid points (the map runs from -hx to
  // hx and -hz to hz in steps of 1 m), so it follows every slope and crease and no hill cuts it off; corners past the
  // map's edge come back to the edge. The glow's texture is r wide round (x, z).
  function layPatch(g, x, z, r, ground, hx, hz) {
    const pos = g.attributes.position, uv = g.attributes.uv, x0 = Math.floor(x + hx - r) - hx, z0 = Math.floor(z + hz - r) - hz;
    for (let j = 0, k = 0; j <= CELLS; j++) for (let i = 0; i <= CELLS; i++, k++) {
      const vx = Math.max(-hx, Math.min(hx, x0 + i)), vz = Math.max(-hz, Math.min(hz, z0 + j));
      pos.array[3 * k] = vx; pos.array[3 * k + 1] = ground(vx, vz) + LIFT; pos.array[3 * k + 2] = vz;
      uv.array[2 * k] = ((vx - x) / r + 1) / 2; uv.array[2 * k + 1] = ((vz - z) / r + 1) / 2;
    }
    pos.needsUpdate = uv.needsUpdate = true;
  }
  function canvasTexture(THREE, size, stops) {      // a radial gradient, drawn once (none under Node, where there is no canvas)
    if (typeof document === "undefined") return null;
    const cv = document.createElement("canvas"); cv.width = cv.height = size;
    const g = cv.getContext("2d"), h = size / 2, gr = g.createRadialGradient(h, h, 0, h, h, h);
    for (const [at, a] of stops) gr.addColorStop(at, `rgba(255,255,255,${a})`);
    g.fillStyle = gr; g.fillRect(0, 0, size, size);
    return new THREE.CanvasTexture(cv);
  }

  const systems = [];                               // every set made, to look at from the browser's console
  function make(THREE, scene, view) {
    const color = hex => { const c = toLin(hex); return new THREE.Color(c[0], c[1], c[2]); };
    const glowTex = canvasTexture(THREE, 64, [[0, 1], [0.3, 0.6], [1, 0]]);   // a tip dot
    const washTex = canvasTexture(THREE, 64, [[0, 1], [0.3, 0.6], [0.95, 0]]);   // the ground wash: nothing at its rim, and so nothing past it
    if (washTex) { washTex.generateMipmaps = false; washTex.minFilter = THREE.LinearFilter; }
    const haloTex = new Map();                      // brightest at the ring, fading to nothing HALO inside and outside it
    const haloTexOf = R => {
      if (!haloTex.has(R)) {
        const peak = R / (R + HALO), in0 = (R - HALO) / (R + HALO);
        haloTex.set(R, canvasTexture(THREE, 256, [[0, 0], [in0, 0], [(in0 + peak) / 2, 0.35], [peak, 1], [(peak + 1) / 2, 0.3], [1, 0]]));
      }
      return haloTex.get(R);
    };
    const glowMat = (map, extra) => new THREE.MeshBasicMaterial(Object.assign({ map, color: color(GLOW), transparent: true, opacity: 0,
      blending: THREE.AdditiveBlending, depthWrite: false, side: THREE.DoubleSide, toneMapped: false, fog: false }, extra));
    const geo = new Map();                          // shared by radius and spin direction
    const ringOf = (R, dir) => { const k = `${R}/${dir}`; if (!geo.has(k)) geo.set(k, ringGeometry(THREE, R, dir)); return geo.get(k); };
    const haloOf = R => { const k = `halo/${R}`; if (!geo.has(k)) geo.set(k, haloGeometry(THREE, R)); return geo.get(k); };
    const drones = [];
    const sys = { on: true, drones, CORE, EDGE, GLOW, FULL, WASH_TOP, TUBE, SEGS };
    systems.push(sys);

    sys.addDrone = (m, R, spins) => {
      const rigs = m.rotors.map((disc, i) => {
        const dir = spins && spins[i] < 0 ? -1 : 1, rg = ringOf(R, dir);
        const rig = new THREE.Group();              // on the nacelle, where the rotor disc is and turned as it is: its z is the rotor's axis
        rig.position.copy(disc.position); rig.rotation.copy(disc.rotation); rig.rotation.z = 0;
        const halo = new THREE.Mesh(haloOf(R), glowMat(haloTexOf(R)));
        const spin = new THREE.Group();             // turns with the blades
        const tube = new THREE.Mesh(rg.tube, new THREE.MeshBasicMaterial({ vertexColors: true, transparent: true, opacity: 0, depthWrite: false, toneMapped: false, fog: false }));
        const thin = new THREE.LineSegments(rg.thin, new THREE.LineBasicMaterial({ color: color(CORE), transparent: true, opacity: 0, depthWrite: false, toneMapped: false, fog: false }));
        const dots = new THREE.Points(new THREE.BufferGeometry(), new THREE.PointsMaterial({ map: glowTex, color: color(CORE), size: DOT, sizeAttenuation: true,
          transparent: true, opacity: 0.9, blending: THREE.AdditiveBlending, depthWrite: false, toneMapped: false, fog: false }));
        dots.geometry.setAttribute("position", new THREE.BufferAttribute(new Float32Array([0, 1].flatMap(t => [R * Math.cos(TIP0 + t * Math.PI), R * Math.sin(TIP0 + t * Math.PI), 0])), 3));
        for (const o of [halo, tube, thin, dots]) { o.renderOrder = 3; o.frustumCulled = false; }
        tube.geometry.setDrawRange(0, 0); thin.geometry.setDrawRange(0, 0);
        spin.add(tube, thin, dots); rig.add(halo, spin);
        if (sys.on) disc.parent.add(rig);
        if (disc.userData.tips) disc.userData.tips.visible = !sys.on;   // the faint plain ring the rotor had: back when the lights are off
        return { disc, rig, halo, spin, tube, thin, dots, R, dir, strength: 0, arc: 0 };
      });
      const wash = new THREE.Mesh(patchGeometry(THREE), glowMat(washTex));
      wash.renderOrder = 2; wash.frustumCulled = false; wash.visible = false;
      wash.onBeforeRender = () => {                 // its drone put away between poses: dark now, and not drawn again until posed
        if (!m.group.visible || !m.group.parent) { wash.material.opacity = 0; wash.visible = false; }
      };
      if (sys.on && scene) scene.add(wash);
      const d = { m, rigs, wash, washStrength: 0 };
      m.lights = d; drones.push(d);
      return d;
    };

    const R_OF = d => d.rigs.length ? d.rigs[0].R : 0.6;
    sys.strength = (W, Wref) => clamp01(W / Wref);   // 0 with the rotor stopped, 1 at the reference speed and above
    sys.arc = s => clamp01(s / FULL);                // how much of each half-ring is drawn

    sys.pose = (m, W, Wref, groundY, weatherKey) => {
      const d = m.lights;
      if (!d) return;
      const gain = weatherKey === "storm" ? STORM : 1;
      // pixels per metre at the drone: from far off (the console's overview) the glow and the dots stay big enough to see
      let ppm = Infinity, tanH = 0.47;
      if (view && view.camera && view.camera.isPerspectiveCamera) {
        tanH = Math.tan(view.camera.fov * Math.PI / 360);
        const dist = Math.max(0.1, view.camera.position.distanceTo(m.group.position));
        ppm = view.height() / (2 * dist * tanH);
      }
      const far = Math.max(1, HALO_PX / (2 * (R_OF(d) + HALO) * ppm));
      const dotSize = Math.max(DOT, DOT_PX / (ppm * tanH));
      let sum = 0;
      d.rigs.forEach((r, i) => {
        const s = sys.strength(W ? W[i] || 0 : 0, Wref), f = sys.arc(s), n = Math.round(f * SEGS) * 2;
        r.strength = s; r.arc = f; sum += s;
        r.spin.rotation.z = r.disc.rotation.z;
        r.tube.geometry.setDrawRange(0, n * SIDES * 6); r.thin.geometry.setDrawRange(0, n * 2);
        r.tube.material.opacity = Math.min(1, (0.55 + 0.45 * s) * gain);
        r.thin.material.opacity = Math.min(1, 0.6 * s * gain);
        r.halo.material.opacity = Math.min(1, 0.5 * s * gain);
        r.halo.scale.setScalar(Math.min(6, far));
        r.dots.material.size = dotSize;
        r.dots.material.opacity = Math.min(1, (0.95 - 0.45 * f) * (gain > 1 ? 1.2 : 1));
        r.tube.visible = r.thin.visible = n > 0; r.halo.visible = s > 0;   // nothing to draw: no draw call
      });
      const p = m.group.position, h = groundY == null ? Infinity : p.y - groundY;
      const near = clamp01(1 - h / WASH_TOP), ws = (sum / d.rigs.length) * near * near;
      d.washStrength = ws;
      d.wash.visible = sys.on && m.group.visible && ws > 0.002;
      if (d.wash.visible) {
        const [hx, hz] = view && view.half ? view.half() : [1e4, 1e4];
        layPatch(d.wash.geometry, p.x, p.z, WASH * (0.8 + 0.5 * clamp01(h / WASH_TOP)), view && view.ground ? view.ground : () => groundY, hx, hz);
        d.wash.material.opacity = Math.min(1, 0.45 * ws * gain);
      }
    };

    sys.setOn = on => {
      sys.on = !!on;
      for (const d of drones) {
        for (const r of d.rigs) {
          if (sys.on) r.disc.parent.add(r.rig); else if (r.rig.parent) r.rig.parent.remove(r.rig);
          if (r.disc.userData.tips) r.disc.userData.tips.visible = !sys.on;
        }
        if (scene) { if (sys.on) scene.add(d.wash); else scene.remove(d.wash); }
        if (!sys.on) d.wash.visible = false;
      }
      return sys.on;
    };
    return sys;
  }
  return { make, systems, CORE, EDGE, GLOW, FULL, WASH_TOP, SEGS, SIDES, TUBE, HALO, TIP0 };
})();
if (typeof module !== "undefined" && module.exports) module.exports = TIPLIGHTS;
