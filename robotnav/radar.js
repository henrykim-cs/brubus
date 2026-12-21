// The towers as radars, for the page (README, "Towers as radars"): a look of a tower's FMCW radar, run by the C++ core
// compiled to WebAssembly (cpp/src/radar.cpp, the same looks as robotnav/radar.py to the last bit), and what the
// console needs around it: each look's key, which vehicle a detection came from, the range-Doppler map to draw, and a
// queue that hands the looks back in the order they were asked for.
//
// The page runs the looks in a worker (robotnav/viewer3d.html inlines this file and starts a worker from its text);
// without a worker it runs them on its own thread, without WebAssembly it keeps the formula. The mission waits for
// the worker: a look is asked for when the mission's clock reaches it, and the clock doesn't move on until every look
// asked for is back. So no look is dropped, skipped or taken out of order, and a slow computer sees the same radar,
// only more slowly (tools/radar_check.js tries it with a worker made slow on purpose).
"use strict";
const RADARJS = (() => {
  const NS = 32, NC = 128, NB = 3, RMIN = 2, FIELDS = 17;
  const PANEL = [[0, 1, 1, 0], [1, 0, 0, -1], [0, -1, -1, 0], [-1, 0, 0, 1]];   // each panel's axis (x, z) and its right
  const M64 = (1n << 64n) - 1n, GOLDEN = 0x9E3779B97F4A7C15n;

  function mix64(z) {                                         // SplitMix64's finaliser (robotnav.radar.mix64)
    z &= M64;
    z = ((z ^ (z >> 30n)) * 0xBF58476D1CE4E5B9n) & M64;
    z = ((z ^ (z >> 27n)) * 0x94D049BB133111EBn) & M64;
    return z ^ (z >> 31n);
  }
  // look `n`'s key in a mission seeded `seed` (robotnav.radar.look_seed): as two 32-bit halves for the core
  function lookKey(seed, n) {
    const k = mix64(mix64(BigInt(seed)) + BigInt(n + 1) * GOLDEN);
    return [Number(k & 0xFFFFFFFFn), Number(k >> 32n)];
  }

  function panelOf(dx, dz) {
    for (let p = 0; p < 4; p++) {
      const [bx, bz, rx, rz] = PANEL[p], along = dx * bx + dz * bz, across = dx * rx + dz * rz;
      if (across < along && across >= -along) return p;
    }
    return -1;
  }

  // The core, given a map: one look at a time. `x` is the module's exports (instantiated and _initialize()d).
  function engine(x, consts) {
    const dr = consts.dr, dv = consts.dv;
    let towers = 0;
    function put(Type, values) {
      const at = x.rn_alloc(Math.max(1, values.length) * Type.BYTES_PER_ELEMENT);
      new Type(x.memory.buffer, at, values.length).set(values);
      return at;
    }
    function load(m) {                                        // the map and its towers, as the page's core takes them
      const h = put(Float64Array, m.heights), sf = put(Int32Array, m.surface), ob = put(Int32Array, m.obstacle), sc = put(Float64Array, m.costs);
      x.rn_map_begin(m.rows, m.cols, m.cell, m.max_grade, m.uphill, m.short_tie);
      x.rn_map_grids(h, sf, ob); x.rn_map_surfaces(sc, m.costs.length);
      if (m.sea != null) x.rn_map_sea(m.sea);
      for (const pond of m.ponds || []) { const at = put(Int32Array, pond.cells); x.rn_map_pond(pond.level, at, pond.cells.length); x.rn_free(at); }
      const tw = put(Int32Array, m.towers.flat());
      x.rn_map_towers(tw, m.towers.length);
      for (const at of [h, sf, ob, sc, tw]) x.rn_free(at);
      x.rn_map_done();
      towers = x.rn_radar_towers();
      return towers;
    }
    // A look: req = { seq, n, t, key: [lo, hi], movers: [[dx, dy, dz, vx, vy, vz], ...] from the eye, who: [vehicle
    // index of each], rain, wind, keep }. Back: the detections (as the tracker takes them, and the rest), the vehicle
    // each came from (-1: none, a false alarm), and with keep the map of each panel to draw.
    function look(req) {
      const t0 = Date.now(), ms = req.movers, at = put(Float64Array, ms.flatMap(m => [m[0], m[1], m[2], m[3], m[4], m[5], 0]));
      const nd = x.rn_radar_look(req.n, at, ms.length, req.key[0] >>> 0, req.key[1] >>> 0, req.rain, req.wind, req.keep ? 1 : 0);
      x.rn_free(at);
      const raw = new Float64Array(x.memory.buffer, x.rn_radar_dets(), nd * FIELDS), dets = [], srcs = [];
      const truth = ms.map(m => {                             // each mover's panel, range and radial speed
        const r = Math.hypot(m[0], m[1], m[2]);
        return [panelOf(m[0], m[2]), r, (m[0] * m[3] + m[1] * m[4] + m[2] * m[5]) / r];
      });
      for (let i = 0; i < nd; i++) {
        const f = raw.subarray(i * FIELDS, (i + 1) * FIELDS);
        const d = { panel: f[0], rbin: f[1], dbin: f[2], beam: f[3], power: f[4], thr: f[5], snr: f[6], range: f[7], speed: f[8],
                    bearing: f[11], rho: f[12], elev: f[13] };
        let best = -1, bd = Infinity;                         // the vehicle it came from: the nearest within 2 bins each way
        truth.forEach(([p, r, v], q) => {
          if (p !== d.panel) return;
          const er = (d.range - r) / dr, ev = (((d.speed - v) / dv + NC / 2) % NC + NC) % NC - NC / 2, dd = er * er + ev * ev;
          if (Math.abs(er) <= 2 && Math.abs(ev) <= 2 && dd < bd) { best = req.who[q]; bd = dd; }
        });
        dets.push(d); srcs.push(best);
      }
      const out = { seq: req.seq, gen: req.gen, n: req.n, t: req.t, dets, srcs, hits: x.rn_radar_hits(), ms: 0 };
      if (req.keep) {                                         // per panel: the strongest beam's power, and the cells over threshold
        const P = 4 * NB * NS * NC, pw = new Float64Array(x.memory.buffer, x.rn_radar_power(), P), th = new Float64Array(x.memory.buffer, x.rn_radar_thr(), P);
        const power = new Float32Array(4 * NS * NC), over = new Uint8Array(4 * NS * NC), floor = [];
        for (let p = 0; p < 4; p++) {
          const train = [];
          for (let r = 0; r < NS; r++) for (let k = 0; k < NC; k++) {
            let m = 0, o = 0;
            for (let b = 0; b < NB; b++) {
              const i = ((p * NB + b) * NS + r) * NC + k;
              if (pw[i] > m) m = pw[i];
              if (r >= RMIN && k !== 0 && pw[i] > th[i]) o = 1;
              if (b === 0 && r >= RMIN && k !== 0) train.push(th[i]);
            }
            power[(p * NS + r) * NC + k] = m; over[(p * NS + r) * NC + k] = o;
          }
          train.sort((a, b) => a - b);                        // the CFAR's own estimate of the noise, its median cell
          floor.push(train[train.length >> 1] / consts.alpha / 16);
        }
        Object.assign(out, { power, over, floor });
      }
      out.ms = Date.now() - t0;
      return out;
    }
    return { load, look, towers: () => towers };
  }

  // The looks in the order they were asked for, whatever order they come back in. A new generation (a new mission, or
  // the sensor switched) forgets the old one's looks.
  class Queue {
    constructor(post) { this.post = post; this.gen = 0; this.reset(); }
    reset() { this.gen++; this.sent = 0; this.next = 0; this.back = new Map(); }
    ask(req) { req.seq = this.sent++; req.gen = this.gen; this.post(req); return req.seq; }
    deliver(res) { if (res.gen === this.gen && res.seq >= this.next) this.back.set(res.seq, res); }
    take() {                                                  // the looks back so far that are next in line
      const out = [];
      while (this.back.has(this.next)) { out.push(this.back.get(this.next)); this.back.delete(this.next); this.next++; }
      return out;
    }
    busy() { return this.next < this.sent; }                  // a look is still out: the mission waits
    waiting() { return this.sent - this.next; }
  }

  return { NS, NC, NB, RMIN, PANEL, mix64, lookKey, panelOf, engine, Queue };
})();

// In the page's worker: the core, then looks as they are asked for, answered in turn.
if (typeof importScripts === "function" && typeof self !== "undefined") {
  let eng = null, chain = Promise.resolve();
  async function handle(m) {
    if (m.type === "init") {
      const wasi = { clock_time_get: () => 0, fd_close: () => 0, fd_seek: () => 0, fd_write: () => 0 };
      const { instance } = await WebAssembly.instantiate(m.wasm, { wasi_snapshot_preview1: wasi });
      instance.exports._initialize();
      eng = RADARJS.engine(instance.exports, m.consts);
      self.postMessage({ type: "ready" });
    } else if (m.type === "map") {
      self.postMessage({ type: "map", key: m.map.key, towers: eng.load(m.map) });
    } else if (m.type === "look") {
      const res = eng.look(m.req);
      self.postMessage({ type: "look", res }, res.power ? [res.power.buffer, res.over.buffer] : []);
    }
  }
  self.onmessage = ev => {                                    // one message after another, each waiting for the last
    chain = chain.then(() => handle(ev.data)).catch(e => self.postMessage({ type: "error", message: String(e && e.message || e) }));
  };
}
if (typeof module !== "undefined" && module.exports) module.exports = RADARJS;
