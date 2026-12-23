// Flying without GPS, for the page (README, "Flying without GPS"): the C++ core compiled to WebAssembly works a whole
// flight out at once (cpp/src/nav.cpp, the same flights as robotnav/nav.py to the last bit), and this file turns it
// into what the page plays back: the path the drone really flies, where it thinks it is at any moment, the particles,
// the ground its laser measured, and how it ended.
//
// The page works flights out in a worker (robotnav/viewer3d.html inlines this file and starts a worker from the text of
// radar.js and this one; radar.js hands the core its map). Everything here is a function of the flight's clock, so
// pausing, going back and playing at 10x only read it (tools/nav_check.js).
//
// The core's x runs along the columns and its y along the rows, in metres from the centre of cell (0, 0); the page's x
// and z are the same with the map's middle at 0.
"use strict";
const NAVJS = (() => {
  const RJ = typeof RADARJS !== "undefined" ? RADARJS : require("./radar.js");
  const DT = 0.1, FIELDS = 17, DOTS = 333, EARLY = 2000;            // (dots a step; and while it is lost)
  const MODES = { inertial: 0, laser: 2, all: 3 };            // which of the core's rows (nav::MODES) each setting flies
  const FLYING = 0, LANDED = 1, TOUCHED = 2, LEFT = 3;                    // how a flight ends (nav::ENDS' order)
  const STATES = ["OK", "DEGRADED", "LOST"];
  const TREE = 2, ROCK = 1, WATER = 3;
  const clamp = (v, a, b) => (v < a ? a : v > b ? b : v);
  const smooth = q => q * q * (3 - 2 * q);

  // A flight's key: from the map, the path and the route, and the number of the flight (0 unless another is asked for).
  // The setting is no part of it, so every setting meets the same sensor errors.
  function flightKey(name, n) {
    let h = 0x811c9dc5;                                       // FNV-1a, 32 bits
    for (let i = 0; i < name.length; i++) h = Math.imul(h ^ name.charCodeAt(i), 0x01000193) >>> 0;
    return RJ.lookKey(h, n);
  }

  // The plan the core flies: the page's route every 0.1 s, in the core's coordinates, its last row the route's end.
  function planOf(sample, total, rows, cols) {
    const n = Math.ceil(total / DT) + 1, out = new Float64Array(3 * n), o = [0, 0, 0, 0, 0, 0];
    for (let i = 0; i < n; i++) {
      sample(Math.min(i * DT, total), o);
      out[3 * i] = o[0] + (cols - 1) / 2; out[3 * i + 1] = o[2] + (rows - 1) / 2; out[3 * i + 2] = o[1];
    }
    return out;
  }

  // The airspace with a wider berth (robotnav.nav.wide_berth): a voxel is free only if every voxel of its level within
  // `margin` metres is free and on the map; within `pad` metres of the pads it is as it was.
  function wideBerth(free, levels, rows, cols, pads, margin, pad) {
    const N = rows * cols, m = Math.floor(margin), out = new Uint8Array(free.length), disc = [];
    for (let dr = -m; dr <= m; dr++) for (let dc = -m; dc <= m; dc++) if (dr * dr + dc * dc <= margin * margin) disc.push([dr, dc]);
    for (let r = 0; r < rows; r++) for (let c = 0; c < cols; c++) {
      const i = r * cols + c;
      if (pads.some(([a, b]) => (r - a) * (r - a) + (c - b) * (c - b) <= pad * pad)) {
        for (let k = 0; k < levels; k++) out[k * N + i] = free[k * N + i];
        continue;
      }
      if (r < m || c < m || r >= rows - m || c >= cols - m) continue;   // (the disc reaches off the map)
      for (let k = 0; k < levels; k++) {
        let ok = 1;
        for (const [dr, dc] of disc) if (!free[k * N + i + dr * cols + dc]) { ok = 0; break; }
        out[k * N + i] = ok;
      }
    }
    return out;
  }

  // The core, given a map: one whole flight at a time. `x` is the module's exports (instantiated and _initialize()d).
  function engine(x) {
    const maps = RJ.engine(x, { dr: 1, dv: 1 });
    function put(values) {
      const at = x.rn_alloc(values.length * 8);
      new Float64Array(x.memory.buffer, at, values.length).set(values);
      return at;
    }
    const copy = (ptr, len) => new Float64Array(x.memory.buffer, ptr, len);
    // what every flight hands back: n steps of FIELDS numbers, `dots` particles a step (after `found`, if it was lost)
    const read = (req, n, dots, steps, cells) => ({ id: req.id, mode: req.mode, n, dots, end: x.rn_nav_end(), error: x.rn_nav_error(),
      table: copy(x.rn_nav_table(), n * FIELDS).slice(), dot: Float32Array.from(copy(x.rn_nav_dots(), steps * dots * 3)), onboard: copy(x.rn_nav_onboard(), cells).slice() });
    return {
      load(m) { maps.load(m); x.rn_nav_map(); },
      // waking up lost: req = { id, start, goal (cells, flat), stealth, key, early, dots }. Back, besides the rest: the step
      // at which it had found itself (-1: never), the particles up to then, and the route it planned from there
      wake(req, cells) {
        const t0 = Date.now(), n = x.rn_nav_wake(req.start, req.goal, req.stealth ? 1 : 0, req.key[0] >>> 0, req.key[1] >>> 0, req.early, req.dots);
        const found = x.rn_nav_found(), run = read(req, n, req.dots, found < 0 ? 0 : n - found - 1, cells);
        return Object.assign(run, { found, nodes: x.rn_nav_nodes(), early: req.early, earlyDot: Float32Array.from(copy(x.rn_nav_early(), (found < 0 ? n : found + 1) * req.early * 3)),
          voxels: new Int32Array(x.memory.buffer, x.rn_nav_voxels(), x.rn_nav_voxel_count()).slice(), ms: Date.now() - t0 });
      },
      // req = { id, plan (planOf's), total, key: [lo, hi], mode, dots }
      fly(req, cells) {
        const t0 = Date.now(), at = put(req.plan);
        const n = x.rn_nav_fly(at, req.plan.length / 3, req.total, req.key[0] >>> 0, req.key[1] >>> 0, MODES[req.mode], req.dots);
        x.rn_free(at);
        return Object.assign(read(req, n, req.mode === "inertial" ? 0 : req.dots, n, cells), { total: req.total, ms: Date.now() - t0 });
      },
    };
  }

  function heightAt(grid, rows, cols, x, y) {                 // a grid's height at a point: the triangles the page draws
    const c = clamp(x, 0, cols - 1.0001), r = clamp(y, 0, rows - 1.0001), c0 = Math.floor(c), r0 = Math.floor(r), fc = c - c0, fr = r - r0;
    const i = r0 * cols + c0, a = grid[i], d = grid[i + 1], b = grid[i + cols], e = grid[i + cols + 1];
    return fc + fr <= 1 ? a + (d - a) * fc + (b - a) * fr : e + (b - e) * (1 - fc) + (d - e) * (1 - fr);
  }

  // What the page plays back. run: engine.fly's; plan: the planOf it flew; base: DYNAMICS.flight of the plan (the
  // take-off, the route); skid: how high the drone's middle stands over the ground (m).
  // A flight that woke up lost has no plan of the page's to be off from (plan: null): its path is the run's own, and
  // only the take-off is the base's.
  function flight(run, plan, base, rows, cols, skid, hold) {
    const T = run.table, n = run.n, last = n - 1, end = last * DT, np = plan ? plan.length / 3 : 0, total = run.total;
    const landed = run.end === LANDED, drop = total + hold, down = Math.max(end - drop, DT);
    const at = (i, k) => T[i * FIELDS + k];
    // how far the true path is off the plan, along axis k, smooth: a cubic through the steps' positions and velocities
    const off = (i, k) => { const j = clamp(i, 0, last); return plan ? at(j, k) - plan[3 * Math.min(j, np - 1) + k] : at(j, k); };
    function offset(t, k) {
      const u = clamp(t, 0, end) / DT, i = Math.min(Math.floor(u), Math.max(0, last - 1)), f = u - i;
      const a = off(i, k), b = off(i + 1, k), va = i > 0 ? (b - off(i - 1, k)) / 2 : b - a, vb = i + 1 < last ? (off(i + 2, k) - a) / 2 : b - a;
      const f2 = f * f, f3 = f2 * f;
      return a * (2 * f3 - 3 * f2 + 1) + va * (f3 - 2 * f2 + f) + b * (3 * f2 - 2 * f3) + vb * (f3 - f2);
    }
    const yaw = plan ? null : new Float64Array(n);            // which way it goes, over a second round each step
    if (yaw) {
      let was = null, first = 0;
      for (let i = 0; i < n; i++) {
        const a = Math.max(0, i - 5), b = Math.min(last, i + 5), dx = at(b, 0) - at(a, 0), dz = at(b, 1) - at(a, 1);
        if (Math.hypot(dx, dz) > 0.8 * (b - a) * DT) { if (was === null) first = i; was = Math.atan2(dx, dz); }
        yaw[i] = was === null ? 0 : was;
      }
      yaw.fill(yaw[first], 0, first);
    }
    const climb = base.pre - 1.5;                             // (the take-off's 1.5 s of spinning up stay on the pad)
    function sample(t, o) {                                   // the true path: [x, y, z, yaw, speed, rotors armed]
      const tt = Math.min(t, end);
      if (plan || t < 0) base.sample(Math.min(tt, total), o);
      if (!plan) {
        const u = clamp(t, 0, end) / DT, i = Math.min(Math.floor(u), last);
        o[3] = yaw[i];
        if (t < 0) { o[1] += smooth(clamp((t + climb) / climb, 0, 1)) * (at(0, 2) - base.top); return; }
        o[0] = -(cols - 1) / 2; o[1] = 0; o[2] = -(rows - 1) / 2; o[4] = Math.hypot(at(i, 3), at(i, 4));
      }
      if (t < 0) {                                            // GPS is as good as the start is known: off by that much by the top
        const q = smooth(clamp((t + climb) / climb, 0, 1));
        o[0] += q * off(0, 0); o[1] += q * off(0, 2); o[2] += q * off(0, 1);
        return;
      }
      o[0] += offset(tt, 0); o[1] += offset(tt, 2); o[2] += offset(tt, 1); o[5] = 1;
      if (t > total || t > end) o[4] = 0;
      if (landed && t > drop) {
        o[1] += skid * smooth(clamp((t - drop) / down, 0, 1));   // (the core lands a point; the drone stands on its skids)
        o[5] = clamp(1 - (t - end - 0.4) / 1.5, 0, 1);
      }
    }
    // Where it thinks it is, relative to where it is, and the rest of what it knows, at time t of the flight.
    function believes(t, out) {
      const u = clamp(t, 0, end) / DT, i = Math.min(Math.floor(u + 1e-9), last), j = Math.min(i + 1, last), f = clamp(u - i, 0, 1);
      const e = k => { const a = at(i, 6 + k) - at(i, k), b = at(j, 6 + k) - at(j, k); return a + (b - a) * f; };
      out.i = i; out.j = j; out.f = f;
      out.dx = e(0); out.dz = e(1); out.dy = e(2);
      out.off = Math.hypot(out.dx, out.dz);
      out.r95 = at(i, 12) + (at(j, 12) - at(i, 12)) * f;
      out.state = at(i, 13);
      out.x = at(i, 0) + (at(j, 0) - at(i, 0)) * f - (cols - 1) / 2; out.z = at(i, 1) + (at(j, 1) - at(i, 1)) * f - (rows - 1) / 2;
      out.y = at(i, 2) + (at(j, 2) - at(i, 2)) * f;
      return out;
    }
    // Particle d at that moment, relative to the drone: into out [dx, dz, weight]. Between steps a particle moves in a
    // straight line, unless the cloud was drawn anew there: then the dots are other particles.
    // How many there are at a step, where they are kept and from which step on: more while it is lost.
    const searched = run.found === undefined ? -1 : run.found < 0 ? last : run.found;
    const dots = b => (b.i <= searched ? run.early : run.dots);
    function dot(b, d, out) {
      const lost = b.i <= searched, D = lost ? run.early : run.dots, from = lost ? 0 : searched + 1, A = lost ? run.earlyDot : run.dot;
      const p = 3 * ((b.i - from) * D + d), q = 3 * ((b.j - from) * D + d), f = b.i !== searched && at(b.i, 16) === at(b.j, 16) ? b.f : 0;
      const move = k => (f ? A[p + k] + (A[q + k] - A[p + k]) * f : A[p + k]);
      out[0] = move(0) - (cols - 1) / 2 - b.x; out[1] = move(1) - (rows - 1) / 2 - b.z; out[2] = A[p + 2];
      return out;
    }
    const along = new Float64Array(n);                        // metres flown by each step
    for (let i = 1; i < n; i++) along[i] = along[i - 1] + Math.hypot(at(i, 0) - at(i - 1, 0), at(i, 1) - at(i - 1, 1));
    // The last `reach` metres of ground: { s: metres back (negative), map: its map's height along the track it believes,
    // seen: the ground as measured or null, crown: the reading was put down to a treetop }.
    function strip(t, reach) {
      const i1 = Math.min(Math.floor(clamp(t, 0, Math.min(end, total)) / DT + 1e-9), last), out = [];
      for (let i = i1; i >= 0 && along[i1] - along[i] <= reach; i--)
        out.push({ s: along[i] - along[i1], map: heightAt(run.onboard, rows, cols, at(i, 6), at(i, 7)), seen: at(i, 14) ? at(i, 15) : null, crown: at(i, 14) === 2 });
      return out.reverse();
    }
    const x1 = at(last, 0), y1 = at(last, 1), cell = clamp(Math.floor(y1 + 0.5), 0, rows - 1) * cols + clamp(Math.floor(x1 + 0.5), 0, cols - 1);
    return { run, end, total, landed, cell, pre: base.pre, until: Math.min(end, total),
             post: end - total + (landed ? 0.4 + 1.5 + 3 : 5),   // (then a moment to read how it ended)
             found: run.found >= 0 ? run.found * DT : run.found === undefined ? undefined : Infinity,   // (when it knew where it was)
             flown: t => along[Math.min(Math.floor(clamp(t, 0, end) / DT + 1e-9), last)],
             sample, believes, dots, dot, strip };
  }

  // How it ended, in one line. cover: what is on the cell where it ended (0 open, 1 rock, 2 tree, 3 water); sea: whether
  // that water is the sea.
  function endLine(fl, cover, sea) {
    const s = `${Math.round(fl.end)} s`;
    if (fl.run.end === FLYING) return `Still looking for where it is after ${s}`;
    if (fl.run.end === LEFT) return `Left the map after ${s}`;
    if (fl.run.end === TOUCHED) return `Touched ${cover === TREE ? "a tree" : cover === ROCK ? "a rock" : cover === WATER ? "the water" : "the ground"} after ${s}`;
    return `Down ${fl.run.error.toFixed(1)} m from the pad${cover === WATER ? (sea ? ", in the sea" : ", in a pond") : cover === TREE ? ", in a tree" : cover === ROCK ? ", on a rock" : ""}`;
  }

  return { DT, DOTS, EARLY, MODES, STATES, LANDED, TOUCHED, LEFT, flightKey, planOf, wideBerth, engine, heightAt, flight, endLine };
})();

// In the page's worker: the core, then the maps and flights as they are asked for, in turn. (radar.js, before this file
// in the worker's text, sets its own handler; this one takes its place.)
if (typeof importScripts === "function" && typeof self !== "undefined") {
  let eng = null, cells = 0, chain = Promise.resolve();
  async function handle(m) {
    if (m.type === "init") {
      const wasi = { clock_time_get: () => 0, fd_close: () => 0, fd_seek: () => 0, fd_write: () => 0 };
      const { instance } = await WebAssembly.instantiate(m.wasm, { wasi_snapshot_preview1: wasi });
      instance.exports._initialize();
      eng = NAVJS.engine(instance.exports);
    } else if (m.type === "map") { eng.load(m.map); cells = m.map.rows * m.map.cols; }
    else if (m.type === "fly") {
      const run = m.req.mode === "lost" ? eng.wake(m.req, cells) : eng.fly(m.req, cells);
      self.postMessage({ type: "run", run }, [run.table.buffer, run.dot.buffer, run.onboard.buffer].concat(run.earlyDot ? [run.earlyDot.buffer] : []));
    }
  }
  self.onmessage = ev => {
    chain = chain.then(() => handle(ev.data)).catch(e => self.postMessage({ type: "error", message: String(e && e.message || e) }));
  };
}
if (typeof module !== "undefined" && module.exports) module.exports = NAVJS;
