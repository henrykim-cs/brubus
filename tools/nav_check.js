// Flying without GPS as the page does it, under Node (tests/test_nav.py runs it): robotnav/nav.js with the WebAssembly
// core, on a map, plans and trips that the test hands over as JSON.
//   node tools/nav_check.js cases.json
// cases.json: { map (as robotnav/radar.js takes it), top: the ground or water, flights: [{ plan: [x, y, height, ...],
// total, name, number, mode }], lost: [{ plan, name, number, start, goal, stealth, early, dots, total }], berths: [{ free, levels, pads, margin, pad }], hold }. Prints JSON:
//   flights: each run as the core gave it; how it ended; and the page's playback of it: how far the ghost's offset is
//            from the run's own error at 30 and 144 frames a second and after going back; how far the drone's path is
//            from the run's; the drone flown along it through the wind, and how it stands at the end
//   lost:    the same for flights that wake up lost, with the step at which each had found itself and its route
//   berths:  the widened airspaces, as strings of 0 and 1
"use strict";
const fs = require("fs"), path = require("path");
const ROOT = path.join(__dirname, "..");
const NAVJS = require(path.join(ROOT, "robotnav", "nav.js")), D = require(path.join(ROOT, "robotnav", "dynamics.js"));
const F = 17;                                       // numbers in a row of the core's table

async function core() {
  const wasm = fs.readFileSync(path.join(ROOT, "robotnav", "assets", "robotnav_core.wasm"));
  const wasi = { clock_time_get: () => 0, fd_close: () => 0, fd_seek: () => 0, fd_write: () => 0 };
  const { instance } = await WebAssembly.instantiate(wasm, { wasi_snapshot_preview1: wasi });
  instance.exports._initialize();
  return instance.exports;
}

function play(job, run, plan, base, map, top, hold) {
  const R = map.rows, C = map.cols, floor = (x, z) => NAVJS.heightAt(top, R, C, x + (C - 1) / 2, z + (R - 1) / 2);
  const fl = NAVJS.flight(run, plan, base, R, C, D.DRONE.skid - 0.06, hold), T = run.table, last = run.n - 1;
  const at = (i, k) => T[i * F + k], b = {}, o = [0, 0, 0, 0, 0, 0];
  let ghost = 0, trail = 0, asked = 0;
  // the ghost's offset at clock t against the run's own error, in a straight line between its two steps
  const check = t => {
    fl.believes(t, b);
    const u = Math.max(0, Math.min(t, fl.end)) / 0.1, i = Math.min(Math.floor(u + 1e-9), last), j = Math.min(i + 1, last), f = Math.max(0, u - i);
    const e = k => (at(i, 6 + k) - at(i, k)) * (1 - f) + (at(j, 6 + k) - at(j, k)) * f;
    ghost = Math.max(ghost, Math.abs(b.dx - e(0)), Math.abs(b.dz - e(1)), Math.abs(b.dy - e(2)));
    asked++;
    return [b.dx, b.dy, b.dz, b.r95, b.state].join();
  };
  const first = check(2.5);
  for (const fps of [30, 144]) for (let k = 0; k / fps < fl.total + fl.post; k++) check(k / fps);
  const same = check(2.5) === first;                // going back shows what was there
  // the path the drone is given goes through the run's true positions, step for step (until the descent, where the
  // drone stands on its skids and the core's point does not)
  for (let i = 0; i <= last && i * 0.1 <= run.total + hold; i++) {
    fl.sample(i * 0.1, o);
    trail = Math.max(trail, Math.abs(o[0] + (C - 1) / 2 - at(i, 0)), Math.abs(o[2] + (R - 1) / 2 - at(i, 1)), Math.abs(o[1] - at(i, 2)));
  }
  // the drone, flown along it in a breeze
  const S = D.drone(), wind = D.makeWind("breeze"), ref = D.makeRef(fl.sample);
  D.droneSettle(S, ref, wind, floor, -fl.pre);
  for (let t = -fl.pre; t < fl.total + fl.post; t += 1 / 60) D.droneAdvance(S, ref, wind, floor, t);
  return { ghost, trail, asked, same, landed: fl.landed, until: fl.until, dots: run.dots,
           rest: { on: S.landed, speed: Math.hypot(S.v[0], S.v[1], S.v[2]), over: S.p[1] - floor(S.p[0], S.p[2]) - D.DRONE.skid,
                   tilt: S.tilt, from: Math.hypot(S.p[0] + (C - 1) / 2 - at(last, 0), S.p[2] + (R - 1) / 2 - at(last, 1)) },
           strip: fl.strip(fl.until, 60), line: [0, 1, 2, 3].map(cover => NAVJS.endLine(fl, cover, true)).concat(NAVJS.endLine(fl, 3, false)) };
}

(async () => {
  const cases = JSON.parse(fs.readFileSync(process.argv[2], "utf8")), map = cases.map, R = map.rows, C = map.cols, out = { flights: [], lost: [], berths: [] };
  if (cases.flights.length) {
    const eng = NAVJS.engine(await core());
    eng.load(map);
    for (const job of cases.flights) {
      const n = job.plan.length / 3, P = job.plan;
      const route = (t, o) => {                     // the plan, straight between its steps, as the page's route would be
        const last = n - 2, i = Math.min(Math.floor(t / 0.1 + 1e-9), last), t0 = i * 0.1, t1 = i === last ? job.total : t0 + 0.1;
        const f = Math.max(0, Math.min(1, (t - t0) / Math.max(1e-9, t1 - t0))), q = k => P[3 * i + k] + (P[3 * (i + 1) + k] - P[3 * i + k]) * f;
        o[0] = q(0) - (C - 1) / 2; o[1] = q(2); o[2] = q(1) - (R - 1) / 2; o[3] = 0; o[4] = 0;
      };
      const end = i => { const x = P[3 * i], y = P[3 * i + 1]; return { x: x - (C - 1) / 2, z: y - (R - 1) / 2, g: NAVJS.heightAt(cases.top, R, C, x, y), alt: P[3 * i + 2], yaw: 0 }; };
      const base = D.flight(route, job.total, end(0), end(n - 1)), plan = NAVJS.planOf(base.sample, job.total, R, C);
      let planned = plan.length === P.length ? 0 : Infinity;
      for (let i = 0; i < P.length && planned < Infinity; i++) planned = Math.max(planned, Math.abs(plan[i] - P[i]));
      const key = NAVJS.flightKey(job.name, job.number);
      const run = eng.fly({ id: "", plan: Float64Array.from(P), total: job.total, key, mode: job.mode, dots: 20 }, R * C);
      out.flights.push({ key, planned, end: run.end, error: run.error, table: Array.from(run.table),
                         play: play(job, run, Float64Array.from(P), base, map, cases.top, cases.hold) });
    }
  }
  if (cases.lost.length) {
    const eng = NAVJS.engine(await core());
    eng.load(map);
    for (const job of cases.lost) {
      const P = job.plan, n = P.length / 3;         // (of the pad's own route only the take-off is flown)
      const end = i => { const x = P[3 * i], y = P[3 * i + 1]; return { x: x - (C - 1) / 2, z: y - (R - 1) / 2, g: NAVJS.heightAt(cases.top, R, C, x, y), alt: P[3 * i + 2], yaw: 0 }; };
      const still = (t, o) => { const e = end(0); o[0] = e.x; o[1] = e.alt; o[2] = e.z; o[3] = 0; o[4] = 0; };
      const base = Object.assign({ top: P[2] }, D.flight(still, (n - 1) * 0.1, end(0), end(n - 1)));
      const run = eng.wake({ id: "", mode: "lost", start: job.start, goal: job.goal, stealth: job.stealth, key: NAVJS.flightKey(job.name, job.number), early: job.early, dots: job.dots }, R * C);
      run.total = job.total;
      const fl = NAVJS.flight(run, null, base, R, C, D.DRONE.skid - 0.06, cases.hold), b = {}, d = [0, 0, 0], shown = [];
      for (const t of [0, 1, run.found * 0.1 - 0.05, run.found * 0.1, run.found * 0.1 + 0.15, fl.until].filter(t => t >= 0)) {
        fl.believes(t, b);
        let near = 0;                               // (the dots are placed from where the drone is; so is the estimate)
        for (let i = 0; i < fl.dots(b); i++) { fl.dot(b, i, d); near += d[2] * Math.hypot(d[0] - b.dx, d[1] - b.dz); }
        shown.push([t, fl.dots(b), near / fl.dots(b), b.r95]);
      }
      out.lost.push({ found: run.found, knew: fl.found, end: run.end, error: run.error, table: Array.from(run.table), voxels: Array.from(run.voxels), nodes: run.nodes,
                      early: Array.from(run.earlyDot), dot: Array.from(run.dot), shown, play: play(job, run, null, base, map, cases.top, cases.hold),
                      never: NAVJS.endLine(Object.assign({}, fl, { landed: false, run: Object.assign({}, run, { end: 0 }) }), 0, false) });
    }
  }
  for (const b of cases.berths) out.berths.push(NAVJS.wideBerth(Uint8Array.from(b.free, Number), b.levels, R, C, b.pads, b.margin, b.pad).join(""));
  process.stdout.write(JSON.stringify(out));
})();
