// The page's radar under Node (tests/test_radar.py runs it): robotnav/radar.js with the WebAssembly core, on a map
// that the test hands over as JSON.
//   node tools/radar_check.js map.json
// Prints JSON: a mission run as the console runs it (looks asked for as the clock reaches them; the clock held while
// any look is out; the looks applied as they come back), once with the worker answering at once and once with a
// worker made slow on purpose (answers 0 to 60 ms late, so they come back out of order and the frames run on without
// them), and what each saw.
"use strict";
const fs = require("fs"), path = require("path");
const RADARJS = require(path.join(__dirname, "..", "robotnav", "radar.js"));
const ROOT = path.join(__dirname, "..");

async function core() {
  const wasm = fs.readFileSync(path.join(ROOT, "robotnav", "assets", "robotnav_core.wasm"));
  const wasi = { clock_time_get: () => 0, fd_close: () => 0, fd_seek: () => 0, fd_write: () => 0 };
  const { instance } = await WebAssembly.instantiate(wasm, { wasi_snapshot_preview1: wasi });
  instance.exports._initialize();
  return instance.exports;
}

// Two movers crossing tower 0's reach on straight lines, and a drone circling it: where each is at time t.
function movers(map, t) {
  const [tr, tc] = map.towers[0], out = [];
  const lines = [[-14, -9, 1.2, 0.5, -4.5], [12, -6, -0.7, 1.0, -5.0]];   // (from the eye, 6 m over the ground)
  for (const [x0, z0, vx, vz, dy] of lines) out.push([x0 + vx * t, dy, z0 + vz * t, vx, 0, vz]);
  const w = 0.35, rr = 9;
  out.push([rr * Math.sin(w * t), 3, rr * Math.cos(w * t), rr * w * Math.cos(w * t), 0, -rr * w * Math.sin(w * t)]);
  return { n: 0, rel: out, tower: [tr, tc] };
}

// The console's mission loop, cut down to what touches the radar: frames of dt seconds at `speed`, the towers' looks in
// time order as the clock reaches them, and the clock held while the queue has a look out (as viewer3d.html's frame loop
// does around opsTick).
async function mission(eng, map, slow, seconds, speed) {
  const T = map.towers.length, look = 1.0, applied = [];
  let clock = 0, frames = 0, holds = 0, k = 0;
  const nextLook = map.towers.map((_, n) => look * (n + 1) / T);
  const pending = [];
  const q = new RADARJS.Queue(req => {
    if (!slow) { q.deliver(eng.look(req)); return; }
    const res = eng.look(req);                                       // the answer is worked out now, handed back late
    pending.push(new Promise(ok => setTimeout(() => { q.deliver(res); ok(); }, Math.floor(rng() * 60))));
  });
  let seed = 12345;
  const rng = () => ((seed = (seed * 1103515245 + 12345) % 2147483648) / 2147483648);
  while (clock < seconds) {
    frames++;
    for (const res of q.take()) applied.push({ seq: res.seq, n: res.n, t: res.t, clockAt: clock, dets: res.dets.map(d => [d.panel, d.rbin, d.dbin, d.rho, d.bearing]), srcs: res.srcs });
    if (q.busy()) {                                                  // the mission waits for the radar
      holds++;
      await new Promise(ok => setTimeout(ok, 4));                     // a frame goes by
      continue;
    }
    clock += (1 / 60) * speed;
    for (;;) {
      let n = -1;
      for (let i = 0; i < T; i++) if (nextLook[i] <= clock && (n < 0 || nextLook[i] < nextLook[n])) n = i;
      if (n < 0) break;
      const t = nextLook[n], m = movers(map, t);
      const rel = n === 0 ? m.rel : [];                                // (the movers are around tower 0)
      q.ask({ n, t, key: RADARJS.lookKey(map.seed, k++), movers: rel, who: rel.map((_, i) => i), rain: map.rain, wind: map.wind, keep: false });
      nextLook[n] += look;
    }
  }
  while (q.busy()) { await Promise.all(pending); for (const res of q.take()) applied.push({ seq: res.seq, n: res.n, t: res.t, clockAt: clock, dets: res.dets.map(d => [d.panel, d.rbin, d.dbin, d.rho, d.bearing]), srcs: res.srcs }); }
  return { asked: k, applied, frames, holds };
}

(async () => {
  const map = JSON.parse(fs.readFileSync(process.argv[2], "utf8"));
  const x = await core(), eng = RADARJS.engine(x, map.consts);
  const towers = eng.load(map);
  const out = { towers };
  for (const [name, rain, wind] of [["calm", 0, 0], ["storm", 25, 11]]) {
    map.rain = rain; map.wind = wind;
    const fast = await mission(eng, map, false, 40, 10), slow = await mission(eng, map, true, 40, 10);
    out[name] = { fast: { asked: fast.asked, holds: fast.holds, frames: fast.frames },
                  slow: { asked: slow.asked, holds: slow.holds, frames: slow.frames },
                  inOrder: slow.applied.every((a, i) => a.seq === i) && fast.applied.every((a, i) => a.seq === i),
                  allBack: slow.applied.length === slow.asked && fast.applied.length === fast.asked,
                  timesUp: slow.applied.every((a, i) => i === 0 || a.t >= slow.applied[i - 1].t),
                  same: JSON.stringify(fast.applied.map(a => [a.n, a.t, a.dets, a.srcs])) === JSON.stringify(slow.applied.map(a => [a.n, a.t, a.dets, a.srcs])),
                  clockHeld: slow.applied.every(a => a.clockAt - a.t < 10 / 60 + 1e-9),
                  detections: slow.applied.reduce((s, a) => s + a.dets.length, 0),
                  fromMovers: slow.applied.reduce((s, a) => s + a.srcs.filter(v => v >= 0).length, 0) };
  }
  console.log(JSON.stringify(out));
})();
