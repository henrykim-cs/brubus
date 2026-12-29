// What the page works out from a route within the limits (robotnav/limits.js), for tests/test_limits_page.py.
//   node tools/limits_page_check.js cases.json    → one JSON object
// Each case is a map as the page holds it, with the old ground routes (cells) of its preset paths.
"use strict";
const fs = require("fs"), path = require("path"), L = require("../robotnav/limits.js");
const D = JSON.parse(fs.readFileSync(path.join(__dirname, "..", "robotnav", "assets", "limits.routes.json"), "utf8"));
const p = D.limits, mv = L.table(D.moves, p), N = 200, out = [];
const at = (total, n) => Array.from({ length: n + 1 }, (_, i) => i / n * total);
// played forward at so many frames a second, then back: how far any two looks at the same moment are apart
function replay(r) {
  let worst = 0;
  const read = t => { const o = [0, 0, 0, 0, 0]; r.sample(t, o); return o; };
  for (const fps of [30, 144]) {
    const on = [];
    for (let i = 0; i <= r.total * fps; i++) on.push(read(i / fps));
    for (let i = on.length - 1; i >= 0; i -= 5) read(i / fps).forEach((v, k) => { worst = Math.max(worst, Math.abs(v - on[i][k])); });
  }
  return worst;
}
for (const c of JSON.parse(fs.readFileSync(process.argv[2], "utf8"))) {
  const kept = D.maps[c.theme], air = { alt: c.alt, dz: p.dz, rows: c.map.rows, cols: c.map.cols };
  const other = Object.assign({}, c.map, { heights: c.map.heights.map((h, i) => (i === 40 ? h + 0.01 : h)) });
  const nudged = Object.assign({}, c.map, { heights: c.map.heights.map(h => h + 1e-14) });
  const paths = kept.paths.map((q, k) => {
    const row = (d, S) => { const o = d.state(S, {}); return [o.x, o.y, o.head, o.v]; };
    const old = L.drive(c.map, p, c.old[k][0], L.legsOfCells(c.old[k])), now = L.drive(c.map, p, c.old[k][0], L.legsOf(q.drive.legs));
    const flights = ["stealth", "direct"].map(kind => {
      const f = q[kind].flight, F = L.flight(mv, L.movesOf(f.moves), f.start, air), pts = F.points();
      let pull = 0, turn = 0, was = null;
      for (let t = 0; t <= F.total; t += 0.01) {
        pull = Math.max(pull, Math.hypot(...F.pull(t, 0.2)));
        const y = F.yaw(t), s = F.state(t, {});
        if (was !== null && Math.hypot(s.vx, s.vy) > 1) turn = Math.max(turn, Math.abs(Math.atan2(Math.sin(y - was), Math.cos(y - was))));
        was = y;
      }
      return { total: F.total, pull, turn, replay: replay(F), lengths: [pts.pts, pts.idx, pts.cells, pts.voxels, pts.stepT].map(a => a.length), clock: pts.stepT.reduce((a, b) => a + b, 0),
               track: at(F.total, N).map(t => { const o = F.state(t, {}); return [o.x, o.y, o.h, o.vx, o.vy, o.vh]; }) };
    });
    return { old: { total: old.total, steep: old.steep, track: at(old.total, N).map(t => row(old, t)) },
             now: { total: now.total, steep: now.steep, over: now.over, end: now.cells[now.cells.length - 1], replay: replay(now), track: at(now.total, N).map(t => row(now, t)) }, flights };
  });
  out.push({ theme: c.theme, same: L.mapHash(c.map) === kept.hash, nudged: L.mapHash(nudged) === kept.hash, other: L.mapHash(other) === kept.hash, paths });
}
process.stdout.write(JSON.stringify(out));
