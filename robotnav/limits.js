// Motion limits, for the page (README, "Motion limits"): a route planned within the vehicles' limits, rebuilt from its
// moves (robotnav/limits.py). A flight is a chain of the lattice's moves, cubics in time, so where the drone is, how fast
// and with what pull come from the moves' own formulas at any moment, never from points along the way. Bruce's drive is
// worked out from the headings of its legs: corners rounded or turned on the spot, then the quickest speeds; so any of
// today's routes can be driven within his limits too.
//
// The preset paths' routes ship with the page (robotnav/assets/limits.routes.json, with the table of moves). Any other
// trip is planned by the C++ core in a worker (robotnav/viewer3d.html inlines this file and starts a worker from the
// text of radar.js and this one). Everything here is a function of the route's clock, so pausing, going back and
// playing at 10x only read it.
//
// Here x runs along the columns and y along the rows, in metres from the centre of cell (0, 0), as in limits.py. What
// dynamics.js is given has the map's middle at 0: its x and z.
"use strict";
const LIMITSJS = (() => {
  const RJ = typeof RADARJS !== "undefined" ? RADARJS : require("./radar.js");
  const DT = 0.1, TAU = 2 * Math.PI, G = 9.81;
  const DIGITS = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";
  const HEADINGS = [[1, 0], [2, 1], [1, 1], [1, 2], [0, 1], [-1, 2], [-1, 1], [-2, 1],
                    [-1, 0], [-2, -1], [-1, -1], [-1, -2], [0, -1], [1, -2], [1, -1], [2, -1]];
  const LENGTH = HEADINGS.map(([x, y]) => Math.sqrt(x * x + y * y));
  const A = 0.07379180882521663;                              // atan(1/2) in turns
  const TURNS = [0, 1, 2, 3].flatMap(q => [0, A, 0.125, 0.25 - A].map(a => q / 4 + a));
  const clamp = (v, a, b) => (v < a ? a : v > b ? b : v);

  // ---------------------------------------------------------------- the shipped file
  const digits = (text, n) => { const out = []; for (let i = 0; i < text.length; i += n) { let v = 0; for (let k = 0; k < n; k++) v = v * 64 + DIGITS.indexOf(text[i + k]); out.push(v); } return out; };
  const movesOf = text => digits(text, 2);                    // a flight's moves: two digits each
  const legsOf = text => Array.from(text, ch => parseInt(ch, 16));   // a drive's headings: one hex digit each
  // The table of moves: from, to, levels + 1, cells along x and y + 10, hundredths of a second (two digits).
  function table(text, p) {
    const d = digits(text, 1), rows = [], vel = [[0, 0]];
    for (let i = 0; i < d.length; i += 7) rows.push([d[i], d[i + 1], d[i + 2] - 1, d[i + 3] - 10, d[i + 4] - 10, d[i + 5] * 64 + d[i + 6]]);
    for (const s of [p.slow, p.speed]) for (let h = 0; h < 16; h++) vel.push([s * HEADINGS[h][0] / LENGTH[h], s * HEADINGS[h][1] / LENGTH[h]]);
    return { rows, vel, p };
  }
  // A map's fingerprint (robotnav.limits_page.map_hash): the shipped routes are used only on the map they are for. Heights
  // count to the micrometre: the last bits of a map differ with the machine it was made on.
  function mapHash(m) {
    let h = 0x811c9dc5;                                       // FNV-1a, 32 bits
    const eat = bytes => { for (let i = 0; i < bytes.length; i++) h = Math.imul(h ^ bytes[i], 0x01000193) >>> 0; };
    const put = (Type, values) => { const a = Type.from(values); eat(new Uint8Array(a.buffer)); };
    put(Int32Array, [m.rows, m.cols]);
    put(Int32Array, m.heights.map(h => Math.floor(h * 1e6 + 0.5))); put(Int32Array, m.surface); put(Int32Array, m.obstacle);
    put(Float64Array, m.costs); put(Float64Array, [m.max_grade, m.uphill]); put(Int32Array, m.towers.flat());
    return h.toString(16).padStart(8, "0");
  }

  // ---------------------------------------------------------------- a flight
  // mv: table()'s; ids: the moves; start: the voxel it starts from; air: { alt, dz, rows, cols }.
  function flight(mv, ids, start, air) {
    const { rows: R, cols: C } = air, N = R * C, p = mv.p, legs = [];
    let k = Math.floor(start / N), y = Math.floor((start - k * N) / C), x = start - k * N - y * C, at = 0;
    for (const i of ids) {
      const [a, b, dk, dx, dy, n] = mv.rows[i], T = n / 100, v0 = mv.vel[a], v1 = mv.vel[b], T2 = T * T;
      const leg = { t0: at / 100, T, x, y, k, dk, v0, still: !dx && !dy, ax: 6 * dx / T2 - (4 * v0[0] + 2 * v1[0]) / T, ay: 6 * dy / T2 - (4 * v0[1] + 2 * v1[1]) / T,
                    bx: -6 * dx / T2 + (2 * v0[0] + 4 * v1[0]) / T, by: -6 * dy / T2 + (2 * v0[1] + 4 * v1[1]) / T };
      if (dk) { leg.v = (p.climb_accel * T - Math.sqrt(Math.max(p.climb_accel * p.climb_accel * T * T - 4 * p.climb_accel * air.dz, 0))) / 2; leg.up = leg.v / p.climb_accel; }
      legs.push(leg);
      at += n; x += dx; y += dy; k += dk;
    }
    const total = at / 100, S = { x: 0, y: 0, h: 0, vx: 0, vy: 0, vh: 0, ax: 0, ay: 0, ah: 0, leg: 0, u: 0, rise: 0 };
    // which way it faces as it leaves a hover: the pull it leaves with; after the last move, the way it came in
    let last = [0, 1];
    for (let i = legs.length - 1; i >= 0 && last; i--) if (!legs[i].still) { legs.end = Math.atan2(-legs[i].bx, -legs[i].by); last = null; }
    if (last) legs.end = 0;                                   // (straight up and down: it never faces anywhere else)
    for (let i = legs.length - 1, face = legs.end; i >= 0; i--) {
      const q = legs[i];
      if (!q.still) face = Math.hypot(q.v0[0], q.v0[1]) > 0 ? Math.atan2(q.v0[0], q.v0[1]) : Math.atan2(q.ax, q.ay);
      q.face = face;
    }
    function state(t, o) {                                    // position, velocity and pull, by the move it is in
      const tt = clamp(t, 0, total);
      let lo = 0, hi = legs.length - 1;
      while (lo < hi) { const mid = (lo + hi + 1) >> 1; if (legs[mid].t0 <= tt) lo = mid; else hi = mid - 1; }
      const q = legs[lo], u = Math.min(tt - q.t0, q.T), T = q.T, jx = q.bx - q.ax, jy = q.by - q.ay;
      o.leg = lo; o.u = u;
      o.x = q.x + q.v0[0] * u + q.ax * u * u / 2 + jx * u * u * u / (6 * T); o.y = q.y + q.v0[1] * u + q.ay * u * u / 2 + jy * u * u * u / (6 * T);
      o.vx = q.v0[0] + q.ax * u + jx * u * u / (2 * T); o.vy = q.v0[1] + q.ay * u + jy * u * u / (2 * T);
      o.ax = q.ax + jx * u / T; o.ay = q.ay + jy * u / T;
      o.rise = o.vh = o.ah = 0;
      if (q.dk) {
        const a = p.climb_accel, w = T - u;
        if (u < q.up) { o.rise = 0.5 * a * u * u; o.vh = a * u; o.ah = a; }
        else if (w < q.up) { o.rise = air.dz - 0.5 * a * w * w; o.vh = a * w; o.ah = -a; }
        else { o.rise = 0.5 * a * q.up * q.up + q.v * (u - q.up); o.vh = q.v; }
        o.rise *= q.dk; o.vh *= q.dk; o.ah *= q.dk;
      }
      o.h = air.alt[q.k] + o.rise;
      return o;
    }
    // which way it faces: along its velocity; hovering, the way it leaves
    function yaw(o) {
      if (o.vx * o.vx + o.vy * o.vy > 1e-6) return Math.atan2(o.vx, o.vy);
      const q = legs[o.leg];
      if (q.still || 2 * o.u < q.T) return q.face;
      return o.leg + 1 < legs.length ? legs[o.leg + 1].face : legs.end;    // (just arriving)
    }
    return {
      total, moves: ids.length, state, yaw: t => yaw(state(t, S)),
      sample(t, o) {                                          // for dynamics.js, and the page: [x, height, z, heading, speed]
        state(t, S);
        o[0] = S.x - (C - 1) / 2; o[1] = S.h; o[2] = S.y - (R - 1) / 2; o[3] = yaw(S);
        o[4] = t < 0 || t > total ? 0 : Math.sqrt(S.vx * S.vx + S.vy * S.vy + S.vh * S.vh);
      },
      // the pull across the ground at t, along (+: pulling away) and across the way it faces (+: to its right), averaged
      // over `w` seconds: the change of its velocity over them. An average of points in the circle stays inside it.
      pull(t, w) {
        const a = clamp(t - w / 2, 0, total), b = clamp(t + w / 2, 0, total), q = state(a, {}), r = state(b, {});
        const gx = b > a ? (r.vx - q.vx) / (b - a) : 0, gy = b > a ? (r.vy - q.vy) / (b - a) : 0, f = yaw(state(t, S)), s = Math.sin(f), c = Math.cos(f);
        return [gx * s + gy * c, gy * s - gx * c];
      },
      // the route as the page draws and scores it: a point every 0.1 s, the nearest cell and voxel to each
      points() {
        const n = Math.ceil(total / DT - 1e-9) + 1, out = { pts: [], idx: [], cells: [], voxels: [], stepT: [], distance: 0, climb: 0 };
        for (let i = 0, was = 0; i < n; i++) {
          const t = Math.min(i * DT, total);
          state(t, S);
          const q = legs[S.leg], kk = q.k + (2 * Math.abs(S.rise) >= air.dz ? q.dk : 0);
          const r = clamp(Math.floor(S.y + 0.5 + 1e-9), 0, R - 1), c = clamp(Math.floor(S.x + 0.5 + 1e-9), 0, C - 1), pt = [S.x - (C - 1) / 2, S.h, S.y - (R - 1) / 2];
          if (i) { const w = out.pts[i - 1]; out.distance += Math.hypot(pt[0] - w[0], pt[1] - w[1], pt[2] - w[2]); out.climb += Math.max(0, pt[1] - w[1]); }
          out.pts.push(pt); out.idx.push(r * C + c); out.cells.push([r, c]); out.voxels.push(kk * N + r * C + c); out.stepT.push(t - was);
          was = t;
        }
        return out;
      },
    };
  }

  // The most any plan of points asks for sideways (robotnav.limits.pull of as_claimed): straight between them, at the
  // speed the times between them give.
  function mostPull(pts, stepT, w = 0.25) {
    const at = [0];
    for (let i = 1; i < pts.length; i++) at.push(at[i - 1] + stepT[i]);
    const total = at[at.length - 1], a = [0, 0], b = [0, 0], c = [0, 0];
    const pos = (t, o) => {
      const u = clamp(t, 0, total);
      let lo = 0, hi = at.length - 1;
      while (hi - lo > 1) { const mid = (lo + hi) >> 1; if (at[mid] <= u) lo = mid; else hi = mid; }
      const f = at[hi] > at[lo] ? (u - at[lo]) / (at[hi] - at[lo]) : 0;
      o[0] = pts[lo][0] + (pts[hi][0] - pts[lo][0]) * f; o[1] = pts[lo][2] + (pts[hi][2] - pts[lo][2]) * f;
    };
    let most = 0;
    for (let i = 0; i * 0.02 < total; i++) {
      pos(i * 0.02 - w, a); pos(i * 0.02, b); pos(i * 0.02 + w, c);
      most = Math.max(most, Math.hypot(a[0] - 2 * b[0] + c[0], a[1] - 2 * b[1] + c[1]) / (w * w));
    }
    return most;
  }

  // ---------------------------------------------------------------- Bruce
  // One leg from cell (r, c) on heading h (robotnav.limits.make_legs): the seconds its two halves take, its side slope.
  // m: the map as the core takes it (heights, surface, costs, max_grade, uphill).
  function legOf(m, h, r, c) {
    const { rows: R, cols: C } = m, H = (a, b) => m.heights[clamp(a, 0, R - 1) * C + clamp(b, 0, C - 1)], S = (a, b) => m.costs[m.surface[a * C + b]];
    const [dx, dy] = HEADINGS[h], r1 = r + dy, c1 = c + dx, z0 = H(r, c), z1 = H(r1, c1);
    const half = (run, a, b, surf) => { const up = b - a, grade = up / run; return Math.sqrt(run * run + up * up) * surf * (1 + m.uphill * Math.max(grade, 0)); };
    if (LENGTH[h] > 2) {                                      // a knight's leg: between p (straight on) and q (the diagonal)
      const sx = Math.sign(dx), sy = Math.sign(dy), p = [r + (Math.abs(dy) === 2 ? sy : 0), c + (Math.abs(dx) === 2 ? sx : 0)], q = [r + sy, c + sx];
      const hp = H(...p), hq = H(...q), mid = (hp + hq) / 2, run = LENGTH[h] / 2;
      const gx = ((z1 - z0) + (hp - hq)) / 2, gy = hq - hp;
      return { first: half(run, z0, mid, (S(...p) + S(...q)) / 2), second: half(run, mid, z1, S(r1, c1)), side: Math.abs(2 * gy - gx) / LENGTH[h] };
    }
    const secs = half(LENGTH[h], z0, z1, S(r1, c1)) / 2;
    if (dx && dy) return { first: secs, second: secs, side: Math.abs(H(r + dy, c) - H(r, c + dx)) / LENGTH[h] };
    const across = (a, b) => {
      const p = [clamp(a + dx, 0, R - 1), clamp(b + dy, 0, C - 1)], q = [clamp(a - dx, 0, R - 1), clamp(b - dy, 0, C - 1)];
      return Math.abs(H(...p) - H(...q)) / Math.max(Math.abs(p[0] - q[0]) + Math.abs(p[1] - q[1]), 1);
    };
    return { first: secs, second: secs, side: Math.max(across(r, c), across(r1, c1)) };
  }
  const sideFactor = (s, p) => (s <= p.side_full ? 1 : s <= p.side_most ? 1 - (1 - p.side_speed) * (s - p.side_full) / (p.side_most - p.side_full) : p.side_speed);
  const turnOf = (a, b) => { const d = TURNS[b] - TURNS[a]; return d <= -0.5 ? d + 1 : d > 0.5 ? d - 1 : d; };
  function halfTan(a, b) {                                    // tan of half the angle between two headings
    const [x0, y0] = HEADINGS[a], [x1, y1] = HEADINGS[b], cross = x0 * y1 - y0 * x1, dot = x0 * x1 + y0 * y1;
    return cross ? Math.abs(cross) / (LENGTH[a] * LENGTH[b] + dot) : dot > 0 ? 0 : Infinity;
  }
  function corner(a, b, short, v0, v1, p) {                   // [the arc's radius (0: he turns on the spot), his speed on it]
    const angle = Math.abs(turnOf(a, b)) * TAU, stop = angle / p.turn + (v0 + v1) / (2 * p.drive_accel), ht = halfTan(a, b);
    if (ht === Infinity) return [0, 0];
    const half = short / 2, rad = half / ht, v = Math.min(Math.min(v0, v1) / (1 + p.half_gauge / rad), p.turn * rad);
    return rad * angle / v - (half / v0 + half / v1) <= stop ? [rad, v] : [0, 0];
  }
  // The headings of a route given by its cells ([row, col], neighbours or a knight's move apart).
  const legsOfCells = cells => cells.slice(1).map(([r, c], i) => HEADINGS.findIndex(([x, y]) => x === c - cells[i][1] && y === r - cells[i][0]));

  // The quickest drive along legs with these headings (robotnav.limits.drive_legs).
  function drive(m, p, start, hs) {
    const a = p.drive_accel, info = [], parts = [], cells = [start.slice()];
    let [r, c] = start, cut = 0, corners = 0, distance = 0;
    for (const h of hs) {
      const g = legOf(m, h, r, c), f = sideFactor(g.side, p), half = LENGTH[h] / 2, z = m.heights[r * m.cols + c];
      info.push({ h, r, c, va: half / (g.first / f), vb: half / (g.second / f), side: g.side });
      r += HEADINGS[h][1]; c += HEADINGS[h][0]; cells.push([r, c]);
      distance += Math.hypot(LENGTH[h], m.heights[r * m.cols + c] - z);
    }
    info.forEach((q, i) => {                                  // a part: its length, speed limit, where it begins, heading and bend (turns), leg
      const { h } = q, ux = HEADINGS[h][0] / LENGTH[h], uy = HEADINGS[h][1] / LENGTH[h], half = LENGTH[h] / 2, next = info[i + 1], turns = next && next.h !== h;
      let rad = 0, v = 0, nxt = 0;
      if (turns) {
        const short = Math.min(LENGTH[h], LENGTH[next.h]);
        [rad, v] = corner(h, next.h, short, q.vb, next.va, p);
        nxt = rad ? short / 2 : 0; corners++;
      }
      if (half - cut > 1e-12) parts.push({ ln: half - cut, cap: q.va, x: q.c + ux * cut, y: q.r + uy * cut, head: TURNS[h], bend: 0, leg: i });
      if (half - nxt > 1e-12) parts.push({ ln: half - nxt, cap: q.vb, x: q.c + ux * half, y: q.r + uy * half, head: TURNS[h], bend: 0, leg: i });
      if (turns) {
        const bend = turnOf(h, next.h);
        parts.push({ ln: rad * Math.abs(bend) * TAU, cap: rad ? v : 0, x: q.c + ux * (2 * half - nxt), y: q.r + uy * (2 * half - nxt), head: TURNS[h], bend, leg: i });
      }
      cut = nxt;
    });
    const n = parts.length, node = new Array(n + 1).fill(0);
    for (let i = 1; i < n; i++) node[i] = Math.min(parts[i - 1].cap, parts[i].cap);
    for (let i = 0; i < n; i++) node[i + 1] = Math.min(node[i + 1], Math.sqrt(node[i] * node[i] + 2 * a * parts[i].ln));
    for (let i = n - 1; i >= 0; i--) node[i] = Math.min(node[i], Math.sqrt(node[i + 1] * node[i + 1] + 2 * a * parts[i].ln));
    let total = 0;
    parts.forEach((q, i) => {
      const v0 = q.v0 = node[i], v1 = q.v1 = node[i + 1];
      q.t0 = total;
      if (q.ln) {
        const top = q.top = Math.max(v0, v1, Math.min(q.cap, Math.sqrt((v0 * v0 + v1 * v1) / 2 + a * q.ln)));
        q.secs = (top - v0) / a + (top - v1) / a + Math.max(0, q.ln - (2 * top * top - v0 * v0 - v1 * v1) / (2 * a)) / top;
      } else q.secs = Math.abs(q.bend) * TAU / p.turn;
      total += q.secs;
    });
    const steep = info.filter(q => q.side > p.side_most).length, S = {};
    function state(t, o) {                                    // where he is, heading (turns), speed, turning (turns/s), pull, side slope
      const tt = clamp(t, 0, total);
      let lo = 0, hi = n - 1;
      while (lo < hi) { const mid = (lo + hi + 1) >> 1; if (parts[mid].t0 <= tt) lo = mid; else hi = mid - 1; }
      const q = parts[lo], u = clamp(tt - q.t0, 0, q.secs);
      if (!q.ln) {
        o.x = q.x; o.y = q.y; o.head = q.head + q.bend * u / q.secs; o.v = 0; o.rate = q.bend / q.secs; o.a = 0; o.side = info[q.leg].side;
        return o;
      }
      const up = (q.top - q.v0) / a, down = (q.top - q.v1) / a, w = q.secs - u;
      let s;
      if (u < up) { s = q.v0 * u + a * u * u / 2; o.v = q.v0 + a * u; o.a = a; }
      else if (w < down) { s = q.ln - q.v1 * w - a * w * w / 2; o.v = q.v1 + a * w; o.a = -a; }
      else { s = q.v0 * up + a * up * up / 2 + q.top * (u - up); o.v = q.top; o.a = 0; }
      const sn = Math.sin(q.head * TAU), cs = Math.cos(q.head * TAU);
      if (q.bend) {
        const turn = Math.abs(q.bend) * s / q.ln * TAU, rad = q.ln / (Math.abs(q.bend) * TAU), along = rad * Math.sin(turn), off = Math.sign(q.bend) * rad * (1 - Math.cos(turn));
        o.x = q.x + cs * along - sn * off; o.y = q.y + sn * along + cs * off; o.head = q.head + q.bend * s / q.ln; o.rate = q.bend * o.v / q.ln;
        o.side = info[Math.min(info.length - 1, q.leg + (2 * s > q.ln ? 1 : 0))].side;
      } else { o.x = q.x + cs * s; o.y = q.y + sn * s; o.head = q.head; o.rate = 0; o.side = info[q.leg].side; }
      return o;
    }
    return {
      total, steep, corners, distance, cells, legs: hs, state, side: info.reduce((w, q) => Math.max(w, q.side), 0),
      // (over the most he may cross, on legs that aren't the first or the last: his own planner may not)
      over: info.filter((q, i) => i && i < info.length - 1 && q.side > p.side_most).length,
      sample(t, o) {                                          // for dynamics.js, and the page: [x, (his height is the ground's), z, heading, speed]
        state(t, S);
        o[0] = S.x - (m.cols - 1) / 2; o[1] = 0; o[2] = S.y - (m.rows - 1) / 2; o[3] = Math.PI / 2 - TAU * S.head; o[4] = t < 0 || t > total ? 0 : S.v;
      },
    };
  }

  // ---------------------------------------------------------------- the core, given a map: one trip at a time
  // `x` is the module's exports (instantiated and _initialize()d).
  function engine(x) {
    const maps = RJ.engine(x, { dr: 1, dv: 1 });
    const route = () => Array.from(new Int32Array(x.memory.buffer, x.rn_limits_route(), x.rn_limits_route_length()));
    return {
      load(m) { maps.load(m); x.rn_limits_map(); },
      // job: { id, kind: "drive" or "air", start, goal (cells, flat), old: { stealth, direct } (today's voxels) }. Back, as the
      // shipped file has them: a drive's legs, or each flight's moves and today's route flown within the limits; null: no way
      plan(job) {
        const t0 = Date.now(), out = { id: job.id };
        if (job.kind === "drive") {
          out.drive = x.rn_limits_drive(job.start, job.goal) > 0 && x.rn_limits_route_length() ? { legs: route(), nodes: x.rn_limits_nodes() } : null;
          if (out.drive) out.drive.ms = Date.now() - t0;
        } else for (const kind of ["stealth", "direct"]) {
          const t1 = Date.now(), n = x.rn_limits_fly(job.start, job.goal, kind === "stealth" ? 1 : 0);
          const f = n > 0 ? { moves: route(), start: x.rn_limits_start(), berth: x.rn_limits_berth(), time: x.rn_limits_time(), seen: x.rn_limits_seen(), nodes: x.rn_limits_nodes(), ms: Date.now() - t1 } : null;
          const v = job.old[kind];
          let real = null;
          if (v && v.length > 1) {
            const at = x.rn_alloc(4 * v.length);
            new Int32Array(x.memory.buffer, at, v.length).set(v);
            x.rn_limits_flown(at, v.length); x.rn_free(at);
            real = [x.rn_limits_time(), x.rn_limits_seen()];
          }
          out[kind] = { flight: f, flown: real };
        }
        out.ms = Date.now() - t0;
        return out;
      },
    };
  }

  return { DT, G, HEADINGS, TURNS, movesOf, legsOf, table, mapHash, flight, mostPull, legOf, legsOfCells, drive, engine };
})();

// In the page's worker: the core, then the maps and trips as they are asked for, in turn. (radar.js, before this file in
// the worker's text, sets its own handler; this one takes its place.)
if (typeof importScripts === "function" && typeof self !== "undefined") {
  let eng = null, chain = Promise.resolve();
  async function handle(m) {
    if (m.type === "init") {
      const wasi = { clock_time_get: () => 0, fd_close: () => 0, fd_seek: () => 0, fd_write: () => 0 };
      const { instance } = await WebAssembly.instantiate(m.wasm, { wasi_snapshot_preview1: wasi });
      instance.exports._initialize();
      eng = LIMITSJS.engine(instance.exports);
    } else if (m.type === "map") eng.load(m.map);
    else if (m.type === "plan") self.postMessage({ type: "plan", res: eng.plan(m.job) });
  }
  self.onmessage = ev => {
    chain = chain.then(() => handle(ev.data)).catch(e => self.postMessage({ type: "error", message: String(e && e.message || e) }));
  };
}
if (typeof module !== "undefined" && module.exports) module.exports = LIMITSJS;
