// The page's motion layer (robotnav/dynamics.js), run under Node on cases written by Python, so
// tests/test_dynamics.py can hold the physics to numbers: Bruce's sag, settling, slopes, track speeds and every preset
// route; the drones' hover, steady wind and every air route in every weather; the wind's statistics; determinism.
//   node tools/dynamics_check.js cases.json > results.json
// cases.json: { cases: [{ kind, ... }] }; the result is one object per case.
"use strict";
const fs = require("fs"), path = require("path");
const D = require(path.join(__dirname, "..", "robotnav", "dynamics.js"));
const STEP = D.STEP, DEG = 180 / Math.PI;
// flights planned within the limits are flown from their moves, as the page flies them (robotnav/limits.js)
const LIM = require(path.join(__dirname, "..", "robotnav", "limits.js"));
let table = null;
const movesTable = () => { if (!table) { const d = JSON.parse(fs.readFileSync(path.join(__dirname, "..", "robotnav", "assets", "limits.routes.json"), "utf8")); table = LIM.table(d.moves, d.limits); } return table; };
function routeOfMoves(fl, air) {                    // fl: { moves, start }; air: { alt, dz, rows, cols }
  const f = LIM.flight(movesTable(), fl.moves, fl.start, air), at = t => { const o = [0, 0, 0, 0, 0]; f.sample(t, o); return o; };
  return { total: f.total, sample: f.sample, ends: [at(0), at(f.total)] };
}

// ---------------------------------------------------------------- the page's ground and route curves, ported
function groundOf(m) {                              // groundH: linear on the same triangles the terrain mesh draws
  const R = m.rows, C = m.cols, H = m.heights, hAt = (r, c) => H[r * C + c];
  const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
  const h = (x, z) => {
    const c = clamp(x + (C - 1) / 2, 0, C - 1.0001), r = clamp(z + (R - 1) / 2, 0, R - 1.0001);
    const c0 = Math.floor(c), r0 = Math.floor(r), fc = c - c0, fr = r - r0;
    const a = hAt(r0, c0), d = hAt(r0, c0 + 1), b = hAt(r0 + 1, c0), cc = hAt(r0 + 1, c0 + 1);
    return fc + fr <= 1 ? a + (d - a) * fc + (b - a) * fr : cc + (b - cc) * (1 - fc) + (d - cc) * (1 - fr);
  };
  return { h, surf: m.surf, rows: R, cols: C };
}
// THREE.CatmullRomCurve3 (centripetal) with THREE.Curve's arc-length parametrisation, as the page builds a route
function curveOf(pts, divisions) {
  const l = pts.length;
  function getPoint(t, out) {
    const p = (l - 1) * t;
    let ip = Math.floor(p), w = p - ip;
    if (w === 0 && ip === l - 1) { ip = l - 2; w = 1; }
    const p1 = pts[ip], p2 = pts[ip + 1];
    const p0 = ip > 0 ? pts[ip - 1] : [2 * pts[0][0] - pts[1][0], 2 * pts[0][1] - pts[1][1], 2 * pts[0][2] - pts[1][2]];
    const p3 = ip + 2 < l ? pts[ip + 2] : [2 * pts[l - 1][0] - pts[l - 2][0], 2 * pts[l - 1][1] - pts[l - 2][1], 2 * pts[l - 1][2] - pts[l - 2][2]];
    const d2 = (a, b) => (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2;
    let dt0 = Math.pow(d2(p0, p1), 0.25), dt1 = Math.pow(d2(p1, p2), 0.25), dt2 = Math.pow(d2(p2, p3), 0.25);
    if (dt1 < 1e-4) dt1 = 1.0; if (dt0 < 1e-4) dt0 = dt1; if (dt2 < 1e-4) dt2 = dt1;
    for (let k = 0; k < 3; k++) {
      const x0 = p0[k], x1 = p1[k], x2 = p2[k], x3 = p3[k];
      let t1 = (x1 - x0) / dt0 - (x2 - x0) / (dt0 + dt1) + (x2 - x1) / dt1;
      let t2 = (x2 - x1) / dt1 - (x3 - x1) / (dt1 + dt2) + (x3 - x2) / dt2;
      t1 *= dt1; t2 *= dt1;
      const c2 = -3 * x1 + 3 * x2 - 2 * t1 - t2, c3 = 2 * x1 - 2 * x2 + t1 + t2;
      out[k] = x1 + t1 * w + c2 * w * w + c3 * w * w * w;
    }
    return out;
  }
  const lens = [0], a = [0, 0, 0], b = [0, 0, 0];
  getPoint(0, a);
  for (let p = 1; p <= divisions; p++) { getPoint(p / divisions, b); lens.push(lens[p - 1] + Math.hypot(b[0] - a[0], b[1] - a[1], b[2] - a[2])); a[0] = b[0]; a[1] = b[1]; a[2] = b[2]; }
  const total = lens[divisions];
  function uToT(u) {
    const il = lens.length, target = u * total;
    let low = 0, high = il - 1, i = 0;
    while (low <= high) {
      i = Math.floor(low + (high - low) / 2);
      const cmp = lens[i] - target;
      if (cmp < 0) low = i + 1; else if (cmp > 0) high = i - 1; else { high = i; break; }
    }
    i = high;
    if (lens[i] === target) return i / (il - 1);
    return (i + (target - lens[i]) / (lens[i + 1] - lens[i])) / (il - 1);
  }
  const t1 = [0, 0, 0], t2 = [0, 0, 0];
  return {
    len: total,
    pointAt(u, out) { return getPoint(uToT(u), out); },
    tangentAt(u, out) {
      const t = uToT(u); getPoint(Math.max(0, t - 1e-4), t1); getPoint(Math.min(1, t + 1e-4), t2);
      const dx = t2[0] - t1[0], dy = t2[1] - t1[1], dz = t2[2] - t1[2], n = Math.hypot(dx, dy, dz) || 1;
      out[0] = dx / n; out[1] = dy / n; out[2] = dz / n; return out;
    },
  };
}
// a route as the page drives it: points, the curve, distance and time at each point (buildRouteVisual, sAtTime)
function routeOf(pts, stepT) {
  const curve = curveOf(pts, pts.length * 8), n = pts.length, sAt = new Float64Array(n), tAt = new Float64Array(n);
  let cum = 0;
  for (let k = 0; k < n; k++) {
    if (k) { cum += Math.hypot(pts[k][0] - pts[k - 1][0], pts[k][1] - pts[k - 1][1], pts[k][2] - pts[k - 1][2]); tAt[k] = tAt[k - 1] + stepT[k]; }
    sAt[k] = cum;
  }
  const scale = curve.len / (cum || 1);
  for (let k = 0; k < n; k++) sAt[k] *= scale;
  const P = [0, 0, 0], T = [0, 0, 0];
  function sAtTime(tt) {
    const last = n - 1;
    if (last < 1 || tt >= tAt[last]) return [sAt[last] || 0, 0];
    let lo = 0, hi = last;
    while (hi - lo > 1) { const mid = (lo + hi) >> 1; if (tAt[mid] <= tt) lo = mid; else hi = mid; }
    const span = tAt[hi] - tAt[lo], f = span > 0 ? (tt - tAt[lo]) / span : 0;
    return [sAt[lo] + f * (sAt[hi] - sAt[lo]), span > 0 ? (sAt[hi] - sAt[lo]) / span : 0];
  }
  return {
    total: tAt[n - 1], curve,
    sample(t, o) {                                  // the page's sampler (bruceRouteRef)
      const [s, mps] = sAtTime(Math.max(0, t)), u = curve.len > 0 ? Math.min(1, s / curve.len) : 0;
      curve.pointAt(u, P); curve.tangentAt(u, T);
      o[0] = P[0]; o[1] = P[1]; o[2] = P[2]; o[3] = Math.atan2(T[0], T[2]); o[4] = t < 0 ? 0 : mps;
    },
  };
}

// ---------------------------------------------------------------- Bruce
function flatSoil(slope, kind) {                    // an endless plane rising `slope` toward +z, one kind of ground
  const g = { h: (x, z) => slope * z, surf: new Int32Array(4), rows: 2, cols: 2 };
  const soil = D.makeSoil(["Test"], g);
  soil.kinds[0] = Object.assign({ sink: 0, slip: 0, rough: 0, bump: 0.3, mark: 0 }, kind || {});
  return soil;
}
// a plan given as [x, z, yaw, speed] every dt seconds (robotnav/limits.py's drives)
function sampledRef(plan, dt, total) {
  const n = plan.length - 1;
  return D.makeRef((t, o) => {
    const u = Math.max(0, Math.min(t, total)) / dt, k = Math.min(Math.floor(u), n - 1), a = plan[k], b = plan[k + 1];
    const f = Math.min(1, (u - k) * dt / (k === n - 1 ? total - k * dt || dt : dt));   // (the last sample is the end)
    o[0] = a[0] + (b[0] - a[0]) * f; o[1] = 0; o[2] = a[1] + (b[1] - a[1]) * f;
    o[3] = a[2] + Math.atan2(Math.sin(b[2] - a[2]), Math.cos(b[2] - a[2])) * f; o[4] = t < 0 || t > total ? 0 : a[3] + (b[3] - a[3]) * f;
  });
}
const lineRef = (v, yaw = 0, accel = 0) => D.makeRef((t, o) => {
  const tt = Math.max(t, 0), s = v * tt + 0.5 * accel * tt * tt;
  o[0] = Math.sin(yaw) * s; o[1] = 0; o[2] = Math.cos(yaw) * s; o[3] = yaw; o[4] = t < 0 ? 0 : v + accel * tt;
});
const circleRef = (R, v) => D.makeRef((t, o) => {
  const a = v * t / R; o[0] = R * (1 - Math.cos(a)); o[1] = 0; o[2] = R * Math.sin(a); o[3] = a; o[4] = v;
});
// how far each wheel's tread sits below the ground less its sinkage (positive: into the ground), at the current state
function wheelDepth(S, soil) {
  const P = S.P, half = P.gauge / 2, rr = P.r + P.tread, yfd = P.yRest - P.sag, out = [0, 0, 0, 0];
  let worst = -Infinity;
  for (let i = 0; i < P.N; i++) {
    const lx = i < 5 ? half : -half, lz = P.wheelZ[i % 5], w = S.wheel[i];
    const px = S.O[0] + lx * S.ex[0] + yfd * S.ey[0] + lz * S.ez[0], py = S.O[1] + lx * S.ex[1] + yfd * S.ey[1] + lz * S.ez[1],
          pz = S.O[2] + lx * S.ex[2] + yfd * S.ey[2] + lz * S.ez[2];
    soil.at(px, pz, out);
    const bottom = py + (w - rr) * S.ey[1];
    worst = Math.max(worst, soil.ground.h(px, pz) - out[0] - bottom);
  }
  return worst;
}

const KINDS = {
  tank_sag() {
    const S = D.tank(); D.tankSettle(S, lineRef(0), flatSoil(0), 0);
    return { comp: Array.from(S.comp), expected: S.P.m * D.G / (S.P.N * S.P.k), pitch: S.th, roll: S.ph };
  },
  tank_level(c) {                                   // start from rest at speed v: how level after c.after seconds
    const S = D.tank(), ref = lineRef(c.v), soil = flatSoil(0);
    D.tankSettle(S, ref, soil, 0);
    const start = S.th;
    D.tankAdvance(S, ref, soil, c.after);
    return { start_pitch_deg: start * DEG, pitch_deg: S.th * DEG, roll_deg: S.ph * DEG, heave_rate: S.vY };
  },
  tank_slope(c) {                                   // drive up a constant slope; the hull's pitch once settled
    const S = D.tank(c.opts), ref = lineRef(c.v), soil = flatSoil(c.slope);
    D.tankSettle(S, ref, soil, 2); D.tankAdvance(S, ref, soil, 12);
    const P = S.P, dz = P.wheelZ.map(z => z - P.zc), sum2 = 2 * dz.reduce((a, z) => a + z * z, 0);
    let th = Math.atan(c.slope);                    // the static answer: the slope, plus the load the climb moves to the rear
    for (let k = 0; k < 50; k++) th = Math.atan(c.slope) + Math.atan(P.hc * P.m * D.G * Math.sin(th) / (P.k * sum2));
    return { pitch_deg: S.th * DEG, slope_deg: Math.atan(c.slope) * DEG, expected_deg: th * DEG, comp: Array.from(S.comp) };
  },
  tank_tracks(c) {                                  // on a circle: the two tracks' speeds against the plan's
    const S = D.tank(), ref = circleRef(c.radius, c.v), soil = flatSoil(0);
    D.tankSettle(S, ref, soil, 0);
    let worstAvg = 0, worstDiff = 0, rollMax = 0;
    for (let t = 0.5; t < 8; t += 0.25) {
      D.tankAdvance(S, ref, soil, t);
      worstAvg = Math.max(worstAvg, Math.abs((S.vGround[0] + S.vGround[1]) / 2 - S.v));
      worstDiff = Math.max(worstDiff, Math.abs((S.vGround[1] - S.vGround[0]) - S.w * S.P.gauge));
      rollMax = Math.max(rollMax, Math.abs(S.ph));
    }
    // a pivot turn: no speed, turning on the spot: the tracks run opposite ways
    const pivot = D.makeRef((t, o) => { o[0] = 0; o[1] = 0; o[2] = 0; o[3] = 0.5 * t; o[4] = 0; });
    const Q = D.tank(); D.tankSettle(Q, pivot, soil, 1);
    return { worst_avg: worstAvg, worst_diff: worstDiff, yaw_rate: S.w, expect_rate: c.v / c.radius, roll_deg: rollMax * DEG,
             pivot: Q.vGround.slice(), pivot_belt: Q.vBelt.slice() };
  },
  tank_route(c) {                                   // every preset route on a map: the wheels against the ground
    const ground = groundOf(c.map), soil = D.makeSoil(c.map.names, ground), out = [];
    for (const rt of c.routes) {
      const pts = rt.cells.map(([r, cc]) => [cc - (c.map.cols - 1) / 2, c.map.heights[r * c.map.cols + cc] + 0.22, r - (c.map.rows - 1) / 2]);
      const route = routeOf(pts, rt.stepT), ref = D.makeRef(route.sample), S = D.tank();
      D.tankSettle(S, ref, soil, 0);
      let depth = -Infinity, maxComp = 0, minComp = Infinity, pen = 0, pitch = 0, roll = 0, steps = 0;
      const end = Math.ceil((route.total + 2) / STEP);
      const t0 = process.hrtime.bigint();
      for (let k = 1; k <= end; k++) {
        D.tankAdvance(S, ref, soil, k * STEP); steps++;
        depth = Math.max(depth, wheelDepth(S, soil));
        for (let i = 0; i < 10; i++) { maxComp = Math.max(maxComp, S.wheel[i]); minComp = Math.min(minComp, S.wheel[i]); pen = Math.max(pen, S.pen[i]); }
        pitch = Math.max(pitch, Math.abs(S.th)); roll = Math.max(roll, Math.abs(S.ph));
      }
      const us = Number(process.hrtime.bigint() - t0) / 1e3 / steps;
      out.push({ name: rt.name, seconds: route.total, depth_mm: depth * 1e3, max_comp: maxComp, min_comp: minComp, pen_mm: pen * 1e3,
                 pitch_deg: pitch * DEG, roll_deg: roll * DEG, tip_s: S.tipTime, us_per_step: us });
    }
    return { travel: D.TANK.travel, routes: out };
  },
  tank_plans(c) {                                   // drives, as the page has them (cells) or planned (samples): held upright, slopes, turns
    const ground = groundOf(c.map), soil = D.makeSoil(c.map.names, ground), out = [], C = c.map.cols, R = c.map.rows;
    for (const rt of c.routes) {
      let ref, total;
      if (rt.cells) {
        const route = routeOf(rt.cells.map(([r, cc]) => [cc - (C - 1) / 2, c.map.heights[r * C + cc] + 0.22, r - (R - 1) / 2]), rt.stepT);
        ref = D.makeRef(route.sample); total = route.total;
      } else { ref = sampledRef(rt.plan, rt.dt, rt.total); total = rt.total; }
      const S = D.tank(), a = ref.pos(0, [0, 0, 0, 0, 0, 0]).slice(), b = ref.pos(total, [0, 0, 0, 0, 0, 0]).slice(), half = S.P.gauge / 2;
      D.tankSettle(S, ref, soil, 0);
      let side = 0, turn = 0, near = 0;
      for (let k = 1; k * STEP <= total; k++) {
        const was = S.tipTime;
        D.tankAdvance(S, ref, soil, k * STEP);
        const ux = Math.cos(S.yaw) * half, uz = -Math.sin(S.yaw) * half;   // from his middle to a track
        side = Math.max(side, Math.abs(ground.h(S.x + ux, S.z + uz) - ground.h(S.x - ux, S.z - uz)) / (2 * half));
        turn = Math.max(turn, Math.abs(S.w));
        if (Math.min(Math.hypot(S.x - a[0], S.z - a[2]), Math.hypot(S.x - b[0], S.z - b[2])) <= 3) near += S.tipTime - was;
      }
      out.push({ name: rt.name, seconds: total, tip_s: S.tipTime, tip_near_s: near, side, turn_deg: turn * DEG });
    }
    return { routes: out };
  },
  tank_frames(c) {                                  // the same drive drawn at two frame rates: identical states
    const ground = groundOf(c.map), soil = D.makeSoil(c.map.names, ground), rt = c.route;
    const pts = rt.cells.map(([r, cc]) => [cc - (c.map.cols - 1) / 2, c.map.heights[r * c.map.cols + cc] + 0.22, r - (c.map.rows - 1) / 2]);
    const route = routeOf(pts, rt.stepT);
    const run = fps => {
      const ref = D.makeRef(route.sample), S = D.tank(), snaps = [];
      D.tankSettle(S, ref, soil, 0);
      let t = 0, next = 1;
      const dt = c.playback / fps;
      while (next <= c.seconds) {
        t += dt;
        if (t >= next - 1e-9) { D.tankAdvance(S, ref, soil, next); snaps.push([S.k, S.Y, ...S.n, S.vY, S.wx, S.wz, ...S.wheel, ...S.travel]); next++; }
        D.tankAdvance(S, ref, soil, t);
      }
      return snaps;
    };
    const a = run(30), b = run(144);
    let same = a.length === b.length;
    for (let i = 0; same && i < a.length; i++) for (let j = 0; j < a[i].length; j++) if (!Object.is(a[i][j], b[i][j])) { same = false; break; }
    return { same, checks: a.length, sample: a[a.length - 1] };
  },

  // ---------------------------------------------------------------- the drones
  drone_hover(c) {                                  // hovering in still air: thrust m g, the four rotors alike
    const ref = D.makeRef((t, o) => { o[0] = 0; o[1] = 10; o[2] = 0; o[3] = 0; o[4] = 0; o[5] = 1; }), S = D.drone(), W = D.makeWind("calm");
    D.droneSettle(S, ref, W, () => 0, 0);
    for (let t = 1; t <= 10; t++) D.droneAdvance(S, ref, W, () => 0, t);
    return { thrust: S.thrust, weight: S.P.m * D.G, W: Array.from(S.W), err: Math.hypot(...S.err), power: S.power };
  },
  drone_steady(c) {                                 // a steady wind, no gusts: the tilt it settles at, and its error
    const ref = D.makeRef((t, o) => { o[0] = 0; o[1] = 10; o[2] = 0; o[3] = 0; o[4] = 0; o[5] = 1; });
    const out = [];
    for (const U of c.speeds) {
      const wind = { at(x, y, z, h, t, o, g) { o[0] = U * D.WIND_DIR[0]; o[1] = 0; o[2] = U * D.WIND_DIR[2]; if (g) g[0] = g[1] = g[2] = 0; return o; } };
      const S = D.drone();
      D.droneSettle(S, ref, D.makeWind("calm"), () => 0, 0);              // start from still air: the wind arrives at once
      let peak = 0;
      for (let t = 0.05; t <= 40; t += 0.05) { D.droneAdvance(S, ref, wind, () => 0, t); peak = Math.max(peak, Math.hypot(...S.err)); }
      const h = Math.hypot(S.aero[0], S.aero[2]);
      out.push({ speed: U, tilt_deg: S.thrustTilt * DEG, body_deg: S.tilt * DEG, nacelle_deg: S.nac * DEG, expect_deg: Math.atan2(h, S.P.m * D.G - S.aero[1]) * DEG,
                 simple_deg: Math.atan2(h, S.P.m * D.G) * DEG, err: Math.hypot(...S.err), peak, power: S.power });
    }
    return out;
  },
  drone_routes(c) {                                 // every air route on a map, in every weather: limits and tracking
    const g = groundOf(c.map), floor = g.h, out = [];
    for (const fl of c.flights) {
      const route = fl.moves ? routeOfMoves(fl, c.air) : routeOf(fl.pts, fl.stepT), T = [0, 0, 0], o = [0, 0, 0, 0, 0, 0];
      let yaw0, yaw1, p0, p1;
      if (fl.moves) { [p0, p1] = route.ends; yaw0 = p0[3]; yaw1 = p1[3]; }
      else {
        route.curve.tangentAt(0, T); yaw0 = Math.atan2(T[0], T[2]); route.curve.tangentAt(1, T); yaw1 = Math.atan2(T[0], T[2]);
        p0 = fl.pts[0]; p1 = fl.pts[fl.pts.length - 1];
      }
      const F = D.flight((t, q) => route.sample(t, q), route.total,
        { x: p0[0], z: p0[2], g: floor(p0[0], p0[2]), alt: p0[1], yaw: yaw0 }, { x: p1[0], z: p1[2], g: floor(p1[0], p1[2]), alt: p1[1], yaw: yaw1 });
      for (const wx of c.weathers) {
        const ref = D.makeRef(F.sample), W = D.makeWind(wx), S = D.drone();
        D.droneSettle(S, ref, W, floor, -F.pre);
        let sum = 0, n = 0, peak = 0, peakAll = 0, tilt = 0, tmax = 0, tmin = Infinity, steps = 0, demand = 0, nmin = 0, nmax = 0;
        const acc = [0, 0, 0], r = [0, 0, 0, 0, 0, 0], rv = [0, 0, 0];
        // with c.top (what stands on each cell): does its body or a wing tip go below it, away from the pads; how far it drifts
        let body = false, tip = false, above = 0, below = 0, across = 0;
        const under = (x, y, z) => y < c.top[Math.max(0, Math.min(c.map.rows - 1, Math.floor(z + c.map.rows / 2))) * c.map.cols + Math.max(0, Math.min(c.map.cols - 1, Math.floor(x + c.map.cols / 2)))];
        const t0 = process.hrtime.bigint(), end = route.total + F.post;
        for (let k = Math.round(-F.pre / STEP) + 1; k * STEP <= end; k++) {
          steps += D.droneAdvance(S, ref, W, floor, k * STEP);
          const t = S.t;
          if (c.top && t >= 0 && t <= route.total) {
            if (Math.hypot(S.p[0] - p0[0], S.p[2] - p0[2]) > 4 && Math.hypot(S.p[0] - p1[0], S.p[2] - p1[2]) > 4) {
              body = body || under(S.p[0], S.p[1], S.p[2]);
              for (const w of [-1.8, 1.8]) tip = tip || under(S.p[0] + w * S.ex[0], S.p[1] + w * S.ex[1], S.p[2] + w * S.ex[2]);
            }
            ref.pos(t, r); ref.vel(t, rv);
            const dx = S.p[0] - r[0], dy = S.p[1] - r[1], dz = S.p[2] - r[2], v = Math.hypot(rv[0], rv[2]);
            above = Math.max(above, dy); below = Math.max(below, -dy);
            across = Math.max(across, v > 0.5 ? Math.abs(dx * rv[2] - dz * rv[0]) / v : Math.hypot(dx, dz));   // (hovering: any way)
          }
          if (!S.skidLoad) { tilt = Math.max(tilt, S.tilt); nmin = Math.min(nmin, S.nacL, S.nacR); nmax = Math.max(nmax, S.nacL, S.nacR); }   // (in the air)
          tmax = Math.max(tmax, S.Tr[0] + S.Tr[1]);                     // (the rotors' own thrust; ground effect adds to it)
          if (t >= 0 && t <= route.total) {
            const e = Math.hypot(...S.err);
            peakAll = Math.max(peakAll, e); tmin = Math.min(tmin, S.Tr[0] + S.Tr[1]);
            if (t >= 2) { sum += e * e; n++; peak = Math.max(peak, e); }
            ref.acc(t, acc); demand = Math.max(demand, Math.hypot(acc[0], acc[2]));   // what the plan asks of it sideways
          }
        }
        out.push({ name: fl.name, weather: wx, seconds: route.total, rms: Math.sqrt(sum / Math.max(n, 1)), peak, peak_all: peakAll,
                   tilt_deg: tilt * DEG, nacelle_min_deg: nmin * DEG, nacelle_max_deg: nmax * DEG, thrust_max: tmax / S.P.Tmax, thrust_min: tmin, landed: S.landed, demand, ...(c.top ? { body, tip, above, below, across } : {}), end_err: Math.hypot(S.p[0] - ref.pos(S.t, o)[0], S.p[2] - o[2]), skid: S.skidLoad, rotors_end: Math.max(...S.W),
                   us_per_step: Number(process.hrtime.bigint() - t0) / 1e3 / steps });
      }
    }
    return { tilt_max_deg: D.DRONE.tiltMax * DEG, nac_min_deg: D.DRONE.nacMin * DEG, nac_max_deg: D.DRONE.nacMax * DEG, flights: out };
  },
  drone_frames(c) {                                 // a flight drawn at two frame rates: identical states
    const ref = D.makeRef((t, o) => { o[0] = 3 * Math.sin(t / 3); o[1] = 8 + Math.sin(t / 2); o[2] = 5 * t; o[3] = 0; o[4] = 5; o[5] = 1; });
    const run = fps => {
      const S = D.drone(), W = D.makeWind(c.weather), snaps = [];
      D.droneSettle(S, ref, W, () => 0, 0);
      let t = 0, next = 1;
      while (next <= c.seconds) {
        t += c.playback / fps;
        if (t >= next - 1e-9) { D.droneAdvance(S, ref, W, () => 0, next); snaps.push([S.k, ...S.p, ...S.v, ...S.u, S.yaw, S.nac, ...S.W, ...S.integ]); next++; }
        D.droneAdvance(S, ref, W, () => 0, t);
      }
      return snaps;
    };
    const a = run(30), b = run(144);
    let same = a.length === b.length;
    for (let i = 0; same && i < a.length; i++) for (let j = 0; j < a[i].length; j++) if (!Object.is(a[i][j], b[i][j])) { same = false; break; }
    return { same, checks: a.length };
  },

  // ---------------------------------------------------------------- the wind
  wind_stats(c) {                                   // a long record at one point: sigmas and correlation lengths
    const W = D.makeWind(c.weather, c.seed), h = c.height, U = W.mean(h), sig = W.sigmas(h), g = [0, 0, 0], o = [0, 0, 0];
    const N = c.samples, dt = c.dt, ser = [new Float64Array(N), new Float64Array(N), new Float64Array(N)];
    for (let i = 0; i < N; i++) { W.at(0, h, 0, h, i * dt, o, g); ser[0][i] = g[0]; ser[1][i] = g[1]; ser[2][i] = g[2]; }
    const res = [];
    for (let k = 0; k < 3; k++) {
      const s = ser[k], m = s.reduce((a, b) => a + b, 0) / N, v = s.reduce((a, b) => a + (b - m) * (b - m), 0) / N;
      const target = k === 0 ? Math.exp(-1) : 0.5 * Math.exp(-1);   // Dryden's correlation one length along the wind
      let lag = 1, prev = 1, at = 0;
      for (; lag < N / 4; lag++) {
        let acc = 0, cnt = 0;
        for (let i = 0; i + lag < N; i += 2) { acc += (s[i] - m) * (s[i + lag] - m); cnt++; }
        const r = acc / cnt / v;
        if (r < target) { at = lag - 1 + (prev - target) / (prev - r); break; }
        prev = r;
      }
      res.push({ sigma: Math.sqrt(v), sigma_target: sig[k], length: at * dt * U, length_target: sig[3 + k] });
    }
    const again = D.makeWind(c.weather, c.seed), other = D.makeWind(c.weather, c.seed + 1), a = [0, 0, 0], b = [0, 0, 0], q = [0, 0, 0];
    let same = true, differs = false;
    for (let i = 0; i < 500; i++) {
      W.at(3, 7, -2, 7, i * 0.37, a); again.at(3, 7, -2, 7, i * 0.37, b); other.at(3, 7, -2, 7, i * 0.37, q);
      if (a[0] !== b[0] || a[1] !== b[1] || a[2] !== b[2]) same = false;
      if (Math.abs(a[0] - q[0]) > 1e-6) differs = true;
    }
    return { mean: U, components: res, same_seed_same: same, other_seed_differs: differs };
  },
};

const cases = JSON.parse(fs.readFileSync(process.argv[2], "utf8"));
process.stdout.write(JSON.stringify(cases.cases.map(c => KINDS[c.kind](c))));
