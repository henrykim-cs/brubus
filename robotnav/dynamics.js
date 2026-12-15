// How Bruce and the drones move (README, "How Bruce and the drones move"): a motion layer under the planners. The
// planners still decide every route and every time; this file makes each vehicle follow its planned trajectory the
// way a real vehicle would. Bruce rides on ten road wheels with springs and dampers and his tracks work against the
// ground; each drone is a quadrotor whose autopilot flies the plan through the wind.
//
// It is display-only: route timing, detections, tracks, risk, separation and every number the page or the README
// reports keep using the planned state. Plain numbers and arrays, no three.js: the page reads the outputs to pose its
// meshes, and tests/test_dynamics.py runs this file under Node (tools/dynamics_check.js).
//
// One fixed step on the simulation clock (STEP = 1/240 s), accumulated across frames, so a state depends only on the
// clock, never on the frame rate. Everything random comes from seeded generators or from noise indexed by position
// and time, so a replay looks the same every time. After a jump (a restart, a map change, scrubbing) a vehicle is
// put at its equilibrium for that moment instead of being simulated through a transient.
//
//   ref = DYNAMICS.makeRef(sample)               a planned trajectory: sample(t, out) fills out = [x, y, z, yaw, v]
//   soil = DYNAMICS.makeSoil(names, ground)      the ground under Bruce: ground = { h(x, z), surf, rows, cols }
//   tank = DYNAMICS.tank()                       Bruce's state;  DYNAMICS.tankSettle(tank, ref, soil, t)
//   DYNAMICS.tankAdvance(tank, ref, soil, t)     step him to the clock's time t
//
// The page inlines this file (robotnav/scene3d.py).
"use strict";
const DYNAMICS = (() => {
  const STEP = 1 / 240, G = 9.81, TAU = 2 * Math.PI;
  const clamp = (v, a, b) => (v < a ? a : v > b ? b : v);
  const wrapPi = a => a - TAU * Math.floor((a + Math.PI) / TAU);

  // ---------------------------------------------------------------- deterministic randomness
  function mulberry32(a) {                          // the project's seeded generator
    return function () {
      a |= 0; a = (a + 0x6D2B79F5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }
  function hash2(i, j, seed) {                      // a lattice point's value in [0, 1)
    let h = Math.imul(i | 0, 0x27d4eb2d) ^ Math.imul(j | 0, 0x165667b1) ^ Math.imul(seed | 0, 0x9e3779b1);
    h = Math.imul(h ^ (h >>> 15), 0x85ebca6b); h = Math.imul(h ^ (h >>> 13), 0xc2b2ae35);
    return ((h ^ (h >>> 16)) >>> 0) / 4294967296;
  }
  function bumps(x, z, cell, seed) {                // smooth value noise in [0, 1) on a lattice `cell` metres apart
    const u = x / cell, v = z / cell, i = Math.floor(u), j = Math.floor(v);
    let fu = u - i, fv = v - j;
    fu = fu * fu * (3 - 2 * fu); fv = fv * fv * (3 - 2 * fv);
    const a = hash2(i, j, seed), b = hash2(i + 1, j, seed), c = hash2(i, j + 1, seed), d = hash2(i + 1, j + 1, seed);
    return a + (b - a) * fu + (c - a) * fv + (a - b - c + d) * fu * fv;
  }

  // ---------------------------------------------------------------- a planned trajectory, sampled on a fixed grid
  // sample(t, out) fills out = [x, y, z, yaw, v] for the plan at time t. Samples are taken at multiples of REF_DT and
  // interpolated, so what a vehicle feels depends only on the plan and the clock. Rates come from central differences
  // over a window: yaw rate over ±0.1 s, the speed's change over ±0.25 s (the plan's speed steps from cell to cell;
  // the window smooths it into an acceleration a vehicle could have).
  // limit(), if given, is how far the plan is known (a recording still being made): samples past it aren't kept.
  const REF_DT = 1 / 60;
  function makeRef(sample, limit) {
    const cache = new Map(), tmp = [0, 0, 0, 0, 0];
    function at(k) {
      let s = cache.get(k);
      if (!s) {
        sample(k * REF_DT, tmp);
        s = Float64Array.from(tmp);
        if (limit && k * REF_DT > limit()) return s;
        cache.set(k, s);
        if (cache.size > 40000) cache.delete(cache.keys().next().value);
      }
      return s;
    }
    const ref = {
      reset() { cache.clear(); },
      pos(t, out) {                                 // out = [x, y, z, yaw, v], linear between samples (yaw unwrapped)
        const u = t / REF_DT, k = Math.floor(u), f = u - k, a = at(k), b = at(k + 1);
        for (let i = 0; i < 5; i++) out[i] = a[i] + (b[i] - a[i]) * f;
        out[3] = a[3] + wrapPi(b[3] - a[3]) * f;
        return out;
      },
      yawRate(t) { const w = 0.1, a = ref.pos(t - w, _ra)[3], b = ref.pos(t + w, _rb)[3]; return wrapPi(b - a) / (2 * w); },
      accel(t) { const w = 0.25; return (ref.pos(t + w, _rb)[4] - ref.pos(t - w, _ra)[4]) / (2 * w); },
    };
    const _ra = [0, 0, 0, 0, 0], _rb = [0, 0, 0, 0, 0];
    return ref;
  }

  // ---------------------------------------------------------------- the ground under the tracks
  // Each surface sinks the tracks in, lets them slip, and has a roughness (bumps that only stick up, so the drawn
  // ground is never above what the wheels ride on by more than the sinkage). Values are per surface name; between
  // cells they blend over a metre, so the tracks ease into soft sand instead of dropping off a step.
  //   sink: how far the tracks sink in (m)   slip: track slip under drive (fraction)   rough: bump height (m)
  //   bump: the bumps' spacing (m)           mark: how dark the tread marks are (0-1)
  const SOILS = {
    "Grass":        { sink: 0.010, slip: 0.02, rough: 0.004, bump: 0.30, mark: 0.40 },
    "Tall grass":   { sink: 0.015, slip: 0.03, rough: 0.006, bump: 0.30, mark: 0.45 },
    "Firm sand":    { sink: 0.025, slip: 0.06, rough: 0.003, bump: 0.40, mark: 0.55 },
    "Soft sand":    { sink: 0.050, slip: 0.12, rough: 0.004, bump: 0.40, mark: 0.85 },
    "Rocky ground": { sink: 0.000, slip: 0.04, rough: 0.016, bump: 0.18, mark: 0.20 },
    "Oasis grass":  { sink: 0.012, slip: 0.03, rough: 0.004, bump: 0.30, mark: 0.45 },
    "Sand":         { sink: 0.025, slip: 0.07, rough: 0.003, bump: 0.40, mark: 0.60 },
    "Jungle":       { sink: 0.020, slip: 0.05, rough: 0.008, bump: 0.25, mark: 0.55 },
    "Mud":          { sink: 0.040, slip: 0.15, rough: 0.004, bump: 0.30, mark: 0.90 },
    "Gravel":       { sink: 0.005, slip: 0.04, rough: 0.010, bump: 0.15, mark: 0.30 },
  };
  const SOIL_DEFAULT = { sink: 0.010, slip: 0.03, rough: 0.005, bump: 0.30, mark: 0.40 };
  // ground = { h(x, z): the drawn ground's height, surf: surface index per cell (row-major), rows, cols }.
  // Cell (r, c) sits at x = c - (cols - 1) / 2, z = r - (rows - 1) / 2, as on the page.
  function makeSoil(names, ground) {
    const kinds = names.map(n => SOILS[n] || SOIL_DEFAULT), R = ground.rows, C = ground.cols;
    const x0 = -(C - 1) / 2, z0 = -(R - 1) / 2, surf = ground.surf;
    const kindAt = (r, c) => kinds[surf[clamp(r, 0, R - 1) * C + clamp(c, 0, C - 1)]] || SOIL_DEFAULT;
    const soil = {
      kinds, ground,
      // the blended soil at (x, z), into out = [sink, slip, rough, mark]
      at(x, z, out) {
        const u = x - x0, v = z - z0, c = Math.floor(u), r = Math.floor(v), fu = u - c, fv = v - r;
        const a = kindAt(r, c), b = kindAt(r, c + 1), d = kindAt(r + 1, c), e = kindAt(r + 1, c + 1);
        if (a === b && a === d && a === e) {       // (most of the time: one kind of ground all round)
          out[0] = a.sink; out[1] = a.slip; out[3] = a.mark; out[2] = a.rough ? a.rough * bumps(x, z, a.bump, 7) : 0;
          return out;
        }
        const wa = (1 - fu) * (1 - fv), wb = fu * (1 - fv), wd = (1 - fu) * fv, we = fu * fv;
        out[0] = a.sink * wa + b.sink * wb + d.sink * wd + e.sink * we;
        out[1] = a.slip * wa + b.slip * wb + d.slip * wd + e.slip * we;
        out[3] = a.mark * wa + b.mark * wb + d.mark * wd + e.mark * we;
        // bumps: each surface's own pattern, blended by height
        let rough = 0;
        if (a.rough) rough += wa * a.rough * bumps(x, z, a.bump, 7);
        if (b.rough) rough += wb * b.rough * bumps(x, z, b.bump, 7);
        if (d.rough) rough += wd * d.rough * bumps(x, z, d.bump, 7);
        if (e.rough) rough += we * e.rough * bumps(x, z, e.bump, 7);
        out[2] = rough;
        return out;
      },
      // the height the wheels ride on: the drawn ground, less the sinkage, plus the bumps
      contact(x, z, out) { soil.at(x, z, out); return ground.h(x, z) - out[0] + out[2]; },
    };
    return soil;
  }

  // ---------------------------------------------------------------- Bruce: hull, road wheels, springs, tracks
  // Hull-local axes: x across (to the +x track), y up, z forward; the origin is on the ground line midway between the
  // tracks, where the treads touch flat ground at rest. Five road wheels a side ride on trailing arms (modelled as
  // straight-up travel), each with a torsion-bar spring and a damper, stiff bump stops at both ends of the travel,
  // and one-sided contact: a wheel only pushes, and off the ground it hangs at full droop.
  const TANK = (() => {
    const m = 450;                                  // the 28 t Mark IV scaled by volume to quarter size: 28,000 / 64
    const L = 1.84, W = 0.92, Hh = 0.67;            // his box: length, width over the sponsons, height to the cab roof
    const wheelZ = [-0.42, -0.255, -0.09, 0.075, 0.24], gauge = 0.51, travel = 0.10, sag = travel / 3, N = 10;
    const k = m * G / (N * sag);                    // static sag = m g / (N k)
    const zeta = 0.4, c = 2 * zeta * Math.sqrt(k * m / N);   // damping ratio 0.4 in heave
    return {
      m, L, W, H: Hh, Ip: m * (L * L + Hh * Hh) / 12, Ir: m * (W * W + Hh * Hh) / 12, Iy: m * (L * L + W * W) / 12,
      hc: 0.24, zc: -0.09,                          // centre of mass: 0.24 m up (engine and running gear low), over the middle road wheel
      wheelZ, gauge, N, r: 0.075, tread: 0.019, yRest: 0.094,   // wheel centres at rest: 0.094 m up (the old ground circles)
      travel, sag, k, zeta, c,
      bump: 20 * k, bumpC: 3 * c,                   // bump stops: 20 times as stiff (as stiff as the fixed step stays stable for)
      tipLean: 12 * Math.PI / 180, tipK: 40000, tipC: 3000,   // the hold: past 12 degrees of lean against the ground
      edge: 0.06,                                   // the wheels' contact across the 0.13 m track: out to its edges
    };
  })();
  // Rigid contacts [x, y, z]: the track's sloped runs up to the front idler and the rear sprocket (the Mark IV's horns,
  // on the tread face), with no springs, so where they meet the ground (over a crest, into a dip) they push like a
  // bump stop; and the sponsons' lower outer corners, so if he ever leans that far he rests on them.
  TANK.rigid = [];
  for (const sd of [1, -1]) {
    for (const [z, y] of [[0.47, 0.096], [0.661, 0.183], [0.858, 0.274], [0.926, 0.341], [-0.591, 0.075], [-0.716, 0.137], [-0.84, 0.2], [-0.925, 0.289]])
      TANK.rigid.push([sd * TANK.gauge / 2, y, z]);
    for (const z of [-0.24, 0.16]) TANK.rigid.push([sd * 0.458, 0.27, z]);
  }

  function tank(opts) {                             // opts: any of TANK's numbers to change (tests)
    const P = Object.assign({}, TANK, opts || {}), N = P.N;
    return {
      P,
      k: 0, t: 0, ready: false,                     // step count and the clock's time
      Y: 0, vY: 0,                                  // the centre of mass's height and how fast it rises
      n: [0, 1, 0], wx: 0, wz: 0, tipping: false, tipTime: 0,                   // which way his hull's up points, and how fast it tilts (about the world's x, z)
      th: 0, ph: 0,                                 // so: pitch (nose up +) and roll (+x side up +)
      x: 0, z: 0, yaw: 0, v: 0, a: 0, w: 0,         // where the plan has him, its speed, acceleration and yaw rate
      comp: new Float64Array(N), compPrev: new Float64Array(N), force: new Float64Array(N),
      horn: new Float64Array(P.rigid.length), hornPrev: new Float64Array(P.rigid.length),   // how deep each horn or sponson corner is
      cpt: new Float64Array(3 * N), hpt: new Float64Array(3 * P.rigid.length), gs: [0, 0], near: false, projected: 0,
      wheel: new Float64Array(N),                   // each wheel's compression as shown (0 full droop … travel)
      pen: new Float64Array(N),                     // how far past the bump stop the ground pushed it (m)
      vGround: [0, 0], vBelt: [0, 0], travel: [0, 0], // the two tracks (+x side first): speed over the ground, belt speed, belt travel
      soil: [0, 0, 0, 0], slip: 0, sink: 0, mark: 0, rough: 0,
      O: [0, 0, 0], ex: [1, 0, 0], ey: [0, 1, 0], ez: [0, 0, 1],   // the hull's pose: origin and axes in the world
      refOut: [0, 0, 0, 0, 0],
    };
  }

  // The hull's axes. He turns about his own up axis (the tracks pivot him on the ground), so his orientation is the
  // plan's heading, then the least rotation that tips straight up onto his up vector n: his tilt stays put in the world
  // while he turns under it, as it does on a slope.
  function axesOf(yaw, n, out) {
    const c = n[1], wx = n[2], wz = -n[0], k = 1 / (1 + c);        // w = y × n; R v = v + w × v + w × (w × v) / (1 + c)
    const tilt = (vx, vy, vz, e) => {
      const ax = -wz * vy, ay = wz * vx - wx * vz, az = wx * vy;     // w × v (w has no y part)
      e[0] = vx + ax + (-wz * ay) * k; e[1] = vy + ay + (wz * ax - wx * az) * k; e[2] = vz + az + (wx * ay) * k;
      return e;
    };
    const cy = Math.cos(yaw), sy = Math.sin(yaw);
    tilt(cy, 0, -sy, out.ex); out.ey[0] = n[0]; out.ey[1] = n[1]; out.ey[2] = n[2]; tilt(sy, 0, cy, out.ez);
    return out;
  }
  function tankAxes(S) {
    axesOf(S.yaw, S.n, S);
    S.th = Math.asin(Math.max(-1, Math.min(1, S.ez[1]))); S.ph = Math.asin(Math.max(-1, Math.min(1, S.ex[1])));
  }

  // The hull's pose for drawing: from the centre of mass (x, Y, z), the heading and the up vector, the origin and axes.
  function tankPose(P, x, Y, z, yaw, n, out) {
    axesOf(yaw, n, out);
    for (let i = 0; i < 3; i++) out.O[i] = [x, Y, z][i] - P.hc * out.ey[i] - P.zc * out.ez[i];
    return out;
  }

  const _s = [0, 0, 0, 0];
  // Where everything touches the ground, at the current state: each wheel's compression (S.comp) and the point its
  // force acts at (S.cpt, from the centre of mass), each rigid point's depth (S.horn, S.hpt), the soil under him, and
  // the ground's slope along and across his heading (S.gs = [along, across]).
  function tankContacts(S, soil) {
    const T = S.P, ex = S.ex, ey = S.ey, ez = S.ez, half = T.gauge / 2;
    // the centre of mass is where the plan is, at height Y; the hull origin is below and behind it
    const cx = S.x, cy = S.Y, cz = S.z;
    const ox = cx - T.hc * ey[0] - T.zc * ez[0], oy = cy - T.hc * ey[1] - T.zc * ez[1], oz = cz - T.hc * ey[2] - T.zc * ez[2];
    S.O[0] = ox; S.O[1] = oy; S.O[2] = oz;
    const yfd = T.yRest - T.sag, rr = T.r + T.tread, e = T.edge, ey1 = Math.max(ey[1], 0.2);
    let sink = 0, slip = 0, mark = 0, rough = 0, gFront = 0, gRear = 0, gPlus = 0, gMinus = 0;
    for (let i = 0; i < T.N; i++) {
      // a wheel rests on whatever it touches first across its track (either edge, or a crease under the middle); its
      // spring's force acts toward the edge pressed harder, so a downhill edge gives him a longer arm against rolling
      const lx = i < 5 ? half : -half, lz = T.wheelZ[i % 5];
      const wx = ox + lx * ex[0] + yfd * ey[0] + lz * ez[0], wy = oy + lx * ex[1] + yfd * ey[1] + lz * ez[1], wz = oz + lx * ex[2] + yfd * ey[2] + lz * ez[2];
      const ga = soil.contact(wx + e * ex[0], wz + e * ex[2], _s);
      sink += _s[0] / 2; slip += _s[1] / 2; mark += _s[3] / 2; rough += _s[2] / 2;
      const gb = soil.contact(wx - e * ex[0], wz - e * ex[2], _s);
      sink += _s[0] / 2; slip += _s[1] / 2; mark += _s[3] / 2; rough += _s[2] / 2;
      const gc = soil.contact(wx, wz, _s);
      const ca = (ga - wy - e * ex[1]) / ey1 + rr, cb = (gb - wy + e * ex[1]) / ey1 + rr, cc = (gc - wy) / ey1 + rr;
      S.comp[i] = Math.max(ca, cb, cc);
      const pa = Math.max(ca, 0), pb = Math.max(cb, 0), u = e * (pa - pb) / (pa + pb || 1);
      S.cpt[3 * i] = wx + u * ex[0] - cx; S.cpt[3 * i + 1] = wy + u * ex[1] - cy; S.cpt[3 * i + 2] = wz + u * ex[2] - cz;
      const g = (ga + gb) / 2, j = i % 5;
      if (j < 2) gRear += g; else if (j > 2) gFront += g;
      if (i < 5) gPlus += g; else gMinus += g;
    }
    for (let i = 0; i < T.rigid.length; i++) {      // the horns and sponsons: how deep each is (along ey)
      const [lx, ly, lz] = T.rigid[i];
      const px = ox + lx * ex[0] + ly * ey[0] + lz * ez[0], py = oy + lx * ex[1] + ly * ey[1] + lz * ez[1], pz = oz + lx * ex[2] + ly * ey[2] + lz * ez[2];
      S.horn[i] = (soil.contact(px, pz, _s) - py) / ey1;
      S.hpt[3 * i] = px - cx; S.hpt[3 * i + 1] = py - cy; S.hpt[3 * i + 2] = pz - cz;
    }
    let near = false;                               // anything within a centimetre of its stop or of the ground
    for (let i = 0; i < T.N; i++) if (S.comp[i] > T.travel - 0.01) near = true;
    for (let i = 0; i < T.rigid.length; i++) if (S.horn[i] > -0.01) near = true;
    S.near = near;
    S.sink = sink / T.N; S.slip = slip / T.N; S.mark = mark / T.N; S.rough = rough / T.N;
    const run = T.wheelZ[4] + T.wheelZ[3] - T.wheelZ[0] - T.wheelZ[1];
    S.gs[0] = (gFront - gRear) / (run * Math.max(Math.hypot(ez[0], ez[2]), 0.3));
    S.gs[1] = (gPlus - gMinus) / 5 / (T.gauge * Math.max(Math.hypot(ex[0], ex[2]), 0.3));
  }

  // The forces on the hull at the current state (after tankContacts); returns [Ÿ, ω̇x, ω̇z].
  function tankForces(S, dt, out) {
    const T = S.P, ex = S.ex, ey = S.ey, ez = S.ez;
    let F = 0, tx = 0, ty = 0, tz = 0;
    const push = (f, r, k) => {                     // a force f along ey at r[k..k+2] from the centre of mass
      const rx = r[k], ry = r[k + 1], rz = r[k + 2];
      tx += (ry * ey[2] - rz * ey[1]) * f; ty += (rz * ey[0] - rx * ey[2]) * f; tz += (rx * ey[1] - ry * ey[0]) * f;
      F += f;
    };
    for (let i = 0; i < T.N; i++) {
      const comp = S.comp[i];
      let f = 0;
      if (comp > 0) {
        const rate = dt > 0 ? (comp - S.compPrev[i]) / dt : 0;
        f = T.k * comp + T.c * rate;
        if (comp > T.travel) f += T.bump * (comp - T.travel) + T.bumpC * Math.max(rate, 0);
        if (f < 0) f = 0;                           // the ground can only push
      }
      S.force[i] = f;
      if (f) push(f, S.cpt, 3 * i);
    }
    for (let i = 0; i < T.rigid.length; i++) {
      const d = S.horn[i];
      if (d <= 0) continue;
      const rate = dt > 0 ? (d - S.hornPrev[i]) / dt : 0, f = Math.max(0, T.bump * d + T.bumpC * rate);
      if (f) push(f, S.hpt, 3 * i);
    }
    // The tracks hold him to the plan across the ground: whatever force that takes, in the ground's plane (traction
    // along it, grip across it), acting where they touch it, under the centre of mass. That is the load transfer of
    // braking, accelerating, cornering and climbing; on a slope the springs carry m g cos(slope) and the tracks the rest.
    const fx0 = Math.sin(S.yaw), fz0 = Math.cos(S.yaw), lat = S.v * S.w;   // forward, and the turn's sideways pull
    const ax = S.a * fx0 + lat * fz0, az = S.a * fz0 - lat * fx0;          // (a turn with yaw rising bends toward +x)
    const sf = S.gs[0], sx = S.gs[1];
    const gx = sf * fx0 + sx * fz0, gz = sf * fz0 - sx * fx0, nn = Math.hypot(gx, 1, gz);
    const nx = -gx / nn, ny = Math.max(1 / nn, 0.4), nz = -gz / nn;     // the ground's normal (heights: always well up)
    const bx = T.m * ax - F * ey[0], bz = T.m * az - F * ey[2];            // the horizontal force the tracks must add
    const by = -(bx * nx + bz * nz) / ny;                                  // ... in the ground's plane
    S.traction = bx * fx0 + bz * fz0; S.grip = bx * fz0 - bz * fx0;
    const qx = -T.hc * ey[0], qy = -T.hc * ey[1], qz = -T.hc * ey[2];      // where it acts, from the centre of mass
    tx += qy * bz - qz * by; ty += qz * bx - qx * bz; tz += qx * by - qy * bx;
    // Where the plan crosses a side slope steeper than he could hold (the planner limits the grade along a move, not
    // across it), a real Bruce would roll over. The plan says he made it, so past TIP_LEAN of lean against the ground
    // under him a righting moment holds him; the time it acts is counted (S.tipTime), and the README reports it.
    const cx_ = ny * ey[2] - nz * ey[1], cy_ = nz * ey[0] - nx * ey[2], cz_ = nx * ey[1] - ny * ey[0];   // n × ey
    const lean = cx_ * ez[0] + cy_ * ez[1] + cz_ * ez[2];                  // sin of his roll against the ground, + with his +x side up
    const over = Math.abs(lean) - Math.sin(T.tipLean);
    S.tipping = over > 0;
    if (over > 0) {
      const wr = S.wx * ez[0] + S.wz * ez[2];        // how fast he is rolling (about ez)
      const hold = -Math.sign(lean) * T.tipK * over - T.tipC * wr * (Math.sign(wr) === Math.sign(lean) ? 1 : 0);
      tx += hold * ez[0]; ty += hold * ez[1]; tz += hold * ez[2];
    }
    out[0] = (F * ey[1] + by) / T.m - G;
    // tilting: the torque about the world's x and z axes over his inertia seen from them (pitch about ex, roll about
    // ez, yaw about ey); the plan turns him, so the torque about the vertical goes into that
    const I = inertia(S);
    out[1] = (I[2] * tx - I[1] * tz) / I[3];
    out[2] = (I[0] * tz - I[1] * tx) / I[3];
    return out;
  }
  const _I = [0, 0, 0, 0];
  function inertia(S) {                             // [Ixx, Ixz, Izz, det] about the world's horizontal axes
    const T = S.P, ex = S.ex, ey = S.ey, ez = S.ez;
    _I[0] = T.Ip * ex[0] * ex[0] + T.Iy * ey[0] * ey[0] + T.Ir * ez[0] * ez[0];
    _I[1] = T.Ip * ex[0] * ex[2] + T.Iy * ey[0] * ey[2] + T.Ir * ez[0] * ez[2];
    _I[2] = T.Ip * ex[2] * ex[2] + T.Iy * ey[2] * ey[2] + T.Ir * ez[2] * ez[2];
    _I[3] = _I[0] * _I[2] - _I[1] * _I[1];
    return _I;
  }

  // The bump stops and the horns as rigid contacts: after a step, anything still past its stop or into the ground
  // is pushed back out (the least move of height and tilt that clears it, weighted by mass and inertia) and stops
  // moving into the ground. A few Gauss-Seidel sweeps; only when something is near its stop.
  function tankProject(S, soil) {
    const T = S.P;
    tankAxes(S); tankContacts(S, soil);
    let any = false;
    for (let i = 0; i < T.N; i++) if (S.comp[i] > T.travel) any = true;
    for (let i = 0; i < T.rigid.length; i++) if (S.horn[i] > 0) any = true;
    if (!any) return;
    const I = inertia(S), ey1 = Math.max(S.ey[1], 0.2);
    // vertical motion of a point r from a raise a and a tilt (ax, az): a + az rx - ax rz; solve with inverse inertia
    const iI = [I[2] / I[3], -I[1] / I[3], I[0] / I[3]];   // [ixx, ixz, izz]
    let dY = 0, dax = 0, daz = 0;
    for (let sweep = 0; sweep < 4; sweep++) {
      for (let pass = 0; pass < 2; pass++) {
        const n = pass ? T.rigid.length : T.N, pt = pass ? S.hpt : S.cpt;
        for (let i = 0; i < n; i++) {
          const depth = (pass ? S.horn[i] : S.comp[i] - T.travel) * ey1;   // how far up the point must go
          const rx = pt[3 * i], rz = pt[3 * i + 2];
          const moved = dY + daz * rx - dax * rz, need = depth - moved;
          if (need <= 0) continue;
          // the point's vertical response to a unit push: 1/m + r'(I^-1)r' with r' = (-rz, rx) for (ax, az)
          const jx = -rz, jz = rx, w = 1 / T.m + jx * (iI[0] * jx + iI[1] * jz) + jz * (iI[1] * jx + iI[2] * jz);
          const lam = need / w;
          dY += lam / T.m; dax += lam * (iI[0] * jx + iI[1] * jz); daz += lam * (iI[1] * jx + iI[2] * jz);
        }
      }
    }
    // move, and take out the velocity into the ground at the points that were pushed
    S.Y += dY;
    rotateUp(S.n, dax, daz);
    let vY = S.vY, wx = S.wx, wz = S.wz;
    for (let sweep = 0; sweep < 2; sweep++) {
      for (let pass = 0; pass < 2; pass++) {
        const n = pass ? T.rigid.length : T.N, pt = pass ? S.hpt : S.cpt;
        for (let i = 0; i < n; i++) {
          const depth = pass ? S.horn[i] : S.comp[i] - T.travel;
          if (depth <= 0) continue;
          const rx = pt[3 * i], rz = pt[3 * i + 2], jx = -rz, jz = rx;
          const vp = vY + wx * jx + wz * jz;        // the point's vertical speed
          if (vp >= 0) continue;
          const w = 1 / T.m + jx * (iI[0] * jx + iI[1] * jz) + jz * (iI[1] * jx + iI[2] * jz), lam = -vp / w;
          vY += lam / T.m; wx += lam * (iI[0] * jx + iI[1] * jz); wz += lam * (iI[1] * jx + iI[2] * jz);
        }
      }
    }
    S.vY = vY; S.wx = wx; S.wz = wz;
    S.projected = (S.projected || 0) + 1;
  }
  function rotateUp(n, ax, az) {                    // turn the up vector by the small rotation (ax, 0, az)
    const x = n[0] - az * n[1], y = n[1] + az * n[0] - ax * n[2], z = n[2] + ax * n[1], l = Math.hypot(x, y, z);
    n[0] = x / l; n[1] = y / l; n[2] = z / l;
  }

  function tankRefAt(S, ref, t) {
    const p = ref.pos(t, S.refOut);
    S.x = p[0]; S.z = p[2]; S.yaw = p[3]; S.v = p[4];
    S.a = ref.accel(t); S.w = ref.yawRate(t);
  }

  function tankTracks(S, dt) {                      // each track's speed: v ∓ yaw rate × gauge / 2, plus the slip
    const half = S.P.gauge / 2, slip = Math.min(0.5, S.slip * (1 + 2 * Math.abs(S.a) / G));
    S.vGround[0] = S.v - S.w * half; S.vGround[1] = S.v + S.w * half;
    for (let s = 0; s < 2; s++) {
      S.vBelt[s] = S.vGround[s] / (1 - slip);
      S.travel[s] += S.vBelt[s] * dt;
    }
    S.trackSlip = slip;
  }

  function tankShow(S) {                            // the wheels as drawn: on the ground, or hanging at full droop
    const T = S.P;
    for (let i = 0; i < T.N; i++) { const c = S.comp[i]; S.wheel[i] = clamp(c, 0, T.travel); S.pen[i] = Math.max(0, c - T.travel); }
  }

  const _acc = [0, 0, 0];
  // Put him at rest on his suspension at time t: the equilibrium for the ground there and the plan's acceleration and
  // turn at that moment (so a jump shows no transient).
  function tankSettle(S, ref, soil, t) {
    S.k = Math.round(t / STEP); S.t = S.k * STEP;
    tankRefAt(S, ref, S.t);
    // a first guess from the ground: level with the average contact height, tilted like the ground
    const fx = Math.sin(S.yaw), fz = Math.cos(S.yaw);
    const gF = soil.contact(S.x + fx * 0.4, S.z + fz * 0.4, _s), gB = soil.contact(S.x - fx * 0.4, S.z - fz * 0.4, _s);
    const gL = soil.contact(S.x + fz * 0.25, S.z - fx * 0.25, _s), gR = soil.contact(S.x - fz * 0.25, S.z + fx * 0.25, _s);
    const sf = (gF - gB) / 0.8, sx = (gL - gR) / 0.5, gx = sf * fx + sx * fz, gz = sf * fz - sx * fx, nn = Math.hypot(gx, 1, gz);
    S.n = [-gx / nn, 1 / nn, -gz / nn];
    S.Y = (gF + gB) / 2 + S.P.hc;
    S.vY = S.wx = S.wz = 0;
    // relax: the hull's own dynamics with heavy damping and the clock stopped
    for (let n = 0; n < 1200; n++) {
      tankAxes(S);
      tankContacts(S, soil); tankForces(S, 0, _acc);
      S.compPrev.set(S.comp); S.hornPrev.set(S.horn);
      S.vY = (S.vY + _acc[0] * STEP) * 0.9; S.wx = (S.wx + _acc[1] * STEP) * 0.9; S.wz = (S.wz + _acc[2] * STEP) * 0.9;
      tilt(S, STEP);
      if (n > 60 && Math.abs(_acc[0]) < 1e-6 && Math.abs(_acc[1]) < 1e-5 && Math.abs(_acc[2]) < 1e-5) break;
    }
    S.vY = S.wx = S.wz = 0;
    tankAxes(S); tankContacts(S, soil); tankForces(S, 0, _acc); S.compPrev.set(S.comp); S.hornPrev.set(S.horn);
    tankTracks(S, 0); tankShow(S);
    S.ready = true;
  }

  function tilt(S, dt) {                            // move: height, then the up vector turned by the tilt rate
    S.Y += S.vY * dt;
    rotateUp(S.n, S.wx * dt, S.wz * dt);
  }

  function tankStep(S, ref, soil) {                 // one fixed step: forces now, then semi-implicit Euler
    tankAxes(S);
    tankContacts(S, soil); tankForces(S, STEP, _acc);
    S.compPrev.set(S.comp); S.hornPrev.set(S.horn);
    S.vY += _acc[0] * STEP; S.wx += _acc[1] * STEP; S.wz += _acc[2] * STEP;
    tilt(S, STEP);
    if (S.near) tankProject(S, soil);
    if (S.tipping) S.tipTime += STEP;
    tankTracks(S, STEP);
    S.k++; S.t = S.k * STEP;
    tankRefAt(S, ref, S.t);
  }

  // Step to the clock's time t. Going back in time, or a long way forward (over MAX_SKIP seconds), settles him there
  // instead; returns the number of steps taken.
  const MAX_SKIP = 12;
  function tankAdvance(S, ref, soil, t) {
    const target = Math.floor(t / STEP + 1e-9);
    if (!S.ready || target < S.k || (target - S.k) * STEP > MAX_SKIP) { tankSettle(S, ref, soil, target * STEP); return 0; }
    let n = 0;
    while (S.k < target) { tankStep(S, ref, soil); n++; }
    tankAxes(S); tankContacts(S, soil); tankForces(S, 0, _acc);
    tankShow(S);
    return n;
  }

  return {
    STEP, G, REF_DT, mulberry32, bumps, makeRef, SOILS, makeSoil,
    TANK, tank, tankSettle, tankStep, tankAdvance, tankAxes, tankPose,
  };
})();
if (typeof module !== "undefined" && module.exports) module.exports = DYNAMICS;
