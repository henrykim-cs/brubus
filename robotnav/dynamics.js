// How Bruce and the drones move (README, "How Bruce and the drones move"): a motion layer under the planners. The
// planners still decide every route and every time; this file makes each vehicle follow its planned trajectory the
// way a real vehicle would. Bruce rides on ten road wheels with springs and dampers and his tracks work against the
// ground; each drone is a tiltrotor whose autopilot flies the plan through the wind.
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
  // sample(t, out) fills out = [x, y, z, yaw, v, arm] for the plan at time t (arm: a drone's rotors armed, 0 to 1;
  // Bruce leaves it). Samples are taken at multiples of REF_DT and interpolated, so what a vehicle feels depends only on
  // the plan and the clock. Rates come from central differences over windows: yaw rate over ±0.1 s, velocity over
  // ±0.05 s, accelerations over ±0.25 s (the plan's speed steps from cell to cell; the window smooths that into an
  // acceleration a vehicle could have).
  // limit(), if given, is how far the plan is known (a recording still being made): samples past it aren't kept.
  const REF_DT = 1 / 60, NREF = 6;
  function makeRef(sample, limit) {
    const cache = new Map(), tmp = new Array(NREF).fill(0);
    function at(k) {
      let s = cache.get(k);
      if (!s) {
        tmp[5] = 0;
        sample(k * REF_DT, tmp);
        s = Float64Array.from(tmp);
        if (limit && k * REF_DT > limit()) return s;
        cache.set(k, s);
        if (cache.size > 40000) cache.delete(cache.keys().next().value);
      }
      return s;
    }
    const _ra = new Array(NREF).fill(0), _rb = new Array(NREF).fill(0), _rc = new Array(NREF).fill(0);
    const ref = {
      reset() { cache.clear(); },
      pos(t, out) {                                 // out = [x, y, z, yaw, v, arm], linear between samples (yaw unwrapped)
        const u = t / REF_DT, k = Math.floor(u), f = u - k, a = at(k), b = at(k + 1);
        for (let i = 0; i < NREF; i++) out[i] = a[i] + (b[i] - a[i]) * f;
        out[3] = a[3] + wrapPi(b[3] - a[3]) * f;
        return out;
      },
      yawRate(t) { const w = 0.1, a = ref.pos(t - w, _ra)[3], b = ref.pos(t + w, _rb)[3]; return wrapPi(b - a) / (2 * w); },
      accel(t) { const w = 0.25; return (ref.pos(t + w, _rb)[4] - ref.pos(t - w, _ra)[4]) / (2 * w); },
      vel(t, out) {                                 // the planned position's velocity
        const w = 0.05, a = ref.pos(t - w, _ra), b = ref.pos(t + w, _rb);
        for (let i = 0; i < 3; i++) out[i] = (b[i] - a[i]) / (2 * w);
        return out;
      },
      acc(t, out) {                                 // ... and its acceleration
        const w = 0.25, a = ref.pos(t - w, _ra), b = ref.pos(t + w, _rb), c = ref.pos(t, _rc);
        for (let i = 0; i < 3; i++) out[i] = (b[i] - 2 * c[i] + a[i]) / (w * w);
        return out;
      },
    };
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
      refOut: [0, 0, 0, 0, 0, 0],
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

  // ---------------------------------------------------------------- the wind
  // A mean wind that grows with height above the ground (power-law shear, exponent 1/7, from its speed at 20 ft), and
  // Dryden turbulence in the low-altitude form of MIL-HDBK-1797 / MIL-F-8785C: with h in feet and W20 the wind at 20 ft,
  //   sigma_w = 0.1 W20,  sigma_u = sigma_v = sigma_w / (0.177 + 0.000823 h)^0.4,
  //   L_w = h,  L_u = L_v = h / (0.177 + 0.000823 h)^1.2   (h at least 10 ft; u along the mean wind, w up).
  // The turbulence is a frozen field carried along by the mean wind (Taylor's hypothesis, as the Dryden form assumes),
  // built from MODES seeded cosine waves per component whose wavenumbers along the wind are drawn from the Dryden
  // spectra, so the correlation along the wind is Dryden's: exp(-r/L) for u, (1 - r/2L) exp(-r/L) for v and w. Each
  // wave also leans a little across the wind and up, so points side by side don't feel quite the same gust. It is a
  // function of place and time only, so a replay meets the same gusts.
  const WIND_DIR = (() => { const l = Math.hypot(0.86, 0.5); return [0.86 / l, 0, 0.5 / l]; })();   // the way the trees sway
  const WEATHER = {
    calm:   { name: "Calm",   w20: 0,  rain: 0, cloud: 0 },
    breeze: { name: "Breeze", w20: 3,  rain: 0, cloud: 0 },
    windy:  { name: "Windy",  w20: 7,  rain: 0, cloud: 0.4 },
    storm:  { name: "Storm",  w20: 11, rain: 1, cloud: 1 },
  };
  const FT = 0.3048, MODES = 48;
  function drydenAt(h) {                            // per metre per second of W20: [sigma_u, sigma_w, L_u, L_w] (metres)
    const hf = Math.max(h / FT, 10), a = 0.177 + 0.000823 * hf;
    return [0.1 / Math.pow(a, 0.4), 0.1, hf / Math.pow(a, 1.2) * FT, hf * FT];
  }
  function transverseK(q) {                         // inverse CDF of the Dryden v/w spectrum (1 + 3k²)/(1 + k²)² on k >= 0
    let lo = 0, hi = 1;
    const F = k => (2 * Math.atan(k) - k / (1 + k * k)) / Math.PI;
    while (F(hi) < q) hi *= 2;
    for (let i = 0; i < 60; i++) { const m = (lo + hi) / 2; if (F(m) < q) lo = m; else hi = m; }
    return (lo + hi) / 2;
  }
  function makeWind(preset, seed = 20170) {
    const W = WEATHER[preset] || WEATHER.breeze, rnd = mulberry32(seed), dx = WIND_DIR[0], dz = WIND_DIR[2];
    const gauss = () => Math.sqrt(-2 * Math.log(1 - rnd())) * Math.cos(2 * Math.PI * rnd());
    const modes = [0, 1, 2].map(c => {              // u, v, w
      const k = new Float64Array(MODES), across = new Float64Array(MODES), up = new Float64Array(MODES), ph = new Float64Array(MODES);
      for (let n = 0; n < MODES; n++) {
        const q = (n + rnd()) / MODES;              // stratified draws from the spectrum
        k[n] = Math.min(60, c === 0 ? Math.tan(Math.PI * q / 2) : transverseK(q));
        across[n] = 0.5 * gauss(); up[n] = 0.5 * gauss(); ph[n] = 2 * Math.PI * rnd();
      }
      return { k, across, up, ph };
    });
    const amp = Math.sqrt(2 / MODES);
    return {
      preset, w20: W.w20, dir: WIND_DIR,
      mean(h) { return W.w20 * Math.pow(Math.max(h, 0.5) / 6.096, 1 / 7); },   // the mean wind's speed h metres up
      // the wind at (x, y, z), h metres above the ground, at time t: out = [wx, wy, wz]; gust = [u, v, w] if given
      at(x, y, z, h, t, out, gust) {
        if (!W.w20) { out[0] = out[1] = out[2] = 0; if (gust) gust[0] = gust[1] = gust[2] = 0; return out; }
        const U = this.mean(h), D = drydenAt(h), along = x * dx + z * dz - U * t, side = x * dz - z * dx;
        let u = 0, v = 0, w = 0;
        for (let c = 0; c < 3; c++) {
          const m = modes[c], L = c === 2 ? D[3] : D[2], sig = W.w20 * (c === 2 ? D[1] : D[0]);
          let sum = 0;
          for (let n = 0; n < MODES; n++) sum += Math.cos(m.k[n] / L * (along + m.across[n] * side + m.up[n] * y) + m.ph[n]);
          const val = sum * amp * sig;
          if (c === 0) u = val; else if (c === 1) v = val; else w = val;
        }
        if (gust) { gust[0] = u; gust[1] = v; gust[2] = w; }
        out[0] = (U + u) * dx + v * dz; out[1] = w; out[2] = (U + u) * dz - v * dx;
        return out;
      },
      sigmas(h) { const D = drydenAt(h); return [W.w20 * D[0], W.w20 * D[0], W.w20 * D[1], D[2], D[2], D[3]]; },
    };
  }

  // ---------------------------------------------------------------- the drones: tiltrotors with an autopilot
  // Each drone is a small tiltrotor: a fuselage, a straight wing, a V-tail, and on each wingtip a nacelle carrying a
  // 1.2 m rotor that tilts from straight up (0) toward straight ahead. Up to about 17 m/s through the air, as on these
  // routes, it flies in helicopter mode: the nacelles tilt forward and back to move and to lean into the wind, the
  // body rolls to move sideways (the two rotors' thrust differs), and the nacelles tilt apart to turn it; the body
  // stays nearly level. Rigid body; forces: the rotors' thrust along the nacelles (each rotor's speed lags its command
  // by TAU_R; ground effect near the ground, Cheeseman-Bennett, capped); gravity; quadratic drag of the body over an
  // area that depends on which way the air meets it; the rotors' H-force across their discs, in proportion to thrust;
  // the wing's lift in forward flight; and the skids on the ground.
  // The autopilot is never told the wind: a position and velocity loop (PD, with a disturbance observer that learns the
  // push of the air from what it feels) and the plan's acceleration fed forward ask for a thrust vector. Its sideways
  // part sets the body's roll, its forward part the nacelles' tilt (past the nacelles' range, the body pitches too),
  // and along the rotors' axis it is the collective thrust. Roll, pitch and the nacelles follow with first-order lags
  // and rate limits (the closed attitude loop); a mixer splits the collective and the roll moment between the two rotors
  // and the yaw moment into the nacelles' differential tilt (the pitch moment goes to the rotors' cyclic, not modelled).
  const DRONE = (() => {
    const m = 20, arm = 1.2, R = 0.6, Whover = 150;
    const kT = m * G / 2 / (Whover * Whover), Tmax = 2 * m * G;                    // it hovers at half its thrust
    return {
      m, arm, R, A: Math.PI * R * R, rho: 1.225, kT, Tmax, Whover, Wmax: Math.sqrt(Tmax / 2 / kT), Widle: 0.5 * Whover,
      tauR: 0.08,                                   // rotor time constant (s): big, slow rotors
      I: [4.5, 9.0, 6.5],                           // about body x (across), y (up), z (forward): two 2 kg nacelles 1.2 m out, wing and body
      CdAside: 0.25, CdAtop: 0.7, kRD: 0.01,        // drag area edge-on and flat to the air (m²: the wing counts flat); rotor H-force (N per N per m/s)
      wingS: 0.6, CL0: 0.3, CLa: 4.5, CLmax: 1.1,   // the wing: area (m²), lift at zero angle, per radian, at most
      tiltMax: 35 * Math.PI / 180,                  // the body's tilt (roll and pitch together), at most
      nacMin: -20 * Math.PI / 180, nacMax: 60 * Math.PI / 180, nacRate: 2.0, tauNac: 0.1, yawTilt: 10 * Math.PI / 180,
      tauAtt: 0.12, rateMax: 2.5, tauYaw: 0.5, yawRateMax: 1.2, crabMax: 70 * Math.PI / 180,
      Kp: 6.0, Kd: 5.0, tauD: 0.4, dMax: 15,        // position loop (1/s², 1/s); the disturbance observer's lag (s) and limit (m/s²)
      FM: 0.7,                                      // rotors' figure of merit (power)
      skid: 0.33, skidPts: [[0.25, 0.4], [-0.25, 0.4], [0.25, -0.4], [-0.25, -0.4]],   // body centre over the skids; skid ends
      skidK: 10000, skidC: 650, mu: 0.8, hubUp: 0.12, hubOut: 0.32,   // the rotor hubs: up from the wing, out along the nacelle
      rotors: [[1, 0, 1], [-1, 0, -1]],             // [x, z, spin]: right and left, turning opposite ways
    };
  })();

  function drone(opts) {
    const P = Object.assign({}, DRONE, opts || {});
    return {
      P, k: 0, t: 0, ready: false,
      p: [0, 0, 0], v: [0, 0, 0], u: [0, 1, 0], yaw: 0, w: [0, 0, 0],   // position, velocity, body up, heading, angular velocity
      nac: 0, nacL: 0, nacR: 0, tdir: [0, 1, 0],    // the nacelles' tilt (and each one's, with the yaw's split), the thrust's direction
      integ: [0, 0, 0], vPrev: [0, 0, 0], tPrev: [0, 1, 0], thrustPrev: 0, W: new Float64Array(2), Wcmd: new Float64Array(2), Tr: new Float64Array(2),
      thrust: 0, ge: 1, power: 0, tilt: 0, thrustTilt: 0, lift: 0, landed: false, skidLoad: 0,
      wind: [0, 0, 0], gust: [0, 0, 0], err: [0, 0, 0], ex: [1, 0, 0], ey: [0, 1, 0], ez: [0, 0, 1],
      r: new Array(NREF).fill(0), rv: [0, 0, 0], ra: [0, 0, 0], Fd: [0, 0, 0], aero: [0, 0, 0], hdg: 0, path: 0, crab: 0,
    };
  }
  function thrustDir(S, nac, out) {                 // the rotors' axis: the body's up turned forward by the nacelles' tilt
    const c = Math.cos(nac), s = Math.sin(nac);
    for (let i = 0; i < 3; i++) out[i] = c * S.u[i] + s * S.ez[i];
    return out;
  }
  // ground(x, z): the height under a drone (land or water); wind: makeWind(...)
  function droneAero(S, wind, ground, out) {        // body drag, the rotors' H-force and the wing's lift, into out
    const P = S.P, u = S.u, t = S.tdir, h = S.p[1] - ground(S.p[0], S.p[2]);
    if (S.k % 4 === 0 || !S.ready) wind.at(S.p[0], S.p[1], S.p[2], h, S.t, S.wind, S.gust);   // the wind, 60 times a second
    const rx = S.v[0] - S.wind[0], ry = S.v[1] - S.wind[1], rz = S.v[2] - S.wind[2], sp = Math.hypot(rx, ry, rz);
    const flat = sp > 1e-9 ? Math.abs(rx * u[0] + ry * u[1] + rz * u[2]) / sp : 0;   // how squarely the air meets the wing
    const area = P.CdAside * Math.sqrt(1 - flat * flat) + P.CdAtop * flat;
    const q = 0.5 * P.rho * area * sp, rt = rx * t[0] + ry * t[1] + rz * t[2], k = P.kRD * S.thrust;
    out[0] = -q * rx - k * (rx - rt * t[0]); out[1] = -q * ry - k * (ry - rt * t[1]); out[2] = -q * rz - k * (rz - rt * t[2]);
    S.airParasite = q * sp * sp;                    // power lost to the body's drag (W)
    // the wing: lift along the body's up axis from the forward airspeed, at the angle the air comes up at
    const vf = rx * S.ez[0] + ry * S.ez[1] + rz * S.ez[2];
    S.lift = 0;
    if (vf > 1) {
      const alpha = Math.atan2(-(rx * u[0] + ry * u[1] + rz * u[2]), vf);
      const CL = Math.max(-0.3, Math.min(P.CLmax, P.CL0 + P.CLa * alpha));
      S.lift = 0.5 * P.rho * vf * vf * P.wingS * CL;
      for (let i = 0; i < 3; i++) out[i] += S.lift * u[i];
    }
    return sp;
  }
  function rotateVec(v, ax, ay, az, ang) {          // turn v about the unit axis by ang (Rodrigues)
    const c = Math.cos(ang), s = Math.sin(ang), d = (ax * v[0] + ay * v[1] + az * v[2]) * (1 - c);
    const x = v[0] * c + (ay * v[2] - az * v[1]) * s + ax * d, y = v[1] * c + (az * v[0] - ax * v[2]) * s + ay * d, z = v[2] * c + (ax * v[1] - ay * v[0]) * s + az * d;
    v[0] = x; v[1] = y; v[2] = z;
  }
  function groundNormal(ground, x, z, out) {
    const e = 0.5, n0 = ground(x - e, z) - ground(x + e, z), n2 = ground(x, z - e) - ground(x, z + e), l = Math.hypot(n0, 2 * e, n2);
    out[0] = n0 / l; out[1] = 2 * e / l; out[2] = n2 / l; return out;
  }
  // The attitude and nacelle tilt that point the thrust along F (world), heading yaw: roll for the sideways part, the
  // nacelles for the forward part, the body's pitch for what the nacelles' range can't reach. Fills ud, returns the tilt.
  function allocate(P, F, yaw, ud) {
    const fx = Math.sin(yaw), fz = Math.cos(yaw), Ff = F[0] * fx + F[2] * fz, Fl = F[0] * fz - F[2] * fx, Fv = Math.max(F[1], 1e-6);
    const roll = Math.max(-P.tiltMax, Math.min(P.tiltMax, Math.atan2(Fl, Fv)));
    const want = Math.atan2(Ff, Math.hypot(Fv, Fl)), nac = Math.max(P.nacMin, Math.min(P.nacMax, want));
    const pitch = Math.max(-P.tiltMax, Math.min(P.tiltMax, nac - want));   // + nose up (braking past the nacelles' aft limit)
    const tr = Math.tan(roll), tp = Math.tan(pitch);
    let x = fz * tr - fx * tp, z = -fx * tr - fz * tp;                     // up leans to the right by roll, back by pitch
    const lean = Math.hypot(x, z), most = Math.tan(P.tiltMax);              // (together, no more than TILT_MAX)
    if (lean > most) { x *= most / lean; z *= most / lean; }
    const l = Math.hypot(x, 1, z);
    ud[0] = x / l; ud[1] = 1 / l; ud[2] = z / l;
    return nac;
  }
  const _gn = [0, 1, 0], _aero = [0, 0, 0], _ud = [0, 1, 0], _wv = [0, 0, 0], _td = [0, 1, 0];
  function droneStep(S, ref, wind, ground) {
    const P = S.P, h = STEP, r = ref.pos(S.t, S.r), rv = ref.vel(S.t, S.rv), ra = ref.acc(S.t, S.ra), armed = Math.max(0, Math.min(1, r[5]));
    const gH = ground(S.p[0], S.p[2]);
    droneAero(S, wind, ground, _aero);
    // the skids: a spring and damper under each end, friction across the ground
    let load = 0;
    const skidF = [0, 0, 0];
    for (const [sx, sz] of P.skidPts) {
      const px = S.p[0] + sx * S.ex[0] - P.skid * S.u[0] + sz * S.ez[0], py = S.p[1] + sx * S.ex[1] - P.skid * S.u[1] + sz * S.ez[1],
            pz = S.p[2] + sx * S.ex[2] - P.skid * S.u[2] + sz * S.ez[2];
      const d = ground(px, pz) - py;
      if (d > 0) load += Math.max(0, P.skidK / 4 * d - P.skidC / 4 * S.v[1]);
    }
    S.skidLoad = load;
    const onGround = load > 0.3 * P.m * G;
    if (load > 0) {                                 // friction: holds it still on the ground (and once it has
      const vh = Math.hypot(S.v[0], S.v[2]), lim = armed < 0.5 ? Infinity : P.mu * load;   // landed, it stays put)
      const f = vh > 1e-6 ? Math.min(lim, P.m * vh / h * 0.5) / vh : 0;
      skidF[0] = -S.v[0] * f; skidF[2] = -S.v[2] * f; skidF[1] = load;
    }
    // A disturbance observer: the acceleration it measures, less what its own thrust and gravity explain, smoothed
    // (TAU_D): the push of the air (and the ground) it has to lean against. It never sees the wind itself.
    const e = S.err, Fd = S.Fd, kd = onGround || armed < 0.5 ? 0 : h / P.tauD;
    for (let i = 0; i < 3; i++) {
      const meas = (S.v[i] - S.vPrev[i]) / h - S.thrustPrev * S.tPrev[i] / P.m + (i === 1 ? G : 0);
      S.integ[i] += (Math.max(-P.dMax, Math.min(P.dMax, meas)) - S.integ[i]) * kd;
      e[i] = r[i] - S.p[i];
      Fd[i] = P.m * (ra[i] + P.Kp * e[i] + P.Kd * (rv[i] - S.v[i]) - S.integ[i]);
    }
    Fd[1] += P.m * G;
    if (onGround) { Fd[0] = Fd[2] = 0; }            // on its skids it only goes up
    if (Fd[1] < 0.2 * P.m * G) Fd[1] = 0.2 * P.m * G;
    // heading along the path, held in a hover; in a strong crosswind it crabs: the nose turns toward the force it
    // needs (up to CRAB_MAX), so the nacelles carry what rolling alone could not
    const vh = Math.hypot(rv[0], rv[2]);
    if (vh > 0.8) S.path = Math.atan2(rv[0], rv[2]);
    else if (!S.ready || S.path === undefined) S.path = r[3];
    const side = Math.hypot(Fd[0], Fd[2]), latK = side / Math.max(Fd[1], 1e-6);
    const lat = Math.abs(Fd[0] * Math.cos(S.path) - Fd[2] * Math.sin(S.path)) / Math.max(Fd[1], 1e-6);
    const crabK = onGround ? 0 : Math.max(0, Math.min(1, (lat - Math.tan(15 * Math.PI / 180)) / (Math.tan(30 * Math.PI / 180) - Math.tan(15 * Math.PI / 180))));
    S.crab += ((crabK && latK > 1e-6 ? Math.max(-P.crabMax, Math.min(P.crabMax, wrapPi(Math.atan2(Fd[0], Fd[2]) - S.path))) * crabK : 0) - S.crab) * h / 0.8;
    S.hdg = wrapPi(S.path + S.crab);
    // the attitude and nacelle tilt wanted (on the ground: the ground's slope, nacelles up)
    let nacWant;
    if (onGround || armed < 0.5) {
      groundNormal(ground, S.p[0], S.p[2], _ud); nacWant = 0;
      const hz = Math.hypot(_ud[0], _ud[2]), lim = Math.sin(20 * Math.PI / 180);
      if (hz > lim) { _ud[0] *= lim / hz; _ud[2] *= lim / hz; _ud[1] = Math.cos(20 * Math.PI / 180); }
    } else nacWant = allocate(P, Fd, S.yaw, _ud);
    // ... reached with lags and rate limits (the closed attitude loop; the nacelles' actuators)
    const u = S.u, cx = u[1] * _ud[2] - u[2] * _ud[1], cy = u[2] * _ud[0] - u[0] * _ud[2], cz = u[0] * _ud[1] - u[1] * _ud[0];
    const sn = Math.hypot(cx, cy, cz), ang = Math.atan2(sn, u[0] * _ud[0] + u[1] * _ud[1] + u[2] * _ud[2]);
    const rate = Math.min(ang / P.tauAtt, P.rateMax);
    const yr = Math.max(-P.yawRateMax, Math.min(P.yawRateMax, wrapPi(S.hdg - S.yaw) / P.tauYaw));
    const w0 = S.w[0], w1 = S.w[1], w2 = S.w[2];
    if (sn > 1e-9) { _wv[0] = cx / sn * rate; _wv[1] = cy / sn * rate; _wv[2] = cz / sn * rate; rotateVec(u, cx / sn, cy / sn, cz / sn, rate * h); }
    else _wv[0] = _wv[1] = _wv[2] = 0;
    const ul = Math.hypot(u[0], u[1], u[2]); u[0] /= ul; u[1] /= ul; u[2] /= ul;
    S.yaw = wrapPi(S.yaw + yr * h);
    S.w[0] = _wv[0] + yr * u[0]; S.w[1] = _wv[1] + yr * u[1]; S.w[2] = _wv[2] + yr * u[2];
    axesOf(S.yaw, u, S);                            // ex, ey (= u), ez
    S.nac += Math.max(-P.nacRate * h, Math.min(P.nacRate * h, (nacWant - S.nac) * h / P.tauNac));
    thrustDir(S, S.nac, S.tdir);
    // the moments that motion takes, in the body: I alpha + omega x I omega; then the mixer
    const ax_ = (S.w[0] - w0) / h, ay_ = (S.w[1] - w1) / h, az_ = (S.w[2] - w2) / h;
    const by = ax_ * u[0] + ay_ * u[1] + az_ * u[2], bz = ax_ * S.ez[0] + ay_ * S.ez[1] + az_ * S.ez[2];
    const ox = S.w[0] * S.ex[0] + S.w[1] * S.ex[1] + S.w[2] * S.ex[2], oy = S.w[0] * u[0] + S.w[1] * u[1] + S.w[2] * u[2], oz = S.w[0] * S.ez[0] + S.w[1] * S.ez[1] + S.w[2] * S.ez[2];
    const I = P.I, My = I[1] * by + (oz * I[0] * ox - ox * I[2] * oz), Mz = I[2] * bz + (ox * I[1] * oy - oy * I[0] * ox);
    let Tc = Math.max(0, Math.min(P.Tmax, Fd[0] * S.tdir[0] + Fd[1] * S.tdir[1] + Fd[2] * S.tdir[2]));
    if (onGround && r[1] < gH + P.skid) Tc = 0;    // sitting on its skids and meant to: the rotors idle
    Tc = Math.min(Tc, armed * P.Tmax);              // (spinning up or down: no more than the rotors are armed for)
    // roll: the right rotor (x = +arm) pushes harder to roll left... thrust_i = T/2 + x_i Mz / (2 arm²); yaw: the nacelles tilt apart
    const split = Tc > 1 ? Math.max(-P.yawTilt, Math.min(P.yawTilt, My / (Tc * P.arm))) : 0;
    S.nacR = Math.max(P.nacMin, Math.min(P.nacMax, S.nac - split)); S.nacL = Math.max(P.nacMin, Math.min(P.nacMax, S.nac + split));   // (each within its range)
    for (let i = 0; i < 2; i++) {
      const x = P.rotors[i][0] * P.arm, Ti = Tc / 2 + x * Mz / (2 * P.arm * P.arm);
      let Wc = Math.sqrt(Math.max(0, Ti) / P.kT);
      Wc = armed > 0 ? Math.min(P.Wmax, Math.max(Wc, armed * P.Widle)) : 0;
      S.Wcmd[i] = Wc;
      S.W[i] += (Wc - S.W[i]) * h / P.tauR;
      S.Tr[i] = P.kT * S.W[i] * S.W[i];
    }
    // ground effect (Cheeseman-Bennett: T / (1 - (R / 4z)²), capped at 1.3), at the rotor hubs
    const zr = Math.max(0.05, S.p[1] + P.hubUp + P.hubOut * Math.cos(S.nac) - gH), gr = P.R / (4 * zr);
    S.ge = gr < 0.48 ? Math.min(1.3, 1 / (1 - gr * gr)) : 1.3;
    S.thrust = (S.Tr[0] + S.Tr[1]) * S.ge;
    // power: each rotor's induced power by momentum theory over its figure of merit, and the body's drag
    S.power = (Math.pow(S.Tr[0], 1.5) + Math.pow(S.Tr[1], 1.5)) / Math.sqrt(2 * P.rho * P.A) / P.FM + (S.airParasite || 0);
    // move (remembering this step's velocity and thrust, for the observer's next measurement)
    for (let i = 0; i < 3; i++) { S.vPrev[i] = S.v[i]; S.tPrev[i] = S.tdir[i]; }
    S.thrustPrev = S.thrust;
    for (let i = 0; i < 3; i++) S.v[i] += (S.thrust * S.tdir[i] + _aero[i] + skidF[i] - (i === 1 ? P.m * G : 0)) / P.m * h;
    for (let i = 0; i < 3; i++) S.p[i] += S.v[i] * h;
    S.tilt = Math.acos(Math.max(-1, Math.min(1, u[1])));
    S.thrustTilt = Math.acos(Math.max(-1, Math.min(1, S.tdir[1])));
    S.landed = onGround && armed < 0.5;
    S.aero[0] = _aero[0]; S.aero[1] = _aero[1]; S.aero[2] = _aero[2];
    S.k++; S.t = S.k * STEP;
  }
  // Put a drone at its steady state at time t: flying, the attitude, nacelles and thrust for its trajectory and the
  // wind there (the observer already holding the wind); on the ground, resting on its skids with the rotors still.
  function droneSettle(S, ref, wind, ground, t) {
    const P = S.P;
    S.k = Math.round(t / STEP); S.t = S.k * STEP;
    const r = ref.pos(S.t, S.r), rv = ref.vel(S.t, S.rv), ra = ref.acc(S.t, S.ra), gH = ground(r[0], r[2]);
    S.yaw = S.hdg = S.path = Math.hypot(rv[0], rv[2]) > 0.8 ? Math.atan2(rv[0], rv[2]) : r[3];
    S.crab = 0; S.w[0] = S.w[1] = S.w[2] = 0;
    if (r[5] < 0.5 && r[1] - gH < P.skid + 0.15) {  // on the ground
      groundNormal(ground, r[0], r[2], S.u);
      const hz = Math.hypot(S.u[0], S.u[2]), lim = Math.sin(20 * Math.PI / 180);
      if (hz > lim) { S.u[0] *= lim / hz; S.u[2] *= lim / hz; S.u[1] = Math.cos(20 * Math.PI / 180); }
      S.p[0] = r[0]; S.p[1] = gH + P.skid - P.m * G / P.skidK; S.p[2] = r[2];
      S.v[0] = S.v[1] = S.v[2] = 0; S.integ[0] = S.integ[1] = S.integ[2] = 0; S.thrust = 0;
      S.W.fill(0); S.Tr.fill(0); S.landed = true; S.nac = S.nacL = S.nacR = 0;
      axesOf(S.yaw, S.u, S);
    } else {
      S.p[0] = r[0]; S.p[1] = r[1]; S.p[2] = r[2];
      S.v[0] = rv[0]; S.v[1] = rv[1]; S.v[2] = rv[2];
      S.ready = false;
      const F = [0, 0, 0];
      for (let it = 0; it < 12; it++) {             // the thrust that holds the trajectory against the air there
        axesOf(S.yaw, S.u, S); thrustDir(S, S.nac, S.tdir);
        droneAero(S, wind, ground, _aero);
        for (let i = 0; i < 3; i++) F[i] = P.m * ra[i] - _aero[i] + (i === 1 ? P.m * G : 0);
        S.nac = allocate(P, F, S.yaw, S.u);
        S.thrust = Math.hypot(F[0], F[1], F[2]);
      }
      axesOf(S.yaw, S.u, S); thrustDir(S, S.nac, S.tdir);
      S.nacL = S.nacR = S.nac;
      for (let i = 0; i < 3; i++) S.integ[i] = _aero[i] / P.m;   // the observer already knows the air's push
      const Wi = Math.min(P.Wmax, Math.sqrt(S.thrust / 2 / P.kT));
      S.W.fill(Wi); S.Wcmd.fill(Wi); S.Tr.fill(P.kT * Wi * Wi); S.landed = false;
    }
    thrustDir(S, S.nac, S.tdir);
    for (let i = 0; i < 3; i++) { S.vPrev[i] = S.v[i]; S.tPrev[i] = S.tdir[i]; }
    S.thrustPrev = S.thrust;
    S.tilt = Math.acos(Math.max(-1, Math.min(1, S.u[1])));
    S.thrustTilt = Math.acos(Math.max(-1, Math.min(1, S.tdir[1])));
    S.err[0] = S.err[1] = S.err[2] = 0;
    S.ready = true;
    droneAero(S, wind, ground, _aero);
    S.aero[0] = _aero[0]; S.aero[1] = _aero[1]; S.aero[2] = _aero[2];
  }
  function droneAdvance(S, ref, wind, ground, t) {
    const target = Math.floor(t / STEP + 1e-9);
    if (!S.ready || target < S.k || (target - S.k) * STEP > MAX_SKIP) { droneSettle(S, ref, wind, ground, target * STEP); return 0; }
    let n = 0;
    while (S.k < target) { droneStep(S, ref, wind, ground); n++; }
    return n;
  }
  // A flight as the page shows it: on the ground at the start, rotors spinning up, a climb out of ground effect, the
  // planned route (time 0 to total), then a descent that flares to land at the end, and the rotors spinning down.
  // route(t, out) gives the plan for 0 <= t <= total; start and end: { x, z, g (ground), alt (the route there), yaw }.
  function flight(route, total, start, end) {
    const sk = DRONE.skid - 0.06;                   // (aiming a little into the ground, so it settles onto its skids)
    const SPOOL = 1.5, up = Math.max(2.5, (start.alt - start.g - sk) / 1.1), HOLD = 0.6, down = Math.max(3, (end.alt - end.g - sk) / 0.8), STOP = 1.5;
    const smooth = x => (x <= 0 ? 0 : x >= 1 ? 1 : x * x * (3 - 2 * x));
    return {
      pre: SPOOL + up, post: HOLD + down + 0.4 + STOP + 1,   // (and a second at rest)
      sample(t, o) {
        if (t < 0) {
          const tau = t + SPOOL + up, g0 = start.g + sk;
          o[0] = start.x; o[1] = g0 + (start.alt - g0) * smooth((tau - SPOOL) / up); o[2] = start.z; o[3] = start.yaw; o[4] = 0;
          o[5] = Math.max(0, Math.min(1, tau / SPOOL));
        } else if (t <= total) { route(t, o); o[5] = 1; }
        else {
          const tau = t - total, g1 = end.g + sk;
          o[0] = end.x; o[1] = end.alt - (end.alt - g1) * smooth((tau - HOLD) / down); o[2] = end.z; o[3] = end.yaw; o[4] = 0;
          o[5] = Math.max(0, Math.min(1, 1 - (tau - HOLD - down - 0.4) / STOP));
        }
      },
    };
  }

  return {
    STEP, G, REF_DT, mulberry32, bumps, makeRef, SOILS, makeSoil,
    TANK, tank, tankSettle, tankStep, tankAdvance, tankAxes, tankPose,
    WIND_DIR, WEATHER, drydenAt, makeWind, DRONE, drone, droneStep, droneSettle, droneAdvance, flight, axesOf,
  };
})();
if (typeof module !== "undefined" && module.exports) module.exports = DYNAMICS;
