// The towers' tracker (README, "Tracking several vehicles"): detections with no names on them, some of them false
// alarms, turned into tracks. A port of robotnav/tracking.py, line for line: the same arithmetic in the same order
// (only + - * / once a detection is converted to a position), so it takes the same decisions as Python and lands on
// the same numbers to the last bit; tests/test_tracking.py runs this file under Node against Python.
//
//   meas = TRACKER.measure(tx, tz, rho, beta, sr, sb)    a detection as a position with its own uncertainty
//   trk = TRACKER.make(settings)                          robotnav.tracking.page_settings(): TRACK and the sensors
//   ids = trk.look(n, t, [meas, ...], tx, tz)             tower n's look at time t: the track each detection went to
//   trk.confirmed(t)                                      [[id, x, z], ...] for the confirmed tracks held at t
//
// With confirm "score", a detection's evidence and a silent look's penalty use log and pow; each is rounded to 2^-20
// before it is added, as Python rounds it, so the scores agree even where the two languages' log differs in the last
// bit.
//
// The page inlines this file (robotnav/scene3d.py).
"use strict";
const TRACKER = (() => {
  const BIG = 1e15, GRID = 1048576, TAU = 2 * Math.PI;
  const round = v => Math.floor(v * GRID + 0.5) / GRID;

  function measure(tx, tz, rho, beta, sr, sb) {
    const sn = Math.sin(beta), cs = Math.cos(beta), r2 = sr * sr, b2 = sb * sb, a = rho * cs, b = -rho * sn;
    return [tx + rho * sn, tz + rho * cs, sn * sn * r2 + a * a * b2, sn * cs * r2 + a * b * b2, cs * cs * r2 + b * b * b2];
  }

  function start(m, vel0) {
    const v = vel0 * vel0;
    return [[m[0], m[1], 0, 0], [m[2], m[3], 0, 0, m[3], m[4], 0, 0, 0, 0, v, 0, 0, 0, 0, v]];
  }

  function predict(x, P, dt, qa) {
    if (dt <= 0) return [x.slice(), P.slice()];
    const q = qa * qa, d2 = dt * dt, q11 = q * d2 * d2 / 4, q12 = q * d2 * dt / 2, q22 = q * d2;
    const A = new Array(16).fill(0), B = new Array(16).fill(0);
    for (let j = 0; j < 4; j++) {
      A[j] = P[j] + dt * P[8 + j];
      A[4 + j] = P[4 + j] + dt * P[12 + j];
      A[8 + j] = P[8 + j];
      A[12 + j] = P[12 + j];
    }
    for (let i = 0; i < 4; i++) {
      B[4 * i] = A[4 * i] + dt * A[4 * i + 2];
      B[4 * i + 1] = A[4 * i + 1] + dt * A[4 * i + 3];
      B[4 * i + 2] = A[4 * i + 2];
      B[4 * i + 3] = A[4 * i + 3];
    }
    B[0] += q11; B[5] += q11; B[2] += q12; B[8] += q12; B[7] += q12; B[13] += q12; B[10] += q22; B[15] += q22;
    return [[x[0] + x[2] * dt, x[1] + x[3] * dt, x[2], x[3]], B];
  }

  function innovation(x, P, m) {                  // [y0, y1, s00, s01, s10, s11, det, d2]
    const y0 = m[0] - x[0], y1 = m[1] - x[1];
    const s00 = P[0] + m[2], s01 = P[1] + m[3], s10 = P[4] + m[3], s11 = P[5] + m[4];
    const det = s00 * s11 - s01 * s10;
    return [y0, y1, s00, s01, s10, s11, det, (s11 * y0 * y0 - (s01 + s10) * y0 * y1 + s00 * y1 * y1) / det];
  }

  function update(x, P, inn) {
    const [y0, y1, s00, s01, s10, s11, det] = inn, K = [];
    for (let i = 0; i < 4; i++) K.push([(P[4 * i] * s11 - P[4 * i + 1] * s10) / det, (P[4 * i + 1] * s00 - P[4 * i] * s01) / det]);
    const x2 = x.map((q, i) => q + K[i][0] * y0 + K[i][1] * y1), Q = P.slice();
    for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) Q[4 * i + j] -= K[i][0] * P[j] + K[i][1] * P[4 + j];
    for (let i = 0; i < 4; i++) for (let j = i + 1; j < 4; j++) Q[4 * i + j] = Q[4 * j + i] = (Q[4 * i + j] + Q[4 * j + i]) / 2;
    return [x2, Q];
  }

  function hungarian(cost) {                      // robotnav/assign.py, step for step
    const n = cost.length, m = cost[0].length;
    const u = new Array(n + 1).fill(0), v = new Array(m + 1).fill(0), p = new Array(m + 1).fill(0), way = new Array(m + 1).fill(0);
    for (let i = 1; i <= n; i++) {
      p[0] = i;
      let j0 = 0;
      const minv = new Array(m + 1).fill(Infinity), used = new Array(m + 1).fill(false);
      for (;;) {
        used[j0] = true;
        const i0 = p[j0];
        let delta = Infinity, j1 = 0;
        for (let j = 1; j <= m; j++) {
          if (!used[j]) {
            const cur = cost[i0 - 1][j - 1] - u[i0] - v[j];
            if (cur < minv[j]) { minv[j] = cur; way[j] = j0; }
            if (minv[j] < delta) { delta = minv[j]; j1 = j; }
          }
        }
        for (let j = 0; j <= m; j++) {
          if (used[j]) { u[p[j]] += delta; v[j] -= delta; } else minv[j] -= delta;
        }
        j0 = j1;
        if (p[j0] === 0) break;
      }
      while (j0) { const j1 = way[j0]; p[j0] = p[j1]; j0 = j1; }
    }
    const out = new Array(n).fill(-1);
    for (let j = 1; j <= m; j++) if (p[j]) out[p[j] - 1] = j - 1;
    return out;
  }

  function make(settings) {
    const s = Object.assign({}, settings);
    const trk = { s, tracks: [], nextId: 1, confirmedIds: [] };
    const pdAt = r => {                           // robotnav.sensing.pd_at
      if (r > s.sight) return 0;
      const snr = s.snr50 * Math.pow(s.r50 / Math.max(r, 0.5), 4);
      return Math.min(0.999, Math.pow(s.pfa, 1 / (1 + snr)));
    };
    const silence = (tx, tz, x) => {
      const dx = x[0] - tx, dz = x[1] - tz, r = Math.sqrt(dx * dx + dz * dz);
      return r > s.sight ? 0 : round(Math.log(1 - Math.min(pdAt(r), 0.95)));
    };
    const evidence = (tx, tz, x, inn) => {
      const dx = x[0] - tx, dz = x[1] - tz, r = Math.sqrt(dx * dx + dz * dz), pd = Math.max(pdAt(r), 1e-3);
      const kappa = s.fa_span > 0 ? Math.max(s.clutter, 0.01) / (TAU * s.fa_span * Math.max(r, s.fa_near))   // the radar's: 1/rho
        : Math.max(s.clutter, 0.01) / (Math.PI * s.sight * s.sight);                                         // evenly over the reach
      return round(Math.log(pd) - Math.log(TAU) - 0.5 * Math.log(inn[6]) - 0.5 * inn[7] - Math.log(kappa));
    };
    trk.prune = t => {
      trk.tracks = trk.tracks.filter(k => !(k.confirmed && t - k.last > s.drop)
        && !(!k.confirmed && (t - k.born > s.window || (s.confirm === "score" && k.score < s.fade))));
    };
    trk.look = (n, t, meas, tx, tz) => {
      trk.prune(t);
      const got = new Array(meas.length).fill(0);
      const groups = s.priority ? [trk.tracks.filter(k => k.confirmed), trk.tracks.filter(k => !k.confirmed)] : [trk.tracks.slice()];
      for (const group of groups) {
        const free = [];
        for (let j = 0; j < meas.length; j++) if (!got[j]) free.push(j);
        const m = free.length, rows = [];
        for (const k of group) {
          const [x, P] = predict(k.x, k.P, t - k.t, s.qa), inns = free.map(j => innovation(x, P, meas[j]));
          if (inns.some(q => q[7] <= s.gate)) rows.push([k, x, P, inns]);
        }
        if (!rows.length) continue;
        let pick;
        if (s.assoc === "gnn") {
          const cost = rows.map(([, , , inns], i) => {
            const row = [];
            for (let j = 0; j < m; j++) row.push(inns[j][7] <= s.gate ? inns[j][7] : BIG);
            for (let q = 0; q < rows.length; q++) row.push(q === i ? s.gate : BIG);
            return row;
          });
          pick = hungarian(cost);
        } else {
          pick = [];
          const taken = new Array(m).fill(false);
          for (const [, , , inns] of rows) {
            let bj = m;
            for (let j = 0; j < m; j++) if (!taken[j] && inns[j][7] <= s.gate && (bj === m || inns[j][7] < inns[bj][7])) bj = j;
            if (bj < m) taken[bj] = true;
            pick.push(bj);
          }
        }
        rows.forEach(([k, x, P, inns], i) => {
          const j = pick[i];
          if (j < m) {
            if (!k.confirmed) k.score += evidence(tx, tz, x, inns[j]);
            [k.x, k.P] = update(x, P, inns[j]);
            k.t = k.last = t; k.hits.push(t); k.by = n;
            got[free[j]] = k.id;
          }
        });
      }
      if (s.confirm === "score") {               // a tentative track this look should have seen and didn't loses score
        const hit = new Set(got.filter(g => g));
        for (const k of trk.tracks) {
          if (k.confirmed || hit.has(k.id)) continue;
          const [x] = predict(k.x, k.P, t - k.t, s.qa);
          k.score += silence(tx, tz, x);
        }
      }
      meas.forEach((mj, j) => {
        if (got[j]) return;
        const [x, P] = start(mj, s.vel0);
        trk.tracks.push({ id: trk.nextId, x, P, t, born: t, hits: [t], last: t, confirmed: false, by: n, score: 0 });
        got[j] = trk.nextId++;
      });
      for (const k of trk.tracks) {
        if (k.confirmed) continue;
        k.hits = k.hits.filter(h => t - h <= s.window);
        if (s.confirm === "hits" ? k.hits.length >= s.hits : k.score >= s.score) { k.confirmed = true; trk.confirmedIds.push(k.id); }
      }
      return got;
    };
    trk.confirmed = t => trk.tracks.filter(k => k.confirmed && t - k.last <= s.drop)
      .map(k => { const [x] = predict(k.x, k.P, t - k.t, s.qa); return [k.id, x[0], x[1]]; });
    return trk;
  }

  return { measure, start, predict, innovation, update, hungarian, make };
})();
if (typeof module !== "undefined" && module.exports) module.exports = TRACKER;
