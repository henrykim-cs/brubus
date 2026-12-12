import { mulberry } from "./random";
import { clamp, ROCK, TREE, WATER, type Terrain } from "./terrain";

// The ground's procedural detail, ported from the classic page (robotnav/viewer3d.html: noiseTex, groundDetail,
// bakeAO). Plain arrays, no three.js, so it can be tested; Ground.tsx turns them into a texture and vertex attributes.

/** Ground detail kinds: the shader's grass, sand and rock. */
export const GRASS = 0, SAND = 1, STONE = 2;

/**
 * A tiling fractal value-noise texture, N x N RGBA bytes: two independent fields in R and G (seeds 1337 and 4711),
 * five octaves on lattices whose periods divide N, so it repeats seamlessly. Byte for byte the classic page's.
 */
export function noiseField(N = 256): Uint8Array {
  const data = new Uint8Array(N * N * 4), field = new Float32Array(N * N);
  for (const [ch, seed] of [[0, 1337], [1, 4711]] as const) {
    const rnd = mulberry(seed);
    field.fill(0);
    let amp = 1;
    for (const P of [4, 8, 16, 32, 64]) {
      const lat = Float32Array.from({ length: P * P }, rnd), cell = N / P;
      for (let y = 0; y < N; y++) {
        const fy = y / cell, y0 = Math.floor(fy), ty = fy - y0, sy = ty * ty * (3 - 2 * ty);
        const r0 = (y0 % P) * P, r1 = ((y0 + 1) % P) * P;
        for (let x = 0; x < N; x++) {
          const fx = x / cell, x0 = Math.floor(fx), tx = fx - x0, sx = tx * tx * (3 - 2 * tx), c0 = x0 % P, c1 = (x0 + 1) % P;
          const a = lat[r0 + c0], b = lat[r0 + c1], c = lat[r1 + c0], d = lat[r1 + c1];
          field[y * N + x] += amp * (a + (b - a) * sx + (c - a) * sy + (a - b - c + d) * sx * sy);
        }
      }
      amp *= 0.5;
    }
    let lo = Infinity, hi = -Infinity;
    for (const v of field) { if (v < lo) lo = v; if (v > hi) hi = v; }
    for (let i = 0; i < N * N; i++) data[i * 4 + ch] = Math.round((field[i] - lo) / (hi - lo) * 255);
  }
  for (let i = 0; i < N * N; i++) data[i * 4 + 3] = 255;
  return data;
}

/**
 * Per vertex (one per cell): the grass / sand / rock / wet weights (4 floats) and the direction the sand's ripples
 * run across (2 floats). `kinds` maps each surface to its detail kind; steep ground turns to rock, ground within 3
 * cells of water is wet, and the ripples follow the dunes' main axis, bent toward each spot's own slope.
 */
export function groundDetail(t: Terrain, kinds: number[]): { mat: Float32Array; wind: Float32Array } {
  const { R, C, H, obs, surf, waterDist, map } = t;
  const n = R * C, mat = new Float32Array(n * 4), wind = new Float32Array(n * 2), gx = new Float32Array(n), gz = new Float32Array(n);
  for (let r = 0; r < R; r++) for (let c = 0; c < C; c++) {
    const i = r * C + c;
    gx[i] = (H[r * C + Math.min(c + 1, C - 1)] - H[r * C + Math.max(c - 1, 0)]) / 2;
    gz[i] = (H[Math.min(r + 1, R - 1) * C + c] - H[Math.max(r - 1, 0) * C + c]) / 2;
    const kind = obs[i] === WATER ? SAND : (kinds[surf[i]] ?? GRASS), slope = Math.hypot(gx[i], gz[i]);
    const steep = clamp((slope - 0.55 * map.max_grade) / (0.45 * map.max_grade), 0, 1) * 0.85;
    for (let k = 0; k < 3; k++) mat[i * 4 + k] = (k === kind ? 1 : 0) * (1 - steep) + (k === STONE ? steep : 0);
    mat[i * 4 + 3] = obs[i] === WATER ? 0 : [0, 1, 0.55, 0.15][waterDist[i]] ?? 0;
  }
  let jxx = 0, jzz = 0, jxz = 0;                     // the main axis of the slopes (dunes face the wind)
  for (let i = 0; i < n; i++) { jxx += gx[i] * gx[i]; jzz += gz[i] * gz[i]; jxz += gx[i] * gz[i]; }
  const th = 0.5 * Math.atan2(2 * jxz, jxx - jzz), ax = Math.cos(th), az = Math.sin(th);
  for (let r = 0; r < R; r++) for (let c = 0; c < C; c++) {
    let sx = 0, sz = 0;                              // each vertex's own slope, smoothed over 5 x 5 cells
    for (let dr = -2; dr <= 2; dr++) for (let dc = -2; dc <= 2; dc++) {
      const j = clamp(r + dr, 0, R - 1) * C + clamp(c + dc, 0, C - 1);
      sx += gx[j]; sz += gz[j];
    }
    const len = Math.hypot(sx, sz) / 25, k = clamp((len - 0.03) / 0.12, 0, 1), sign = sx * ax + sz * az < 0 ? -1 : 1;
    const wx = ax * (1 - k) + (len > 1e-6 ? sign * sx / (len * 25) : 0) * k;
    const wz = az * (1 - k) + (len > 1e-6 ? sign * sz / (len * 25) : 0) * k;
    const wl = Math.hypot(wx, wz) || 1;
    wind[(r * C + c) * 2] = wx / wl; wind[(r * C + c) * 2 + 1] = wz / wl;
  }
  return { mat, wind };
}

/**
 * Ambient occlusion, baked once per map: how much of the sky each point sees (its horizon in 16 directions, out to
 * 16 m), less again round the foot of every tree and rock. 0.4 (a deep hollow) to 1 (open sky).
 */
export function bakeAO(t: Terrain): Float32Array {
  const { R, C, H, obs } = t;
  const n = R * C, ao = new Float32Array(n), DIRS = 16, STEPS = [1, 2, 3, 4.5, 6.5, 9, 12, 16];
  const dr: number[] = [], dc: number[] = [];
  for (let k = 0; k < DIRS; k++) { const a = (k + 0.5) / DIRS * Math.PI * 2; dr.push(Math.sin(a)); dc.push(Math.cos(a)); }
  for (let r = 0; r < R; r++) for (let c = 0; c < C; c++) {
    const i = r * C + c, h0 = H[i];
    let occ = 0;
    for (let k = 0; k < DIRS; k++) {
      let best = 0;
      for (const s of STEPS) {
        const rr = Math.round(r + dr[k] * s), cc = Math.round(c + dc[k] * s);
        if (rr < 0 || cc < 0 || rr >= R || cc >= C) break;
        const tan = (H[rr * C + cc] - h0) / s;       // the rise's slope (cells are a metre): the horizon's tangent
        if (tan > best) best = tan;
      }
      occ += best / Math.sqrt(1 + best * best);      // the sine of the horizon's height
    }
    ao[i] = Math.pow(1 - occ / DIRS, 1.4);
  }
  for (let i = 0; i < n; i++) {
    if (obs[i] !== ROCK && obs[i] !== TREE) continue;
    const r = (i / C) | 0, c = i - r * C, rad = obs[i] === TREE ? 2.5 : 1.2, k0 = obs[i] === TREE ? 0.24 : 0.15;
    for (let a = -3; a <= 3; a++) for (let b = -3; b <= 3; b++) {
      const rr = r + a, cc = c + b, d = Math.hypot(a, b);
      if (rr < 0 || cc < 0 || rr >= R || cc >= C || d > rad) continue;
      ao[rr * C + cc] *= 1 - k0 * (1 - d / (rad + 0.5));
    }
  }
  for (let i = 0; i < n; i++) ao[i] = Math.max(0.4, ao[i]);
  return ao;
}
