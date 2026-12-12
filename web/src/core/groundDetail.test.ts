import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { bakeAO, groundDetail, noiseField } from "./groundDetail";
import { Terrain } from "./terrain";
import { palette } from "./theme";
import type { SceneData } from "./types";

// The ground's procedural detail must match the classic page's (robotnav/viewer3d.html: noiseTex, groundDetail,
// bakeAO) exactly. These checksums were taken from the classic page's own functions run on scene.json's maps.
const scene: SceneData = JSON.parse(readFileSync(new URL("../../public/scene.json", import.meta.url), "utf8"));
const hash = (a: ArrayLike<number>, k = 1e6) => {
  let h = 0;
  for (let i = 0; i < a.length; i++) h = (Math.imul(h, 31) + Math.round(a[i] * k)) | 0;
  return h;
};
const CLASSIC: Record<string, [mat: number, wind: number, ao: number]> = {
  grassland: [639554473, 515716594, -1664040414],
  desert: [-1958187189, -1148879277, -2069939836],
  island: [2130442048, -474457892, -589067129],
};

it("noise texture: the classic page's bytes", () => {
  expect(hash(noiseField(256), 1)).toBe(1708107583);
});

describe.each(scene.maps.map(m => [m.key, m] as const))("%s", (key, map) => {
  const t = new Terrain(map, scene.cost), pal = palette(key, "console");
  const { mat, wind } = groundDetail(t, pal.ground), ao = bakeAO(t);

  it("detail weights, ripple directions and AO match the classic page", () => {
    expect([hash(mat), hash(wind), hash(ao)]).toEqual(CLASSIC[key]);
  });
  it("weights stay in range and wind is a unit vector", () => {
    for (let i = 0; i < t.R * t.C; i++) {
      const s = mat[i * 4] + mat[i * 4 + 1] + mat[i * 4 + 2];
      expect(s).toBeCloseTo(1, 5);
      expect(Math.hypot(wind[i * 2], wind[i * 2 + 1])).toBeCloseTo(1, 5);
      expect(ao[i]).toBeGreaterThanOrEqual(0.4);
      expect(ao[i]).toBeLessThanOrEqual(1);
    }
  });
});
