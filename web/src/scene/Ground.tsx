import { useEffect, useMemo } from "react";
import { BufferAttribute, PlaneGeometry } from "three";
import type { ThreeEvent } from "@react-three/fiber";
import { clamp, WATER, type Terrain } from "../core/terrain";
import { mix, putLinear, srgb, type RGB } from "../core/color";
import { bakeAO, groundDetail } from "../core/groundDetail";
import type { Palette } from "../core/theme";
import { useViewer } from "../state/store";
import { makeGroundMaterial } from "./groundMaterial";

/** The colour of one cell (the classic page's groundRGB): its surface's low-to-high pair by height, darkened where
 *  steep, wet near water, and the bed under the water. */
function groundColour(t: Terrain, pal: Palette, i: number) {
  const { R, C, H, map } = t;
  const r = (i / C) | 0, c = i - r * C, h = H[i];
  if (t.obs[i] === WATER) return mix(srgb(pal.seabed), srgb(pal.water.deep), clamp((t.waterLevel[i] - h) / 3, 0, 1) * 0.6);
  const gx = (H[r * C + Math.min(c + 1, C - 1)] - H[r * C + Math.max(c - 1, 0)]) / 2;
  const gz = (H[Math.min(r + 1, R - 1) * C + c] - H[Math.max(r - 1, 0) * C + c]) / 2;
  const slope = Math.hypot(gx, gz), lo = map.sea ?? t.hMin;
  const pair = pal.surf[t.surf[i]] ?? pal.surf[0];
  let col = mix(srgb(pair[0]), srgb(pair[1]), clamp((h - lo) / ((t.hMax - lo) || 1), 0, 1));
  if (slope > map.max_grade) col = mix(col, srgb(pal.steep), 0.6);
  else if (slope > map.max_grade * 0.7) col = mix(col, srgb(pal.steep), 0.3);
  if (pal.wet && t.waterDist[i] <= 2) col = mix(col, srgb(pal.wet), t.waterDist[i] === 1 ? 0.55 : 0.22);
  return col;
}

/** The terrain: one vertex per cell, with PlaneGeometry's triangle split (Terrain.groundH matches it), drawn with the
 *  procedural ground shader (groundMaterial.ts). Cell colours get a light 3 x 3 blur on land, as on the classic page,
 *  so the shader's detail, not the grid, is what reads up close; shores stay crisp. */
export function Ground({ terrain: t, pal }: { terrain: Terrain; pal: Palette }) {
  const place = useViewer(s => s.place);
  const placing = useViewer(s => s.placing);
  const cine = useViewer(s => s.look) === "cinematic";

  const detail = useMemo(() => ({ ...groundDetail(t, pal.ground), ao: bakeAO(t) }), [t, pal.ground]);

  const geometry = useMemo(() => {
    const { R, C } = t, n = R * C;
    const g = new PlaneGeometry(C - 1, R - 1, C - 1, R - 1);
    g.rotateX(-Math.PI / 2);                         // vertex r * C + c now sits at (toX(c), 0, toZ(r))
    const pos = g.attributes.position as BufferAttribute, colours = new Float32Array(n * 3);
    const raw: RGB[] = Array.from({ length: n }, (_, i) => groundColour(t, pal, i));
    for (let i = 0; i < n; i++) {
      pos.setY(i, t.H[i]);
      const r0 = (i / C) | 0, c0 = i - r0 * C, sum: RGB = [0, 0, 0], wet = t.obs[i] === WATER;
      let wsum = 0;
      for (let dr = -1; dr <= 1; dr++) for (let dc = -1; dc <= 1; dc++) {
        const rr = r0 + dr, cc = c0 + dc, j = rr * C + cc;
        if (rr < 0 || cc < 0 || rr >= R || cc >= C || (t.obs[j] === WATER) !== wet) continue;
        const w = (dr ? 1 : 2) * (dc ? 1 : 2);
        sum[0] += raw[j][0] * w; sum[1] += raw[j][1] * w; sum[2] += raw[j][2] * w; wsum += w;
      }
      putLinear(colours, i, [sum[0] / wsum, sum[1] / wsum, sum[2] / wsum]);
    }
    g.setAttribute("color", new BufferAttribute(colours, 3));
    g.setAttribute("aMat", new BufferAttribute(detail.mat, 4));
    g.setAttribute("aWind", new BufferAttribute(detail.wind, 2));
    g.setAttribute("aAO", new BufferAttribute(detail.ao, 1));
    g.computeVertexNormals();
    return g;
  }, [t, pal, detail]);
  useEffect(() => () => geometry.dispose(), [geometry]);

  const { material, uniforms } = useMemo(makeGroundMaterial, []);
  useEffect(() => () => material.dispose(), [material]);
  useEffect(() => { uniforms.uCine.value = cine ? 1 : 0; uniforms.uRipple.value = pal.ripple; }, [uniforms, cine, pal.ripple]);

  const onClick = (e: ThreeEvent<MouseEvent>) => {
    if (!placing) return;
    e.stopPropagation();
    place(t.toCell(e.point.x, e.point.z));
  };

  return (
    <mesh geometry={geometry} material={material} receiveShadow castShadow onClick={onClick} />
  );
}
