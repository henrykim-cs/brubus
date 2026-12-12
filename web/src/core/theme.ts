import { Color } from "three";
import type { MapData } from "./types";

// How each map is drawn. Costs and terrain come from Python; this is only the look, ported from the classic page.
// Colour means something: FRIEND is ours (the rover, the selected route), HOSTILE the watchtowers, CAUTION a warning,
// ROUTE greys every other line, ACCENT marks what you are placing.
export const FRIEND = "#5cc2ff", HOSTILE = "#ff5a52", CAUTION = "#e2ad48", ROUTE = "#8f969d", ACCENT = "#efe6d2";

export type Look = "console" | "cinematic";

export interface Palette {
  surf: [string, string][];   // per surface: low ground, high ground
  steep: string;
  rock: string;
  leaf: string;
  trunk: string;
  tree: "broadleaf" | "cactus" | "palm";
  seabed: string;
  wet?: string;
  water: { shallow: string; deep: string };
  sky: string;                 // background and haze
  sun: [string, number];
  hemi: [string, string, number];
  ground: number[];            // per surface: the shader's detail kind (0 grass, 1 sand, 2 rock)
  ripple: number;              // how strong the sand's ripples are (dunes 1, wave-packed beaches less)
}

type Base = Omit<Palette, "sky" | "sun" | "hemi" | "ground" | "ripple">;
const BASE: Record<MapData["key"], Base & { sky: string; sun: [string, number]; hemi: [string, string, number]; ground: number[]; ripple?: number }> = {
  grassland: {
    surf: [["#3a7a2a", "#74ab47"], ["#285c22", "#40782e"]], steep: "#2a5222", rock: "#8f8d86",
    leaf: "#3d8a33", trunk: "#5c4330", tree: "broadleaf", seabed: "#6b5c3c",
    water: { shallow: "#2fd0c4", deep: "#08406c" },
    sky: "#8cb8e2", sun: ["#ffdcae", 2.8], hemi: ["#a8c2e8", "#6a5a3e", 0.64], ground: [0, 0],
  },
  desert: {
    surf: [["#c99a5b", "#e2bf86"], ["#e4c48e", "#f4dcab"], ["#9c6a43", "#ba8659"], ["#5f8a36", "#86ad4c"]],
    steep: "#b07a48", rock: "#b5774a", leaf: "#4f8a3f", trunk: "#4f8a3f", tree: "cactus", seabed: "#a7865a",
    wet: "#93703f", water: { shallow: "#14c4b6", deep: "#0a4558" },
    sky: "#98bfe0", sun: ["#ffd9a8", 2.7], hemi: ["#b4c6e2", "#9a7448", 0.6], ground: [1, 1, 2, 0],
  },
  island: {
    surf: [["#4a8f37", "#78b250"], ["#e6d39f", "#f0e2b8"], ["#235c28", "#3a7631"]], steep: "#5a5f4a", rock: "#55535a",
    leaf: "#35803a", trunk: "#8a7056", tree: "palm", seabed: "#c9b98a", wet: "#b39a68",
    water: { shallow: "#2fd0c4", deep: "#08406c" },
    sky: "#82bdec", sun: ["#ffe0b6", 2.8], hemi: ["#a6c4ec", "#3c6048", 0.66], ground: [0, 1, 0], ripple: 0.1,
  },
};

/** Keep the hue, scale saturation and lightness (the classic page's muteHex). */
export function muteHex(s: string, sat: number, val: number): string {
  const c = new Color(s), hsl = { h: 0, s: 0, l: 0 };
  c.getHSL(hsl);
  return "#" + c.setHSL(hsl.h, hsl.s * sat, hsl.l * val).getHexString();
}

export function palette(key: MapData["key"], look: Look): Palette {
  const b = BASE[key];
  const [sat, val] = look === "console" ? [0.42, 0.78] : [0.68, 0.96];
  const m = (s: string) => muteHex(s, sat, val);
  const common = {
    surf: b.surf.map(([lo, hi]) => [m(lo), m(hi)] as [string, string]),
    steep: m(b.steep), rock: m(b.rock), leaf: m(b.leaf), trunk: m(b.trunk), tree: b.tree, seabed: m(b.seabed),
    wet: b.wet && m(b.wet), ground: b.ground, ripple: b.ripple ?? 1,
    water: look === "console"
      ? { shallow: muteHex(b.water.shallow, 0.45, 0.78), deep: muteHex(b.water.deep, 0.5, 0.78) }
      : b.water,
  };
  return look === "console"
    ? { ...common, sky: "#11151a", sun: ["#f2f0ea", 1.5], hemi: ["#8a94a0", "#2a2926", 0.6] }
    : { ...common, sky: b.sky, sun: b.sun, hemi: b.hemi };
}
