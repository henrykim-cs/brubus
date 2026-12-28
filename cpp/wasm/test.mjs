// The WebAssembly build of the C++ core, checked under Node: it must print the very digest the native builds print
// (cpp/tests/golden.digest: every result on every preset trip of the three maps, bit for bit), and the towers' radar
// the very looks (cpp/tests/radar.digest), and the flights without GPS the very flights (cpp/tests/nav.digest), and the routes within the vehicles' limits
// the very routes (cpp/tests/limits.digest); its Monte Carlo trials must not depend on how they are batched.
//   node cpp/wasm/test.mjs [robotnav_core.wasm]
import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { open } from "./core.mjs";

const here = dirname(fileURLToPath(import.meta.url)), root = join(here, "..", "..");
const { x, put, load } = await open(process.argv[2] || join(root, "robotnav", "assets", "robotnav_core.wasm"));

let failures = 0;
const check = (ok, what) => { console.log(`${ok ? "ok  " : "FAIL"} ${what}`); if (!ok) failures++; };
let digest = "", radarDigest = "", navDigest = "", limitsDigest = "", lookMs = [], navMs = [];
for (const theme of ["grassland", "desert", "island"]) {
    const map = load(readFileSync(join(root, "maps", `${theme}.map`), "utf8"));
    const at = x.rn_digest();
    digest += Buffer.from(x.memory.buffer, at, x.rn_text_length()).toString("latin1");
    // the tank's plan on the first trip, and its trials in one batch and in seven: the same counts
    const [sr, sc, gr, gc] = map.presets[0], out = x.rn_alloc(4 * 20000), res = x.rn_alloc(8 * 10);
    const n = x.rn_plan(0, sr * map.C + sc, gr * map.C + gc, 4, -1, out, 20000);
    const run = (first, count) => { x.rn_trials(0, out, n, 4, first, count, 20261111, -1, res); return [...new Float64Array(x.memory.buffer, res, 10)]; };
    const whole = run(0, 700), parts = Array(10).fill(0);
    for (let k = 0; k < 7; k++) run(k * 100, 100).forEach((v, j) => { parts[j] += v; });
    check(n > 1 && whole.slice(0, 9).every((v, j) => v === parts[j]) && Math.abs(whole[9] - parts[9]) < 1e-6, `${theme}: 700 trials give the same counts in one batch or seven (${whole[3]} detected, ${whole[1]} met a roadblock)`);
    x.rn_free(out); x.rn_free(res);
    const rat = x.rn_radar_digest();
    radarDigest += Buffer.from(x.memory.buffer, rat, x.rn_text_length()).toString("latin1");
    // a look's time: tower 0 with its clutter, one mover, calm and Storm
    x.rn_radar_towers();
    const mv = put(Float64Array, [1, -3, 8, 0.5, 0, 2, 0]);
    for (const [rain, wind] of [[0, 0], [25, 11]]) {
        x.rn_radar_look(0, mv, 1, 1, 0, rain, wind, 1);
        const t0 = performance.now();
        for (let k = 0; k < 50; k++) x.rn_radar_look(0, mv, 1, k, 7, rain, wind, 1);
        lookMs.push((performance.now() - t0) / 50);
    }
    x.rn_free(mv);
    const nat = x.rn_nav_digest();
    navDigest += Buffer.from(x.memory.buffer, nat, x.rn_text_length()).toString("latin1");
    const lat = x.rn_limits_digest(0);
    limitsDigest += Buffer.from(x.memory.buffer, lat, x.rn_text_length()).toString("latin1");
    // a flight's time: 40 s across the middle of the map with every sensor, and the page's 300 dots
    x.rn_nav_map();
    const plan = [];
    for (let i = 0; i <= 362; i++) { const a = i * 0.1 * 5 / 25; plan.push(map.C / 2 + 25 * Math.cos(a), map.R / 2 + 25 * Math.sin(a), 40); }
    const pl = put(Float64Array, plan);
    for (let k = 0; k < 6; k++) {
        const t0 = performance.now(), n = x.rn_nav_fly(pl, 363, 36.2, k, 7, 3, 300);
        if (k && n > 300) navMs.push((performance.now() - t0) * 400 / n);
    }
    x.rn_free(pl);
}
const golden = readFileSync(join(root, "cpp", "tests", "golden.digest"), "latin1").replace(/\r\n/g, "\n");
check(digest === golden, `the digest of the three maps is cpp/tests/golden.digest, byte for byte (${digest.split("\n").length - 1} lines)`);
if (digest !== golden) {
    const a = digest.split("\n"), b = golden.split("\n"), k = a.findIndex((l, j) => l !== b[j]);
    console.log(`first difference, line ${k + 1}:\n  wasm   ${a[k]}\n  golden ${b[k]}`);
}
const radarGolden = readFileSync(join(root, "cpp", "tests", "radar.digest"), "latin1").replace(/\r\n/g, "\n");
check(radarDigest === radarGolden, `the radar's looks on the three maps are cpp/tests/radar.digest, byte for byte (${radarDigest.split("\n").length - 1} lines)`);
if (radarDigest !== radarGolden) {
    const a = radarDigest.split("\n"), b = radarGolden.split("\n"), k = a.findIndex((l, j) => l !== b[j]);
    console.log(`first difference, line ${k + 1}:\n  wasm   ${a[k]}\n  golden ${b[k]}`);
}
const navGolden = readFileSync(join(root, "cpp", "tests", "nav.digest"), "latin1").replace(/\r\n/g, "\n");
check(navDigest === navGolden, `the flights without GPS on the three maps are cpp/tests/nav.digest, byte for byte (${navDigest.split("\n").length - 1} lines)`);
if (navDigest !== navGolden) {
    const a = navDigest.split("\n"), b = navGolden.split("\n"), k = a.findIndex((l, j) => l !== b[j]);
    console.log(`first difference, line ${k + 1}:\n  wasm   ${a[k]}\n  golden ${b[k]}`);
}
const limitsGolden = readFileSync(join(root, "cpp", "tests", "limits.digest"), "latin1").replace(/\r\n/g, "\n");
check(limitsDigest === limitsGolden, `the routes within the limits on the three maps are cpp/tests/limits.digest, byte for byte (${limitsDigest.split("\n").length - 1} lines)`);
if (limitsDigest !== limitsGolden) {
    const a = limitsDigest.split("\n"), b = limitsGolden.split("\n"), k = a.findIndex((l, j) => l !== b[j]);
    console.log(`first difference, line ${k + 1}:\n  wasm   ${a[k]}\n  golden ${b[k]}`);
}
const avg = (q) => q.reduce((a, b) => a + b, 0) / q.length;
console.log(`     a radar look with its maps: ${avg(lookMs.filter((_, k) => k % 2 === 0)).toFixed(2)} ms calm, ${avg(lookMs.filter((_, k) => k % 2)).toFixed(2)} ms in the Storm`);
console.log(`     40 s of flight without GPS, every sensor: ${avg(navMs).toFixed(0)} ms`);
process.exit(failures ? 1 : 0);
