// Motion limits in the WebAssembly build, as the page runs it: the time for both flights of each preset path, for Bruce's
// drive, and the memory it takes. With a file name, also every route's digest, to hold against the native build's.
//   node tools/limits_check.js [digest.txt]
const { readFileSync, writeFileSync } = require("node:fs");
const { join } = require("node:path");
const root = join(__dirname, "..");

(async () => {
    const { open } = await import(require("node:url").pathToFileURL(join(root, "cpp", "wasm", "core.mjs")));
    const flights = [], drives = [];
    let digest = "", most = 0;
    for (const theme of ["grassland", "desert", "island"]) {
        const { x, load } = await open(join(root, "robotnav", "assets", "robotnav_core.wasm"));   // a fresh one, as in a worker
        const map = load(readFileSync(join(root, "maps", `${theme}.map`), "utf8"));
        x.rn_limits_map();
        map.presets.forEach(([sr, sc, gr, gc], k) => {
            const a = sr * map.C + sc, b = gr * map.C + gc, t0 = performance.now();
            if (!x.rn_limits_fly(a, b, 1) || !x.rn_limits_fly(a, b, 0)) throw new Error(`no flight on ${theme} path ${k + 1}`);
            const t1 = performance.now();
            x.rn_limits_drive(a, b);
            flights.push([t1 - t0, `${theme} path ${k + 1}`]);
            drives.push([performance.now() - t1, `${theme} path ${k + 1}`]);
        });
        most = Math.max(most, x.memory.buffer.byteLength);
        if (process.argv[2]) {
            const at = x.rn_limits_digest(1);
            digest += Buffer.from(x.memory.buffer, at, x.rn_text_length()).toString("latin1");
        }
    }
    if (process.argv[2]) writeFileSync(process.argv[2], digest);
    const say = (what, q) => {
        q.sort((a, b) => a[0] - b[0]);
        const median = (q[q.length / 2 - 1][0] + q[q.length / 2][0]) / 2, [slow, where] = q[q.length - 1];
        console.log(`${what}: median ${(median / 1000).toFixed(3)} s, slowest ${(slow / 1000).toFixed(3)} s (${where})`);
    };
    say("WebAssembly, both flights of a trip", flights);
    say("WebAssembly, Bruce's drive", drives);
    console.log(`WebAssembly memory: ${(most / 1048576).toFixed(0)} MB of the 256 it may use`);
})();
