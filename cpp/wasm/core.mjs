// The WebAssembly build of the C++ core under Node, and a map file handed over to it.
import { readFileSync } from "node:fs";

export async function open(file) {
    const wasi = { clock_time_get: () => 0, fd_close: () => 0, fd_seek: () => 0, fd_write: () => 0 };   // the core needs no system
    const { instance } = await WebAssembly.instantiate(readFileSync(file), { wasi_snapshot_preview1: wasi });
    const x = instance.exports;
    x._initialize();

    // An array into the module's memory; the caller frees it.
    function put(Type, values) {
        const at = x.rn_alloc(values.length * Type.BYTES_PER_ELEMENT);
        new Type(x.memory.buffer, at, values.length).set(values);
        return at;
    }
    // A map file (cpp/include/robotnav/mapio.hpp says how it reads) into the module.
    function load(text) {
        const lines = text.split("\n");
        let i = 0;
        const head = {};
        const ponds = [], presets = [];
        for (; lines[i] !== "height"; i++) {
            const [key, ...rest] = lines[i].split(" ");
            if (key === "pond") ponds.push(rest.map(Number));
            else if (key === "preset") presets.push(rest.slice(0, 4).map(Number));
            else head[key] = rest.join(" ");
        }
        const R = +head.rows, C = +head.cols;
        const grid = () => { const out = []; for (let r = 0; r < R; r++) out.push(...lines[++i].trim().split(/\s+/).map(Number)); i++; return out; };
        const height = grid(), surface = grid(), obstacle = grid();
        x.rn_map_begin(R, C, +head.cell, +head.max_grade, +head.uphill, +head.short_tie);
        const name = put(Uint8Array, [...Buffer.from(head.theme), 0]);
        x.rn_map_theme(name, +head.seed);
        const h = put(Float64Array, height), s = put(Int32Array, surface), o = put(Int32Array, obstacle);
        x.rn_map_grids(h, s, o);
        const costs = head.surface_costs.split(" ").map(Number), c = put(Float64Array, costs);
        x.rn_map_surfaces(c, costs.length);
        if (head.sea !== "none") x.rn_map_sea(+head.sea);
        for (const [level, n, ...rc] of ponds) {
            const cells = []; for (let k = 0; k < n; k++) cells.push(rc[2 * k] * C + rc[2 * k + 1]);
            const p = put(Int32Array, cells); x.rn_map_pond(level, p, n); x.rn_free(p);
        }
        for (const [sr, sc, gr, gc] of presets) x.rn_map_preset(sr * C + sc, gr * C + gc);
        for (const p of [name, h, s, o, c]) x.rn_free(p);
        x.rn_map_done();
        return { R, C, presets };
    }
    return { x, put, load };
}
