# Brubus viewer on React + React Three Fiber

This folder is the new home of the 3-D viewer. The classic page (`robotnav/viewer3d.html`, one 7,900-line file of
hand-written JavaScript on Three.js r128 from a CDN) stays the live demo until this app covers what it does; then
`python main.py course` will build this one into `docs/` instead.

## The stack

| Piece | What it does here |
|---|---|
| [React 19](https://react.dev) + TypeScript | The panels (map picker, preset paths, stage board) are components; the whole viewer is typed. |
| [React Three Fiber](https://r3f.docs.pmnd.rs) | The 3-D scene is React components too: terrain, water, scenery, routes, rover, towers. |
| [drei](https://drei.docs.pmnd.rs) | Ready-made pieces: orbit controls, fat lines for routes, HTML tags pinned to the scene. |
| [Zustand](https://zustand.docs.pmnd.rs) | One store for the viewer's state, read by the scene and the panels alike. |
| [three.js r187](https://threejs.org) | Up from r128: current colour management, WebGPU-ready, npm instead of a CDN. |
| [Vite](https://vite.dev) + [Vitest](https://vitest.dev) | Dev server with hot reload, production build, and the parity tests. |

Python still makes the maps and is the reference for every planner. `python main.py course` writes
`web/public/scene.json` (the maps, their costs and the 60 preset routes), and the app loads it.

## Run it

You need [Node.js 22 or newer](https://nodejs.org).

```bash
cd web
npm install
npm run dev        # http://localhost:5173, reloads as you edit
npm test           # the TypeScript planners against Python, on all 60 preset trips
npm run build      # type-check, then build to web/dist
```

## Same routes as Python, to the last bit

`src/core/planners.ts` is a typed port of `robotnav/algorithms.py` (and of the classic page's JavaScript): the same
neighbour order, costs, heuristic and tie-breaking. `src/core/planners.test.ts` holds it to Python's numbers in
`scene.json` with `===` and no tolerance: on every preset, A\* finds the same cells and the same drive time, Dijkstra
the same time, and the hill-blind shortest route the same time.

## Layout

```
src/core/    plain TypeScript, no React: the scene's types, Terrain (costs, heights), the planners, the colours
src/state/   the Zustand store: which map, which trip, the planners' results, what's on screen
src/scene/   React Three Fiber components: Ground, Water, Scenery, Routes, Rover, Markers, CameraRig, Viewer
src/ui/      React panels over the canvas: TopBar, PathsPanel, StageBoard
```

## What's ported, and what's next

Done (stage 1):

- The three maps with their terrain colours, water, rocks and trees, in the console look and the cinematic look.
- The 20 preset paths per map: draw any of them, or all; **Drive** races the five planners and the shortest route.
- **Set start & finish** by clicking the map, with each placement checked.
- The stage board, ranked by drive time, with cells searched; click a row to drive that planner's route.
- Bruce driving the chosen route at its true per-cell times; Overview, Chase and Top-down cameras.
- The four watchtowers.
- The classic page's procedural ground shader (`src/scene/groundMaterial.ts`, `src/core/groundDetail.ts`): grass,
  sand and rock detail from a noise texture made in code, sand ripples along the wind, lumps and strata on rock, wet
  ground at the water, and baked ambient occlusion. No image files; `groundDetail.test.ts` holds it to the classic
  page's numbers.

Still on the classic page, in the order they'll move:

1. The rest of the logic as typed modules with parity tests: D\* Lite (`robotnav/replan.py`), the air route
   (`robotnav/airspace.py`), the learned speeds (stage 3), the camera models (`robotnav/eyes.js`, in a Web Worker),
   and the C++ core as WebAssembly.
2. The screens (their overlays draw through the ground shader above): watch the search (split view), the limited-sensor drive and roadblocks, ✈ Air, ◆ AI, ◉ Camera,
   the operator console, the tour, and links to a view (`#desert/p19/drone`).
3. The look: the sky and haze shaders, the cinematic grade (via `@react-three/postprocessing`), the intro, the
   MIL-STD-2525 symbols, dust and tread marks, the mini-map.
4. The switch: `python main.py course` builds this app into `docs/`, and `viewer3d.html` retires.
