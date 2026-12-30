# Rover Hill Course — 3D Off-Road Robot Navigation

[![CI](https://github.com/henrykim-cs/brubus/actions/workflows/ci.yml/badge.svg)](https://github.com/henrykim-cs/brubus/actions/workflows/ci.yml)

**[▶ Open the live demo](https://henrykim-cs.github.io/brubus/)**: it runs in your browser, on a laptop or a phone,
with nothing to install. Press **▶ Tour** for a guided run through all three maps (about two and a quarter minutes).
Where 3D graphics are switched off, as on some work computers, it shows the recorded demo instead.

[![Watch the 69-second demo: the operator console tasks a tank and three drones, a roadblock forces a re-plan, and a watchtower detects and tracks a drone](docs/demo-poster.jpg)](https://henrykim-cs.github.io/brubus/brubus-demo.mp4)

**[▶ Watch the demo video](https://henrykim-cs.github.io/brubus/brubus-demo.mp4)** (69 seconds, no sound): the
operator console tasks the tank, assigns a survey to three drones, re-plans around a roadblock, and a
watchtower detects and tracks a drone. It is the real page, filmed frame by frame.

New here? [Who it is for](#who-it-is-for) says what problem it solves and what it does not claim, and [Why Brubus?](#why-brubus) says what the project is meant to show.

The rover is **Bruce**: a tracked, matte-black rhomboid tank. He finds his way
across three hilly maps (grassland, desert dunes with oasis ponds, and a tropical island) using five pathfinding
algorithms. Each map opens empty: add any of its 20 preset routes, or set your own start and
finish, and the rover works out the quickest path over the hills while a follow drone films it.
The screen reads like an operations console: a dark contour map, standard military map symbols with
callsign tags, and colour kept for meaning (blue is ours, red is the watchtowers and what they see).
Press **Cinematic** for the same scene in natural light: each map's own colours under a blue sky, a low golden sun
with long shadows and a filmic tone curve, the console's panels still on top. The vehicles move like machines, not
game pieces: Bruce rides on road wheels with springs and his tracks work against the ground, and each drone is a
tiltrotor whose autopilot flies the plan through the wind, from a calm day to a storm (**Weather**).
A dashed line shows the shortest route a robot that ignores hills would take, so you can see what
reading the terrain buys you. You can **watch the search**: two planners side by side, cell by cell.
And the rover can drive **seeing only a few metres around it**, re-planning with **D\* Lite** as it
discovers the hills, the water and any roadblock you drop in its way. Press **✈ Air** and our drone,
UAV-01, flies to the finish through the sky instead, keeping **out of the watchtowers' sight** behind
the hills. Take away its **GPS** and it finds its way by the shape of the ground below it. Press **▣ Console** and the same map becomes a small **mission-planning system**: you task the
tank and the drone, weigh three plans by time and by the **risk of being detected**, approve one, and watch it
run while the towers' **Kalman-filter tracks**, built from detections with no names on them and false
alarms among them, show where they think your vehicles are.

Python generates the maps and picks the routes. The code that decides every route exists three times:
in Python (the reference), in C++ (a core 27 to 68 times faster, with a command-line tool and a Python
module) and in the browser's JavaScript. All three give the same routes, search the same cells and
report the same times, to the last bit.

The machine-learning work ([Learning from the planner](#learning-from-the-planner)) comes in stages. A network
trained with PyTorch on 450 generated maps estimates the drive time left to a goal 9% off, where the straight-line
distance is 33% off; benchmarked inside A\* on maps it had never seen, it still lost to a classical technique,
landmarks, which now guide A\*: the same quickest routes, searching 4.8 times fewer cells. Then Bruce learned his
own terrain speeds from 300 trips of noisy driving logs, in a simulated world whose true speeds he can't see: on
maps he had never driven, his routes went from 6.9% slower than the quickest to 0.09%. Exploring (detours and
scouting trips onto ground he was unsure of) and a bigger network then went after that stage's two weak spots: the
worst of 720 trips went from 13.7% slow to 1.2%, and beach sand, which he had hardly driven, is better learned.
Last, Bruce picks his network's size himself, from a held-out slice of his own driving log, and so gets the small
network's quick start and the bigger one's finish. Press **◆ AI** in the [live demo](https://henrykim-cs.github.io/brubus/#desert/p19/ai)
to watch him plan with what he learned, against his built-in model and the true speeds. Then, in stage 4, he loses
his map of the ground (he keeps its heights) and has to see it: a camera, a small U-Net that labels 94% of the ground
right (colour alone, 84%), and a map that prices unseen ground by the ground round it bring his routes on maps he has
never seen from 11.6% slower than the quickest, driving blind, to 3.9%; his camera finding obstacles too, where it
sees them meet the ground, long before his 5 m sensor reaches them, takes that to 3.7%, and turning it from side to
side as he drives, to 3.5%; a wider lens left it there, and so did aiming it where a frame could change his plan
most; guessing the ground he hasn't seen from the heights round it took it to 3.2%. A second network that fills in
that ground from his whole map so far left the best eyes there but helped the weakest: colour alone from 5.2% to 4.5%,
driving blind from 9.7% to 8.9%. Press **◉ Camera** in the
[live demo](https://henrykim-cs.github.io/brubus/#desert/p19/camera) to watch him do it: each frame from his camera,
what the network makes of it, his map filling in as he drives, and the obstacles he spots ahead.

![Watch the search on the desert: Dijkstra (left) spreads out evenly while A* (right) heads for the finish; both find the same 2:25 route, but A* searches 2.5 times fewer cells](docs/search.gif)

## Who it is for

Bruce is a simulation, so there is no real fleet behind him. The question he is built around is one a real
operator would ask: **which way do I send this vehicle, and how much should I trust the plan?**

- 🧭 **The person sending a ground vehicle across ground they cannot fully see.** They need a route that is quick
  over the hills, avoids water and roadblocks, and does not fall apart when the vehicle's sensors are weak. A wrong
  route costs time, a stuck vehicle, or being seen. The camera study measures that cost: with no camera at all, a
  drive ends 8.9% slower than the quickest route, and camera labels plus the fill-in guess bring it down to
  roughly 4 to 4.5% (scored once, on trips held out from all tuning).
- 🎛️ **The person choosing between plans.** The operator console puts three plans side by side by time and by the
  risk of being detected, and the operator approves one. The decision stays with the person; the software's job is to
  make the trade-off visible.

⚠️ What this project does not claim: the maps are generated, not surveyed, no real vehicle or sensor feeds it, and the
console has not yet been tried by people outside the project. The next step is to put it in front of a few
real users, write down where they get stuck, and fix those places.

## Why Brubus?

Most pathfinding demos stop at "the algorithm found a path". BRUBUS asks what happens next, when the world is only
partly known and the answer has to be trusted. It is one project built to show four habits:

- 🎯 **Start from a decision, not a technique.** Every stage answers one question an operator would ask: which route,
  how sure, and what does not knowing cost. The camera study puts a number on it: 8.9% slower with no camera,
  roughly 4 to 4.5% with one.
- ✅ **Make the answer checkable.** The code that picks every route exists three times, in Python, C++ and JavaScript,
  and all three must agree to the last bit. When two versions disagree, there is a bug, and the tests find it.
- 🧪 **Test the learning honestly.** Settings are chosen on validation trips and scored once on trips held out from
  all tuning. Several ideas lost and the README says so: the learned heuristic lost to landmarks, the wider lens
  gave no measurable gain, and the first fill-in network memorised its training maps before it was fixed.
- 🚀 **Ship it so anyone can try it.** The whole thing runs in a browser tab with nothing to install, with the
  operator console, the camera view and a guided tour.

The name is BRUBUS, and the tank is Bruce. 🛡️

## In industry terms

For readers who know the usual names, here is what BRUBUS does under them, and where each part is explained.

| Term | What BRUBUS does |
|---|---|
| **Terrain rendering** | Three hilly 96 × 96 m maps drawn in the browser with Three.js and its own shaders: contour lines, shading in hollows, wet ground by the water, in a console look and a cinematic one ([more](#the-sky-light-and-scenery)). |
| **Viewshed** | For each of 8 flight levels, the cells the four watchtowers can see: within 24 m, and only along a clear line of sight past the ground and the trees. The drone's stealth route keeps out of them where it can; over the grassland's rolling hills it cuts the median time in sight by 98% ([more](#the-air-route-a-drone-that-stays-out-of-sight)). |
| **Terrain classification** | Three models label Bruce's camera frames by kind of ground. On 720 test frames from maps none of them trained on, the U-Net gets 94.3% of ground pixels right, against 90.6% for classic machine learning and 83.6% for colour alone ([more](#stage-4-bruce-learns-to-see-the-ground)). |
| **Persistent world model** | A map of the kind of ground in every cell, built up as he drives from the camera's labels and a 5 m range sensor, with a learned guess for ground he has not seen yet. D\* Lite re-plans on it: on 90 test trips held out from all tuning, his drives end 3.2% over the quickest route with the U-Net, against 8.9% with no camera ([more](#stage-4h-filling-in-the-ground-he-hasnt-seen)). |
| **Multi-target tracking** | The four watchtowers report noisy range-and-bearing detections with no names on them, plus false alarms. A tracker turns them into tracks: a Kalman filter per track, gating, global nearest neighbour assignment (the Hungarian method) and a likelihood-ratio score to confirm a track. Its settings were chosen on validation missions and it was scored once on 90 held-out ones with GOSPA: at the console's false-alarm rate it scores 3.3 m against 6.6 m for the first tracker's rules, with 0.2 false tracks a minute against 7 ([more](#tracks-without-names)). |
| **Radar signal processing** | Behind the console's Radar switch, each tower is a simulated 24 GHz FMCW radar: echoes sample by sample, range and Doppler FFTs, a zero-speed canceller for the ground and trees, beams across the receivers, cell-averaging CFAR and peak grouping, rain as volume clutter in a storm. Validated by Monte Carlo (0.105 false alarms a look against 0.1 designed, detection within 0.05 of the formula at every range, a 3.1 dB CFAR loss that the exact theory predicts), and run in the page through WebAssembly, the same to the last bit as the Python and the C++ ([more](#towers-as-radars)). |
| **GPS-denied navigation** | With no GPS, the drone finds itself by terrain navigation: a laser's heights of the ground matched against its map by a marginalized particle filter, with an inertial unit and a camera that measures its speed over the ground. On three test maps held out from all tuning, 97 to 99% of 1,200 flights a map come down, a median 0.22 to 0.31 m from the pad; on the inertial unit alone 56 to 71% do, 6 to 8 m from it. It says how sure it is, raises an alarm when the ground disagrees, and can start out lost ([more](#flying-without-gps)). |
| **Kinodynamic planning** | Behind the Motion limits switch, routes are planned within what the vehicles can do: a state lattice (cell, height, speed, heading) searched with A\* over 1,682 smooth moves for the drones, and headings, rounded corners and time-optimal speeds for the tracked rover. On three test maps held out from all tuning it beats today's planner with the same wing room on 715 of 720 flights, by a median 21 to 29%, and 2,880 simulated flights in four weathers touch nothing ([more](#motion-limits-routes-the-vehicles-can-really-drive-and-fly)). |
| **Vehicle dynamics and flight control** | A motion layer under the planners: Bruce's suspension (ten road wheels on springs and dampers, one-sided contact, bump stops, load transfer) and his tracks' speeds and slip on each kind of ground; each drone a tiltrotor (two rotors on tilting nacelles, wing lift, drag, rotor lag, ground effect) flown by an autopilot with a disturbance observer that is never told the wind, through Dryden turbulence. It is tested against the physics: sag, slopes, hover, steady wind, the turbulence's statistics, every preset route and air route ([more](#how-bruce-and-the-drones-move)). |
| **Operator interface** | The console: task a ground vehicle and three drones, compare three plans by time and by the risk of being detected, approve one, and follow it on a timeline, an event log and an after-action report ([more](#the-operator-console)). |

What these names do not mean here: it is a simulation on generated maps, with no real vehicle, sensor feed or deployment.
The world model is a grid over the height map, not a full 3D scene, and the towers' detections and false alarms come
from a simple model (one look a second, false alarms spread evenly over a tower's reach) or, behind the console's
switch, from a simulated radar, not from recorded sensor data. The drone's sensors without GPS are simulated too, with
chosen errors.

## Show it to someone

- **The live demo** (https://henrykim-cs.github.io/brubus/) is the same page as `output/course_3d.html`,
  served by GitHub Pages from `docs/`. Shared links show a preview card with a picture of the
  air route over the grassland: the drone's flight, the watchtowers' symbols and their sight domes.
- **▶ Tour** (top left, or add `#tour` to the address) plays a guided loop: each map flies in and five planners race
  its showcase path; then the desert watches Dijkstra and A* search side by side and shows what Bruce's camera sees
  (the **◉ Camera** mode below: each frame and what the network makes of it, his map filling in, and what seeing is
  worth), the island drives with a 5 m sensor and meets a roadblock, and the grassland rides along with the drone
  camera, shows Bruce planning the same trip with the terrain speeds he learned (the **◆ AI** mode below: what his
  built-in model expected, what each route really takes, and what learning did over the whole study), then takes to
  the air: our drone flies its stealth route past the watchtowers. The overview lays every route side by side. A
  caption says what's happening at each step. Touch anything to take over; the tour doesn't change the paths your
  browser remembers.
- **◆ AI** (top left, beside ✈ Air) shows the [learning work](#stage-3-bruce-learns-his-own-terrain-speeds)
  at work: Bruce plans each trip with the terrain speeds he learned from his own driving (blue), with his
  built-in model (amber), and with the true speeds he can't see (dashed: the quickest there is). The stage board
  shows what each route really takes and what he expected it to take, the rover drives at the true speeds, and
  the **Trips** buttons (0, 10, 30, 100, 300) step through his learning. In the browser his network and the
  hidden world give the same routes and times as Python, to the last digit.
  [`#desert/p19/ai`](https://henrykim-cs.github.io/brubus/#desert/p19/ai) opens it on the desert's path P19, and
  [`#desert/p19/ai/t10`](https://henrykim-cs.github.io/brubus/#desert/p19/ai/t10) after only 10 trips.
- **◉ Camera** (beside ◆ AI) shows [stage 4](#stage-4-bruce-learns-to-see-the-ground) as it happens: Bruce knows the
  heights, not the ground, and sees it with his camera as he drives. A panel shows each frame beside what the network
  makes of it, the ground he has seen takes the colour of what he believes it is, ground he hasn't seen is tinted with
  what the heights say it likely is, obstacles his camera spots ahead go on his map in red, and the stage board races
  the drive against the same trip with no camera, knowing the ground, and the quickest route there is. [`#desert/p19/camera`](https://henrykim-cs.github.io/brubus/#desert/p19/camera) opens it
  on the desert's path P19; add `/classic`, `/colour` or `/perfect` to read the camera another way, `/sensoronly`
  to leave finding obstacles to his 5 m sensor, `/ahead` to keep his camera from turning, `/value` to turn it where
  a frame could change his plan most, `/narrow` to keep its 90° lens, `/noguess` to price unseen ground by how
  common each kind is, or `/fill` and `/nofill` to have a network fill in unseen ground from his whole map, or not. The tour stops on the desert to show it. See
  [Stage 4b](#stage-4b-what-bruce-sees-in-the-live-demo), [4c](#stage-4c-obstacles-from-the-camera),
  [4d](#stage-4d-a-turning-camera), [4e](#stage-4e-a-wider-lens),
  [4f](#stage-4f-a-camera-that-looks-where-a-frame-could-change-his-plan) and
  [4g](#stage-4g-a-guess-for-the-ground-he-hasnt-seen) and [4h](#stage-4h-filling-in-the-ground-he-hasnt-seen).
- **Links to a view**: the address keeps up with what's on screen, so you can copy it and send it.
  [`#desert/p19/search`](https://henrykim-cs.github.io/brubus/#desert/p19/search) opens the search replay,
  [`#island/p20/sensor`](https://henrykim-cs.github.io/brubus/#island/p20/sensor) the sensor drive,
  [`#grassland/p15/air`](https://henrykim-cs.github.io/brubus/#grassland/p15/air) the air route,
  [`#desert/p19/drone`](https://henrykim-cs.github.io/brubus/#desert/p19/drone) the desert's path P19 past
  both oases with the drone camera, and `#tour/island` starts the tour on the island.
- **Motion limits**: [`#island/p20/air/limits`](https://henrykim-cs.github.io/brubus/#island/p20/air/limits) flies a stealth
  route the drone can really fly, with its pull on a dial: 34.8 s, where today's route takes 50.9 s flown for real. On the
  ground, [`#desert/p11/limits`](https://henrykim-cs.github.io/brubus/#desert/p11/limits) takes Bruce round the slip faces
  in 1:54 instead of 2:39. See [Motion limits](#motion-limits-routes-the-vehicles-can-really-drive-and-fly).
- **Flying without GPS**: [`#island/p20/air/nogps`](https://henrykim-cs.github.io/brubus/#island/p20/air/nogps) flies the
  drone round the island and over the sea with no GPS: in violet, where it thinks it is and how sure it is. Compare
  [`#island/p20/air/nogps/inertial`](https://henrykim-cs.github.io/brubus/#island/p20/air/nogps/inertial), on its inertial
  unit alone, and [`#grassland/p9/air/nogps/lost/overview`](https://henrykim-cs.github.io/brubus/#grassland/p9/air/nogps/lost/overview),
  where it wakes up lost and 2,000 dots close in on it. See [Flying without GPS](#flying-without-gps).
- **The operator console**: [`#grassland/ops/demo`](https://henrykim-cs.github.io/brubus/#grassland/ops/demo) opens the
  console and runs a short mission by itself: the tank is tasked, three drones are assigned a survey
  and fly it together, a roadblock appears in front of the tank and it plans again. See [The operator console](#the-operator-console).
- **Cinematic** (beside the camera views, or press **L**): the same scene in each map's own colours under a natural
  sky, a low golden sun with long shadows, the sun's disc and a filmic tone curve, with the console's panels on top.
  [`#island/p19/drone/cinematic`](https://henrykim-cs.github.io/brubus/#island/p19/drone/cinematic) opens it over the
  island's beach. See [The sky, light and scenery](#the-sky-light-and-scenery).
- **Weather** (beside **Cinematic**, or press **W**): Calm, Breeze, Windy or Storm. The drones fly through the wind
  and lean into it; Storm brings rain, a low grey sky and closer haze.
  [`#island/p20/air/storm/cinematic`](https://henrykim-cs.github.io/brubus/#island/p20/air/storm/cinematic) flies the
  island in a storm. See [How Bruce and the drones move](#how-bruce-and-the-drones-move).
- **Rotor tip lights**: press **G** to turn the drones' green rotor tip lights off and on (on by default).
- **How fast it runs**: add `#bench` to the address for a frame-rate benchmark on that device, or
  `?fps` (or press F) for a live frame counter. See [Frame rate](#frame-rate).

![The tour on the desert map: the camera flies in over the dunes and oases, five planners race the same trip, then Dijkstra and A* search for it side by side](docs/demo.gif)

## Run it yourself

You need [Python 3.10 or newer](https://www.python.org/downloads/) and [Git](https://git-scm.com/downloads).
Paste the lines one block at a time into a terminal (Terminal on Mac, PowerShell on Windows).

**1. Download the project**

```bash
git clone https://github.com/henrykim-cs/brubus.git
cd brubus
```

**2. Install the packages** in a virtual environment

Mac or Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Windows (PowerShell):

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

If PowerShell says running scripts is disabled, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`
once and activate again.

**3. Build the 3D viewer** (takes about 15 seconds)

```bash
python main.py course
```

**4. Open it in your browser**

Mac:

```bash
open output/course_3d.html
```

Windows:

```powershell
start output\course_3d.html
```

Or double-click `output/course_3d.html` in your file browser. The page needs internet the first
time to load the 3D library (Three.js). Pick a map at the top left, then click **More paths** or
**Set start & finish** to send the tank driving.

> Just want to look? Open the [live demo](https://henrykim-cs.github.io/brubus/), or download
> `output/course_3d.html` from the repo and open it. Neither needs Python.

### More commands

Run these from the same terminal, with the virtual environment active.

| Command | What it does |
|---|---|
| `python main.py paths --map island` | List the 20 preset paths behind "More paths" |
| `python main.py route --map island --preset 3` | Race the five planners and the shortest route on preset P3 |
| `python main.py route --map desert --start 80,10 --goal 12,85` | Same, for your own START and FINISH (the `row, col` shown in the viewer) |
| `python main.py score-route route.json` | Score a route you drew in the viewer and copied |
| `python main.py explore --map desert --preset 19 --sensor 5` | Drive seeing only 5 m, re-planning with D\* Lite; `--block 40,30` drops a roadblock, `--prior map` starts from the map |
| `python main.py fly --map grassland --preset 15` | The air route: the stealth flight against the direct one, seconds in sight and flight time |
| `python main.py route --map desert --preset 19 --engine cpp` | Any of `route`, `explore` and `fly`, computed by the [C++ core](#the-c-core) instead (same output) |
| `python main.py parity` | The C++ core against Python on all 60 preset trips: identical results, and how much faster (about 3 minutes) |
| `python main.py explore-bench` | Every preset at 5, 10 and 20 m: time lost to not knowing, D\* Lite's work against A\* from scratch (about a minute) |
| `python main.py terrain-bench` | Hills, slope limit and obstacle sweep (about 25 seconds) |
| `python main.py dataset build` | The [learning data](#learning-from-the-planner): 450 maps labelled with the true time to their goals (about 10 seconds with the C++ core) |
| `python main.py dataset check` | Checksums, the split by map, and labels re-derived by the Python reference |
| `python main.py dataset baseline` | How many cells A\* searches with today's estimate, a better hand-made one, and a perfect one |
| `python main.py learn eval` | The stage-2 benchmark on the test maps: the network and landmarks against the classical planners (about 15 seconds) |
| `python main.py learn train` | Train the network again (needs PyTorch: `python -m pip install torch`; about 2 minutes) |
| `python main.py route --map desert --preset 19 --landmarks` | Add A\* guided by 8 landmarks to the race: the same route, fewer cells searched |
| `python main.py speeds eval` | Stage 3: routes planned with Bruce's built-in model, stage 3's and stage 3c's learned speeds, and the true speeds, driven in the true world on the test maps (about 50 seconds with the C++ core) |
| `python main.py speeds learn` | Five careers of Bruce's on the same 300 missions (planning with what he believes or exploring; small network, bigger, or the size he chooses from his log), scored after 10, 30, 100 and 300 trips (needs PyTorch; about 25 minutes on two cores) |
| `python main.py vision build` | Stage 4's [camera frames](#stage-4-bruce-learns-to-see-the-ground): 12,960 frames from the learning data's maps, every pixel labelled (about 6 minutes on two cores) |
| `python main.py vision check` | Checksums, the split by map, and six maps' frames rendered again, bit for bit |
| `python main.py vision train` | Train the colour model, the classic model and the network again (needs PyTorch; about 17 minutes) |
| `python main.py vision heights` | Stage 4g's [guess for the ground he hasn't seen](#stage-4g-a-guess-for-the-ground-he-hasnt-seen): a network per kind of map, trained on the heights round each cell of the training maps and scored on the validation maps' cells (needs PyTorch; under a minute) |
| `python main.py vision fill` | Stage 4h's [network that fills in the ground he hasn't seen](#stage-4h-filling-in-the-ground-he-hasnt-seen): one per kind of map, trained on partial maps of 2,000 fresh training maps and scored on the validation maps', with the first try's record (needs PyTorch; about 25 minutes) |
| `python main.py vision choose` | The validation runs each way of seeing's drive settings were chosen from: stage 4's 41, stage 4c's 23 and its oracle, stage 4d's 18, stage 4e's 13, stage 4f's 12, stage 4g's 22 and stage 4h's 17, then their finals on all 90 validation trips (about seven hours on two cores) |
| `python main.py vision eval` | How well each one labels the test frames, then 90 test trips driven every way of seeing (about 25 minutes on two cores; `--sensor-only`, `--ahead`, `--narrow`, `--shares` and `--spread` drive stage 4's, 4c's, 4d's, 4e's and 4g's settings) |
| `python main.py tracking show` | The [towers' tracker](#tracks-without-names) on the test missions: GOSPA, false tracks a minute and detections given to the right track, for the chosen tracker and the ones it was compared with (`tracking test` scores them again, in about a minute; `tracking choose` runs the whole choice again, about 8 minutes on two cores) |
| `python main.py radar validate` | The [towers' radar](#towers-as-radars) by Monte Carlo: false alarms, detection against range in each weather, CFAR loss, accuracy, resolution, the zero-speed notch, clutter and rain; writes its card and `docs/radar-validation.png` (about 70 seconds with the C++ core) |
| `python main.py radar show` | One look's range-Doppler map in Calm and in Storm (`docs/radar-map.png`) |
| `python main.py radar track` | The tracker on the radar's detections against the formula's, on the validation and then the test missions, with paired bootstrap intervals (about 5 minutes with the C++ core) |
| `python main.py radar bench` | How long a radar look takes in the Python reference and the C++ core, on one core and on all |
| `python main.py nav show` | [Flying without GPS](#flying-without-gps): forty flights of one route on the inertial unit alone and with every sensor (`docs/nav-tracks.png`; `--map`, `--preset`, `--flights`) |
| `python main.py nav study` | The whole study: settings chosen on the validation maps, then the test maps, and waking up lost; writes its card and `docs/nav-study.png` (needs the C++ core; `--part lost` runs one part, about 3 minutes on 11 cores) |
| `python main.py nav bench` | How long a flight without GPS takes to work out in Python, C++ and WebAssembly |
| `python main.py limits show` | [Motion limits](#motion-limits-routes-the-vehicles-can-really-drive-and-fly): one flight as planned today and with the limits, and the sideways pull each asks for (`docs/limits-routes.png`; `--map`, `--preset`) |
| `python main.py limits study` | The study: the berth and the moves chosen on the viewer's maps, and what each limit is worth; writes its card (needs the C++ core and Node; `--part page` flies the viewer's trips as the page does, about a minute on 11 cores; the test maps are run once and not again) |
| `python main.py limits bench` | How long planning within the limits takes in Python, C++ and WebAssembly, and that they agree (about two minutes) |
| `python main.py limits routes` | The preset paths' routes the page carries, planned again (under a minute with the C++ core); `limits moves` writes the C++ core's table of moves |
| `python -m pytest -q` | Run the 575 tests (80 of them need the C++ core; skipped until it's built) |
| `python main.py demo`, `python main.py benchmark` | The original 2D grid version |

`python main.py course` writes the viewer twice: `output/course_3d.html` to open yourself, and
`docs/index.html`, the live demo, which adds the tags for link previews.

## Using the viewer

- **The intro**: the page opens on BRUBUS in heavy, flat off-white type, like a poster, over a dark sonar
  plot that fills the screen (near-black, with range rings and bearing ticks in the badge's olive), with the
  badge underneath: a steel shark's head inside an olive ring. The word is revealed left to
  right, then wipes away as the badge rushes toward you, and the black lifts as the map flies in. Click, tap
  or press any key to skip it, or add `?intro=0` to the address to turn it off.
- **Reading the screen**: graphite panels over a dark map with contour lines (a thin one every metre, a
  firmer one every 5 m), and colour only where it means something. Blue is ours: the rover, the drone, the
  selected route and its dashed comparison. Red is the watchtowers and the ground they see; green means
  hidden from them; amber is caution (slow ground, a roadblock, a plan that broke). Every other route is a
  thin grey line. The controls share one neutral style, with a warm off-white for what's switched on.
  Words are set in Inter, numbers in JetBrains Mono so columns line up.
- **Map symbols and callsigns**: the rover, the drone and the towers wear the US military's standard map
  symbols (MIL-STD-2525): a light-blue circle with a tank icon for the rover (friendly ground equipment), a
  light-blue dome with the UAV icon for the drone (friendly aircraft) and a salmon diamond with the sensor
  star for each watchtower (hostile ground sensor). Each carries a tag with its callsign and live data, such
  as `UAV-01 · 3.1 m AGL · 5.0 m/s` (AGL: above ground level), or `TWR-2 · TRACKING` while a tower sees the
  drone. The mini-map uses the same symbols.
- **Pick a map**: Grassland, Desert or Island (top left). Every map opens with a short fly-in to the
  Overview, empty, with the rover parked in the middle and no route on the board.
- **More paths** (next to Set start & finish): 20 routes per map, all optional. Tick one and its quickest
  path over the hills is drawn as a labelled line (P1–P20). The first path you add starts the rover
  on it. **Drive** on any row sends the rover along that path with the drone following, and the
  stage board races the planners on it. Each row shows the quickest time against the shortest
  route's time (for example `1:21 vs 1:59`). **Add all** draws every path; **Remove all** clears
  the map again. Taking off the path being driven switches the rover to the last path you added.
  In the air (**✈ Air**) the same 20 trips are flights: each row shows the stealth flight's time and
  its seconds in a tower's sight against the direct flight's (for example `0:45 · 0.0 vs 7.8 s`),
  ticked paths draw their stealth flights in the air, and **Fly** sends the drone along one. The
  flights are worked out in the background as the list or the added paths need them.
- **The shortest route** (dashed): the least-distance route between the same two points,
  which is what a robot that ignores hills would drive. The board ranks it with the planners, and
  the line under the table spells out the difference, such as "1:21 instead of 1:59 on the
  shortest route, 39 s saved". The **Shortest route** chip hides the dashed line; **All planners**
  shows every planner's route (grey, the selected one blue); **Search area** colours the ground the
  selected planner searched.
- **▶ Watch the search** (on the stage board): see [below](#watch-the-search).
- **The D\* Lite row**: the same trip, driven seeing only a few metres. See
  [Driving with a limited sensor](#driving-with-a-limited-sensor-d-lite).
- **Set start & finish**: the camera rises to a top-down map with a START and a FINISH marker you
  can set in any order and move one at a time. Three ways, all equivalent:
  - **Click the map**: the next click places whichever marker is chosen (the **Start** / **Finish**
    buttons). After the START, the FINISH is chosen automatically; after that, clicks keep moving
    the FINISH. A ring under the pointer shows where it would land (red where it can't), and a
    readout gives the exact row, column and ground.
  - **Drag a flag**: press on a START or FINISH flag (its ring or its label) and drag it. A plain
    click on a flag chooses it. Dragging anywhere else still moves the map.
  - **Type a position**: `row, col` in the box next to each button (`40, 12`, `40 12` and
    `(40, 12)` all work), then Enter. Escape undoes the typing.

  Every placement is checked: water, rocks, trees, the other marker's cell, spots off the map,
  and walled-in pockets (cut off by obstacles or slopes too steep to drive) are refused with the
  reason. As soon as both markers are down, all five planners and the shortest route are planned
  and drawn; any later move re-plans at once. **⇄** swaps start and finish. Uphill becomes downhill,
  so the times change. **Drive** sends the rover; Escape or **Close** leaves. The positions use
  the same `row, col` as `python main.py route --start … --goal …`, which gives identical results.
- **Draw your own**: in the planner, once there's a start and finish, draw a route by
  clicking points (each joins the last with a straight line). Lines that hit an obstacle or a
  too-steep slope are refused with the reason. **Drive it** ranks your route against the planners,
  and **Copy your route** gives JSON you can score in Python.
- **Speed**: the slider beside Set start & finish sets how fast the clock runs (4× to start with). In the air the
  drone flies at a quarter of it, so a flight starts at real time; the tour keeps its own 8×.
- **Weather**: the button beside **Cinematic** (or **W**) steps through Calm, Breeze, Windy and Storm, and the words
  `calm`, `windy` and `storm` in the address open in that weather (Breeze, the default, adds no word). A read-out
  beside it gives the wind at 10 m: its speed, where it comes from and its gusts (`Wind 12 m/s from 300° · gusts 16`);
  the console shows it too. Each watchtower carries a windsock that turns downwind and fills out with the gusts.
- **Cameras**: Drone (follows from ~15 m up), Top-down, Chase, Overview. The Drone view shows the
  camera drone's own read-outs, as on a drone feed: a compass strip of where it looks, with the rover
  or drone, the finish and the watchtowers marked at their bearings, and a tape of its height above
  the ground. The Overview fits the whole map into the space the panels leave free, so every path
  label stays visible. Far views draw thicker lines, close views thin ones. Leaves and cacti between the camera and the rover dissolve,
  so a plant never hides it. The added paths, the route being driven and a drawn route are
  remembered per map in your browser.

## Watch the search

**▶ Watch the search** replays two planners finding the route, side by side on a split screen (one
above the other on a phone): Dijkstra and A\* by default, any two of the five. Both expand one cell
per tick, so the lit area is the work each has done, and the bright edge is the frontier: cells
queued but not yet searched. When a planner reaches the finish, its route traces back from the
finish to the start, and the caption sums up. On the desert's P19 both find the same 2:25 route,
but A\* searches 2.5× fewer cells; Weighted A\* against A\*, or Greedy against anything, shows the
other side of the trade: far less searching for a slower route.

How it's drawn: each planner records the order it searched the cells in and when it first queued
each one. That goes into a small texture, one texel per cell holding 16-bit step numbers, and the
ground's own shader colours every cell by comparing them with the current step. The whole
animation is one number per frame, so it adds no draw calls; the two halves are the same camera
drawn twice with a scissor, sharing one shadow map. Dragging turns both.

## Driving with a limited sensor: D\* Lite

![D* Lite on the desert with a 5 m sensor: unseen ground is dimmed, the blue ring is the sensor's reach, the dashed line is the current plan and the amber one a plan that just broke; a roadblock is dropped ahead, and the panel counts the re-plans and the work against A* from scratch](docs/sensor.gif)

Pick the **D\* Lite** row on the stage board and the rover drives the same trip seeing only 5 m
round itself (10 m and 20 m in its panel). It starts knowing nothing but where the finish is.
Unseen ground is dimmed and assumed flat and open, the cheapest it could be, so its plan (dashed)
is an optimistic guess. Each time it moves a cell it senses every cell within range, and anything
new can only make moves dearer: a hill, soft sand, water, a rock. When that breaks the plan, the
broken plan flashes amber and [D\* Lite](https://cdn.aaai.org/AAAI/2002/AAAI02-072.pdf) (Koenig &
Likhachev, 2002) repairs it. It searches backwards from the finish and re-examines only the cells
whose cost to the finish the new ground changed, instead of planning again from scratch.
**Drop a roadblock** puts a steel tank trap anywhere on the map. It exists from that moment, and
the rover finds it when it comes into range.

The panel counts the re-plans, D\* Lite's work, and what A\* would have searched had it planned
again from scratch every time the plan broke. That's the fair comparison: costs only ever go up,
so a plan nothing broke is still the quickest. At every re-plan, D\* Lite's repaired plan is exactly
as quick as A\* from scratch on the same knowledge; the tests check that.

`robotnav/replan.py` is the reference (`python main.py explore` drives it from the command line);
the browser and the C++ core run line-for-line ports. Costs use `sqrt(run² + rise²)` rather than
`hypot`, so all three round alike. In a headless-browser test, 45 drives (three maps, three sensor
ranges, and roadblocks appearing mid-drive with each kind of prior knowledge) came out identical: the
same cells, the same work at every step, the same plans and the same cells sensed.

## The air route: a drone that stays out of sight

![Air mode on the grassland, seen from in front of the drone: UAV-01, tagged with its friendly-aircraft symbol, flies the direct route (dashed) inside a watchtower's red sight dome; a red sight line joins them, the telemetry reads Seen, and the hatched ground shows where the towers see even a low flight](docs/air.png)

Press **✈ Air** (next to the map buttons) and the trip is flown instead: our drone, UAV-01, matte black
a tiltrotor with a blue eye in its nose, takes off at the start and lands at the finish. Four watchtowers
(TWR-1 to TWR-4) stand on the highest open ground, at least 30 m apart, each with a searchlight. A tower
sees 24 m, but only along a clear line of sight: the hills and trees between it and the drone block
the view, so a drone flying low behind a ridge is hidden (terrain masking, as with real radar). Each
tower's reach is a faint red dome, with a range ring where the dome meets the ground.

The airspace is a stack of eight flight levels 3 m apart over the map's grid, the lowest just above
the lowest ground. A cell of airspace is free if it clears the ground, water, trees and rocks below
it by 2 m. The drone moves to any of the 26 neighbouring cells, but only if every cell the move
sweeps past is free, so it can't clip a hillside or a treetop. A move takes its length at 5 m/s,
plus 0.2 s per metre climbed. Two routes race on the board, both found with A\* and a straight-line
estimate (which never overestimates, so both are optimal for what they weigh):

- **Stealth A\*** (solid line) also pays 10 s for every second inside a tower's sight, so it hugs the
  valleys and slips behind hills when it can.
- **Direct A\*** (dashed line) ignores the towers and flies the quickest line.

The ground shows where the danger is, hatched: red where a tower sees even the lowest flight, amber
where flying low keeps you hidden. While a tower sees the drone, its searchlight turns to follow it,
a red sight line joins them and its tag reads TRACKING; the telemetry shows the height above the
ground, the climb rate, and **Seen** (red) or **Hidden** (green).
`robotnav/airspace.py` is the reference (`python main.py fly`), and the browser runs a line-for-line
port: the same free cells, the same cells seen by each tower, and the same flights, checked in a
headless browser on every map.

## Motion limits: routes the vehicles can really drive and fly

The planners so far treat a vehicle as a point. The drone changes direction at 5 m/s in no time, and Bruce takes a corner
at full speed and pays nothing for a side slope he would roll over on. Press **Motion limits** on the stage board and
every route is planned, or driven, within what the vehicles can do, so the times on the board are real ones
(`robotnav/limits.py`). It is off at first, and with it off nothing changes.

![The island's path 20 from above and the sideways pull each plan asks for: today's route zigzags round the coast and asks for up to 27.9 m/s²; the one planned with the limits is a smooth curve and stays under the 4 m/s² limit](docs/limits-routes.png)

On paper today's stealth route on the island's path P20 takes 35.4 s, 2.2 s of it in a tower's sight. It asks for up to
28 m/s² sideways; flown at the speeds the drone can really hold, it takes 50.9 s, 3.2 s of it in sight. Planned with the
limits, the flight takes 34.8 s, and is in sight for 4.7 s.

| Limit | Value | Why |
|---|---|---|
| Drone: speed | 5 m/s | today's planner's |
| Drone: pull across the ground | 4 m/s², turning, pulling away and braking together | a 22° bank: it leaves the autopilot, which has 35°, room for the wind |
| Drone: climb | 3 m/s, reached at 3 m/s² | gentle for a machine that can lift twice its weight |
| Drone: room | 2.5 m clear all round, and 2 m above what is below | the smallest tried with which nothing touched in any weather (below) |
| Bruce: speed | 1 m/s on firm level ground, slower on soft ground and uphill | the [time model](#cost-model-drive-time)'s |
| Bruce: pulling away and braking | 1 m/s² | full speed in half a metre |
| Bruce: turning | 45° a second | in a bend his outer track must keep to its speed too, so he slows down |
| Bruce: side slope | full speed up to 60%, down to a quarter of it at 100%, and no further | he tips at about 53° (133%); only the first and last leg may be steeper, as he can't choose where he starts and ends |

![The drone banks left round the island's coast; the board gives both times and the seconds in sight, and the Motion limits panel shows its pull as a dot inside the 4 m/s² circle, with bars for speed, climb and bank](docs/limits-air.png)

**How it works: the drone.** The search runs over a *state lattice*: not cells alone, but cells with a flight level, a
speed (hovering, 2.5 or 5 m/s) and one of 16 headings. 1,682 short moves join these states. Each is a cubic in time that
starts and ends at exactly the position and velocity of its two states, so any chain of them is a smooth flight, and one
that breaks a limit is never in the table. A\* finds the best chain, from a hover over the start to a hover over the
finish: the quickest for the direct route, and for the stealth route time plus 10 s for every second in sight, as today.
Its estimate never overestimates, so the chain is the best there is among these moves; on 120 test flights a search
without the estimate found the same cost every time. If there is no way through with 2.5 m of room it tries 2, 1 and 0,
and the board says so; none of the 720 test flights needed it.

**Bruce.** He searches over cells with the heading he came in on, going to a neighbouring cell or a knight's move away.
A corner is rounded, or he stops and turns on the spot, whichever is quicker. The quickest speeds along the finished path
are then worked out exactly, with one pass forward (how fast he can have got) and one back (how soon he must brake).

The lattice follows Pivtoraiko, Knepper and Kelly, "Differentially constrained mobile robot motion planning in state
lattices" (Journal of Field Robotics, 2009); the two passes are the idea of Bobrow, Dubowsky and Gibson, "Time-optimal
control of robotic manipulators along specified paths" (International Journal of Robotics Research, 1985).

![Motion limits on the ground, the desert's path 11: planned with his limits Bruce goes round the slip faces in 1:54; the old quickest route would take him 2:39 and crosses six legs over a 100% side slope](docs/limits-ground.png)

### What it is worth

The berth and the number of moves were chosen on the viewer's three maps by rules fixed beforehand, and the card with
them was committed before the test maps were run, once. Those are three other maps, with 120 trips each: 20 preset paths
and 100 random ones. Every row flies the same trips. "On paper" is what today's planner claims, "flown" is its route at
the speeds the limits allow, and "same room" is today's planner made to keep 2.5 m clear too, then flown so. That row is
the fair comparison, because the plain one saves time by passing closer than a wing's length: 611 of its 720 flights brush
something with a wing tip even in calm air.

**Stealth**: mean flight seconds, seconds in sight, and what the planner minimises (seconds + 10 × seconds in sight).

| Test map | On paper | Flown | Same room, flown | **Planned with the limits** | Better than same room |
|---|---|---|---|---|---|
| Grassland | 21.9 s, 2.3 s, 45.0 | 34.3 s, 5.9 s, 93.3 | 33.7 s, 8.3 s, 116.5 | **25.5 s, 6.5 s, 90.7** | 119 of 120, median 21% |
| Desert | 25.2 s, 1.3 s, 38.5 | 35.4 s, 3.0 s, 65.0 | 35.2 s, 3.8 s, 73.5 | **25.8 s, 2.9 s, 55.3** | 120 of 120, median 24% |
| Island | 20.0 s, 2.6 s, 46.2 | 31.5 s, 6.0 s, 91.2 | 34.4 s, 9.6 s, 130.7 | **27.1 s, 7.1 s, 97.7** | 118 of 120, median 27% |

**Time alone flatters the new stealth routes.** They are quicker than today's flown on every map, but on the grassland and
the island they are in sight longer. By the planner's own measure they beat today's flown route in the desert (by 9.8,
95% interval 7.7 to 11.9), can't be told from it on the grassland (2.7 better, −0.4 to 5.5) and lose to it on the island
(6.5 worse, 3.5 to 9.7). That is the price of wing room: a drone that keeps 2.5 m clear can't tuck in behind a tree or
a ridge as today's planner does.

**Direct**: mean flight seconds, with the seconds in sight, which this route ignores.

| Test map | On paper | Flown | Same room, flown | **Planned with the limits** | Better than same room |
|---|---|---|---|---|---|
| Grassland | 15.5 s (9.4) | 21.9 s (13.0) | 23.6 s (15.9) | **18.1 s (12.2)** | 120 of 120, median 23% |
| Desert | 15.3 s (10.9) | 21.0 s (14.6) | 22.0 s (15.7) | **15.8 s (11.4)** | 120 of 120, median 29% |
| Island | 13.4 s (9.8) | 18.8 s (13.8) | 21.0 s (18.1) | **15.8 s (13.0)** | 118 of 120, median 25% |

**Bruce**: mean drive seconds. One island trip has no way in either row, with his limits or without, and is left out of
both.

| Test map | On paper | Driven within his limits | **Planned with them** | Quicker | Time past his tipping point |
|---|---|---|---|---|---|
| Grassland | 116.1 s | 136.4 s | **120.8 s** | 120 of 120, median 10% | 23 s → 5 s |
| Desert | 104.8 s | 118.3 s | **107.0 s** | 120 of 120, median 7% | 243 s → 18 s |
| Island | 101.5 s | 118.2 s | **106.7 s** | 117 of 119, median 7% | 137 s → 19 s |

The last column adds up all the trips of a map: the time the motion layer has to hold him upright
([What it found](#bruce-road-wheels-springs-and-tracks)), today's routes against the new ones, both driven within his
limits. At the speeds they claim on paper, which hurry him across, today's routes need it for 14, 47 and 30 s. On 72 of the 359 trips today's route crosses a side slope over
100%, which his own planner may not. That is why he loses two island trips, by 9 and 14 s: today's routes there cross
side slopes of 114 to 128%. On the viewer's island path P20 it is the same, by 0.6 s: legs 74 to 77 of 77 cross 101, 124,
144 and 157%, and only the last of them is one he may take.

![Every trip on the test maps, planned within the limits against today's: the drones' stealth routes, their direct routes, and Bruce](docs/limits-study.png)

**In the wind.** The plans were flown by the [motion layer](#how-bruce-and-the-drones-move)'s tiltrotor in all four
weathers, 2,880 flights on the test maps: none touched anything, body or wing tip, and all landed. Today's plans as they
stand touch with the body on 310 of 720 flights in calm air.

| New plans, test maps | Calm | Breeze | Windy | Storm |
|---|---|---|---|---|
| RMS distance from the plan | 0.04 m | 0.05 m | 0.07 m | 0.14 m |
| Furthest above it | 0.11 m | 0.15 m | 0.66 m | 8.0 m |
| Furthest below it | 0.08 m | 0.12 m | 0.25 m | 0.31 m |
| Furthest across it | 0.11 m | 0.12 m | 0.38 m | 2.3 m |

The storm's drift is upwards: at the 35° limit of its tilt, the thrust the drone needs against the headwind also lifts
it. So 2.5 m of room is enough in a storm because what it must miss is below and beside it, not above. The page flies the
moves themselves; flown that way, the viewer's 720 flights in the same four weathers touched nothing either and asked for
3.9 m/s² at most.

With the drone's pull limit anywhere from 3 to 6 m/s² the new routes still beat today's planner with the same room
(viewer's maps, mean score on each), and nothing touches. Half the headings cost at most 1.7%, and one speed instead of
two at most 3.7%.

**On the page.** A note in a row says how many legs cross more than 100%, that there is no way within the limits, or that
a flight has less room than it should. The preset paths' routes ship with the page as strings of moves. Any other trip is
planned by the C++ core's WebAssembly build in a Web Worker; over the preset paths that build takes a median 0.34 s and at
most 1.3 s for both flights (under Node, on an M3 Pro), and 0.02 s at most for a drive. Until the plan is there, today's
route stays on screen, dimmed. In Python the same two flights on the island's path P20 take 34.5 s, and in C++ 0.54 s, with the same
moves.

**What's checked** (`tests/test_limits.py`, 40 tests; `tests/test_limits_page.py`, 23; and the `limits` ctest cases).
Every move keeps every limit at each millisecond; whole flights and drives do too; the estimates against searches without
them; Python, C++ and WebAssembly the same to the last bit on all 120 preset flights and 60 drives; the shipped routes are
the ones the planner finds; the page has each vehicle where the plan has it at 30 and 144 fps and after going back; and,
in a browser, that changing the map, path or mode in mid-trip or while a trip is being planned leaves nothing of the old
route. The browser tests need Playwright and are skipped without it.

**What it doesn't claim.** The limits are ones I chose for plausible vehicles, not measured on real ones. A route is the
best among the planner's moves, not the best there could be. The plans are made for still air: the autopilot deals with
the wind, the planner doesn't know of it. The operator console and the flights without GPS still use today's routes.

## Flying without GPS

![The page flying the island's path P20 without GPS, seen from the drone camera: UAV-01 over the sea with a violet ghost of itself where it thinks it is, and on the water below a violet ring and a cloud of dots; the Navigation panel says it knows its position to 1.6 m and is really off by 0.7 m](docs/nav.png)

GPS can be jammed, or lost behind a hill. Then a drone has to work out for itself where it is. Its inertial unit adds up
its own movements, but every small error adds up too: after a minute it is tens of metres off, after ten minutes
kilometres. BRUBUS's drone also measures the height of the ground below it with a laser and looks for where on its map
that run of heights fits. This is **terrain navigation**. It needs no signal from outside, and its error stops growing.

![Forty flights of the island's path P20 without GPS. On the inertial unit alone, 3 of 40 come down, none within 2 m of the pad; with all sensors all 40 come down within 2 m](docs/nav-tracks.png)

*Forty flights of one route, each with its own sensor errors, the same ones on both sides (`python main.py nav show`).*

In the page, press **✈ Air** and choose a **GPS** setting on the stage board:
[`#island/p20/air/nogps`](https://henrykim-cs.github.io/brubus/#island/p20/air/nogps) crosses the sea with every sensor,
`/inertial` and `/laser` after it take sensors away, and
[`/lost`](https://henrykim-cs.github.io/brubus/#grassland/p9/air/nogps/lost/overview) wakes the drone up not knowing where it is.
The drone is drawn where it really is; in violet are a ghost where it thinks it is, the ring it is 95% sure to be
inside, and dots for the places it still thinks possible. Over the sea the ring widens, because flat water looks the
same everywhere, and it closes again over the hills. **Another flight** flies the same trip with new sensor errors.

**The sensors** are simulated, with errors I chose (one standard deviation each):

| Sensor | What it gives | Its error |
|---|---|---|
| Inertial unit | Its own acceleration, added up to speed and position | 0.05 m/s in speed at the start, a constant 0.02 m/s² in acceleration, and a random walk of 0.01 m/s per √s |
| Altimeter | Its own height | 0.3 m, wandering over about a minute |
| Laser | The distance to what is below, once per metre flown | 0.1 m; over a tree or a rock it meets the crown or the rock 85% of the time |
| Camera | Its speed over the ground | 0.15 m/s on each axis, and 3% in scale |
| Map on board | The heights of the ground, and where the trees and rocks are | 0.25 m, alike over about 4 m |

**The method** is a marginalized particle filter: 1,000 guesses of where the drone is, each with its own small Kalman
filter for what follows from the position in a straight line (its speed, the inertial unit's error, the errors of its
height, of the map and of the camera's scale). A guess whose map explains the laser's readings gains weight, the others
fade. The idea of matching heights with a particle filter is from Bergman, Ljung and Gustafsson, "Terrain navigation
using Bayesian statistics" (IEEE Control Systems Magazine, 1999), and the split into particles and Kalman filters from
Schön, Gustafsson and Nordlund, "Marginalized particle filters for mixed linear/nonlinear state-space models" (IEEE
Transactions on Signal Processing, 2005). An autopilot steers the drone by the filter's estimate, so an error in the
estimate moves the real drone. Both routes keep 2 m clear of everything except at the pads, which makes them take
1% (desert) to 18% (island) longer.

**Results** on three test maps that no setting was chosen on. Each entry is 1,200 flights: how many come down
without touching anything or leaving the map, and how far from the pad those do (the median, and in brackets the 95th
percentile). Every row flies the same trips with the same sensor errors.

| | Grassland | Desert | Island |
|---|---|---|---|
| Inertial unit only | 60.2% · 6.21 m (20.8) | 71.3% · 8.39 m (26.4) | 56.2% · 6.39 m (17.9) |
| Inertial + camera | 96.6% · 0.48 m (1.0) | 98.8% · 0.50 m (1.1) | 94.2% · 0.55 m (1.2) |
| Inertial + laser and map | 98.1% · 0.66 m (1.8) | 94.2% · 1.27 m (3.9) | 91.0% · 0.84 m (2.7) |
| **All sensors** | 99.3% · 0.22 m (0.5) | 99.2% · 0.31 m (0.7) | 97.2% · 0.28 m (0.7) |
| Kalman filter: laser and map | 93.3% · 1.00 m (3.7) | 83.9% · 2.64 m (12.9) | 84.4% · 1.40 m (8.8) |
| Kalman filter: all sensors | 99.2% · 0.26 m (0.6) | 99.2% · 0.36 m (0.8) | 96.5% · 0.33 m (0.8) |

- **Without the ground to go by**, 56 to 71% of the flights come down at all, and then a median 6 to 8 m from the pad.
- **With every sensor** 97 to 99% come down, a median 0.22 to 0.31 m from the pad. The island is the hardest: 2.4% of
  its flights still touch something.
- **The camera alone does well on a short trip**, but its error keeps growing: on ten-minute patrols it is a median
  1.4 to 2.3 m off by the end. With the laser and the map as well it stays at 0.2 to 0.3 m.
- **The Kalman filter** (one guess instead of 1,000) is nearly as good while the camera helps it. With the laser and the
  map only it can lose its way for good: it ended 4, 21 and 6 of the 24 patrols on the three maps more than 10 m off,
  the particle filter none.

![How far off the drone is over ten minutes without GPS on the three test maps, on a logarithmic scale: the inertial unit alone drifts to kilometres, the camera creeps past a metre, and the particle filter with the laser and the map stays below a metre](docs/nav-study.png)

**Is it honest about how sure it is?** The drone claims a ring that should hold its true position 95% of the time. This
is how often it did, along all flights:

| | Grassland | Desert | Island |
|---|---|---|---|
| Inertial unit only | 95.8% | 95.1% | 94.8% |
| Inertial + camera | 98.0% | 97.7% | 97.0% |
| Inertial + laser and map | 97.5% | 95.3% | 96.9% |
| **All sensors** | 98.5% | 96.7% | 97.5% |
| Kalman filter: laser and map | 84.1% | 67.2% | 81.9% |
| Kalman filter: all sensors | 96.7% | 91.5% | 95.4% |

The particle filter's ring is about right, or a little too wide. The Kalman filter's, with the laser and the map only, is
far too sure of itself. As a second check, the study works out the Cramér–Rao bound, the least error that any filter could
have with these sensors: on ground without trees or rocks the particle filter with every sensor is
10 to 40% above it.

**How it notices that it is wrong.** A filter can be sure and wrong. So the drone compares each laser reading with what it
expected, and when the last 20 readings surprise it too much it raises an alarm, spreads its guesses 15 m wide again
and searches anew. To test this, 240 flights per map started 10 m from where the drone believed it was, without telling
it. With every sensor the alarm went on 97.5 to 100% of them, after a median 5 to 9 s; with the laser and the map only, on
90 to 100%. On ordinary flights with every sensor it never went off (none of 3,600), and with the laser and the map only on 2 of 3,600.

**Waking up lost.** Here the drone starts out wrong about its own pad by 15 m on each axis (cut at 30 m), knowing no more
than that and that the pad is on its map. It rises over everything and circles the middle of the map with 10,000
guesses. Guesses that are off the map don't count, and it doesn't steer by its own estimate while it is lost. When it has been
sure to 3 m for 3 s with no alarm, it plans a route from there and flies it. On the test maps,
1,200 flights each:

| Map | Found itself | After, median (90%) | Of that, rising | Over 4 m wrong when it said so | Came down | From the pad, median |
|---|---|---|---|---|---|---|
| Grassland | 99.9% | 16.1 s (22.1 s) | 4.6 s | 7 | 99.4% | 0.23 m |
| Desert | 99.8% | 17.6 s (24.9 s) | 2.1 s | 1 | 99.2% | 0.33 m |
| Island | 100.0% | 15.5 s (20.0 s) | 4.5 s | 2 | 99.1% | 0.27 m |

**How the settings were chosen.** The number of guesses, the alarm's level, the map error the filter allows for and the 2 m
berth were chosen on the validation maps (the viewer's three) by rules fixed beforehand, and so were the lost drone's two
safeguards, by comparing variants there. The test maps were then flown with those settings.
`robotnav/assets/nav.card.json` holds the values tried for the first four, how much the results change with other sensor
errors, and every result.

**What it doesn't claim**

- The sensors are simulated and I chose their errors. No real drone, sensor or map was involved.
- The drone always knows its heading exactly. A real one has to work that out too.
- The filter treats the drone as a point. The drone you see is flown along the resulting path for show.
- The laser's readings are taken along the planned flight, not from an airframe that swings round the corners.
- The maps are small (96 m) and hilly. Over a wide plain or open sea there is little to measure, and only the camera
  holds the error down.

**What's checked** (`tests/test_nav.py`, 39 tests, and the `nav` and `nav_golden` ctest cases). The drift follows its
formula, no filter beats the bound, the alarm, the berth and the landing do what is written here, and a lost drone says it
has found itself after three quiet seconds, not sooner. `robotnav/nav.py` is the reference. The C++ core and the page's
WebAssembly fly the same flights **to the last bit** (`cpp/tests/nav.digest`), and the page's playback is held against
the run at 30 and 144 frames a second. Forty seconds of flight with every sensor take about 146 ms in Python, 12 ms in
C++ and 24 ms in WebAssembly on the same machine (`python main.py nav bench`).

## The operator console

![The operator console on the grassland: the entity list (a tank, three drones, four towers) and the tasks on the left, the tank UGV-01 selected on the right, in view of a tower after a re-plan, the map with the towers' sight domes in the middle, and the timeline with a lane per vehicle and the event log along the bottom](docs/console.png)

Press **▣ Console** (next to the map buttons, or add `#ops` to the address) and the map is run as a
mission. Our four vehicles, the tank UGV-01 and the drones UAV-01 to UAV-03, and the hostile watchtowers become
**entities** in a list with their status, grid position (metres east and north), heading and speed.
Select one (click its row, click it on the map, or press its number) and the panel on the right shows
the rest: height above ground, which towers have it in view, the track the towers hold on it, and its
task.

**Tasking.** Select a vehicle and press **T**. The camera rises to a top-down map; click where it should
go, and set limits if you want them: the **risk of detection** you'll accept and how soon it must
**arrive**. The console answers with three plans side by side, each with its time, distance and risk:

| Plan | What it is |
|---|---|
| Fastest | The quickest route, whatever sees it |
| Balanced | The trade nearest to "as quick as the fastest and as safe as the stealthiest" |
| Stealthiest | The safest route the planner finds, however long |

Under the table, a chart of **time against risk** shows every trade the planner found (it runs the same
A\* for eleven prices on risk, from nothing to 256 s per unit of hazard), with the three plans marked and
your limits shaded. The fastest plan that keeps the limits is picked for you; you can pick another.
**Run 1,000 trials** flies or drives the chosen plan a thousand times with the towers' looks left to
chance and reports how often it was detected, with a 95% interval, next to the plan's own figure.
**Approve & send** and the task goes through its life: **sent**, **running** once the vehicle
acknowledges, then **done**, or **failed**: late, no way through, or detected when you set a risk limit.

![Planning a task for a drone: three flights on the top-down map; the fastest runs a 97% risk of detection, the balanced one 17% and the stealthiest 1.1%; the chart shows every trade between time and risk, and 1,000 trials put the balanced plan at 18% (16% to 20%)](docs/console-plan.png)

**Timeline and event log.** Everything that happens is logged with a UTC time, the way an operations
log reads: `19:11:13Z TWR-1 detected UAV-01 at 7 m (87% a look)`, `19:11:14Z TWR-1 track on UAV-01
confirmed`, `07:49:07Z UGV-01 re-planned: roadblock at 047 031, 97 s to go`. The timeline above the log
has a lane per vehicle with a bar per task, amber while it was in a tower's view and red while the
towers held a track on it, and a tick per event. **Drag the timeline** (or click a log line) and the map
shows that moment again: the vehicles and the tracks go back to where they were, the mission itself
waits, and **Live** returns to now. Drop a roadblock (**B**) in front of the tank and it notices it from
5 m away and plans again from where it stands; if nothing gets past, the task fails and the log says why.

**After-action report.** **Report** (or **R**) puts the mission on one page: how long it took, tasks
done and failed, detections, false tracks, a map of where each vehicle went (amber in view, red while tracked), each
task as planned against how it went, and the whole log. It's a self-contained HTML page you can download
or print.

![The after-action report: duration, tasks, detections and re-plans at the top, then the map of the routes all four vehicles took](docs/console-report.png)

**Command bar.** **Ctrl+K** (or **⌘K**) lists every action by name; type a few letters and press Enter:
"task uav", "report", "sel twr-3", "map desert", "demo". The keys: **T** task, **B** roadblock, **R**
report, **S** survey, **Space** pause, **L** live, the number keys select, **Esc** cancel.

### Several vehicles at once

![A survey being planned: three points marked on the top-down map, the table giving each point its drone with the time and risk of the flight, while the tank is already under way on its own task](docs/console-survey.png)

The fleet is a tank and three drones, and a **survey** (**S**) tasks several of them in one go. Click up
to three points on the map (one for each free vehicle) and the console decides **who goes where**. It
plans every vehicle's route to every point with the same planners as a single task, prices each at its
time plus 4 s per unit of hazard, and then picks the pairing whose total is least. That is the
assignment problem, solved exactly with the Hungarian method (`robotnav/assign.py`, O(n³)), not by
giving each point its nearest vehicle: nearest-first can hand the first point a vehicle that another
point needed more. The panel shows both totals, so you can see when the simple rule would have cost
more. The tests compare the method with trying every pairing on several hundred random cases.

**Keeping apart.** Two drones in the air keep 3 m between them. The plans are checked against each
other before anything is sent: each flight is stepped through in quarter seconds against the flights
already approved (and the ones already in the air), and if it would come too close, it **holds on the
ground** a second at a time until the way is clear. The table shows each hold, the timeline shows it
as a gap before the flight's bar, and the log says why: `UAV-02 holds 2 s on the ground: keeps 3 m
from UAV-03`. Sent the same way without the hold, the browser test's three flights pass 1.9 m
apart; with holds of 0, 2 and 1 s they never come within 4.2 m.

![Three drones in the air at once on survey tasks while the tank drives its own route; the timeline has a lane for each vehicle](docs/console-fleet.png)

Everything else works per vehicle as before: each has its own task, its own lane on the timeline and
its own tracks if the towers pick it up, and the after-action report draws all four routes. **Demo**
in the command bar runs the lot: the tank is sent off, three points are surveyed by the drones, and a
roadblock drops in front of the tank.

### Detection, tracks and risk

![A track up close, from the follow camera: the drone UAV-01 in the searchlight of the tower TWR-4, and the track's 95% ellipse on the ground a few metres off the drone's true position](docs/console-track.png)

In the console a tower doesn't simply see or not see. It looks once a second, and each look detects a
mover in clear view with a probability that falls with range, the textbook figure for one look at a
fluctuating (Swerling 1) target:

    Pd = Pfa ^ (1 / (1 + SNR)),    SNR = SNR50 × (10 m / range)^4

The signal-to-noise ratio falls with the fourth power of range, as the radar equation says, and SNR50
is set so that a look detects half the time at 10 m (with a false-alarm setting Pfa of 10⁻⁴). That
makes 98% a look at 4 m, 74% at 8 m, 27% at 12 m, 4% at 16 m and 0.1% at the 24 m edge. No line of
sight, no detection (hills and trees mask, as before), and nothing is detected standing still: the
towers pick out movers.

**Risk a planner can add up.** A place's *hazard* is the rate that matches its Pd, −ln(1 − Pd) per look,
summed over the towers. The chance of crossing a route undetected is then exp(−hazard added up along
it), so hazard adds along a path the way time does, and "time + w × hazard" has a shortest path. A\* with
the usual straight-line estimate finds it (the estimate ignores hazard, so it never overestimates), and
sweeping w gives every trade between quick and safe that a weighted sum can reach: the line on the chart.

**Tracks.** Each detection is a noisy range (±1.5 m) and bearing (±5°) from its tower. A **Kalman
filter** fuses them, from whichever towers detect, into a track: position and velocity, with a
covariance that says how sure the towers are. The model is a target at steady velocity shaken by random
accelerations (1.5 m/s²). The console's first tracker knew which vehicle each detection came from: an
extended Kalman filter per vehicle, confirmed after two detections. Now the detections carry no names
and false alarms come mixed in, and a tracker has to sort them out ([below](#tracks-without-names)). A
confirmed track is dropped after 2 s without a detection, its ellipse swelling while it coasts. On the
map the track is its 95% ellipse on the ground with a cross at the estimate, and the tower's searchlight
follows the *estimate*, not the vehicle: you see where the towers think it is next to where it really is.

**What's checked.**
- `robotnav/sensing.py` is the reference for the detection curve, the hazard, the first tracker's
  filter and the confidence interval, with its constants; the page takes the constants from it.
  `tests/test_sensing.py` checks that hazard adds up to the chance of no detection, that 20,000
  simulated crossings agree with the risk figure, that a track beats any single detection (1.7 m
  against 3.4 m on average) and learns the velocity, and that the filter is honest about its error
  (the error measured in its own covariance averages 1.7, against 2 for a perfectly tuned filter).
- A headless browser clicked through the console (53 checks) when it was built. The page's chance per
  look, its first Kalman filter after six detections, its ellipse and its interval matched the Python
  reference to nine digits. Each plan's risk, recomputed from the towers' chance per look at every
  step, is the figure shown. Flown 120 times each in the live simulation, the three plans were detected
  99%, 36% and 0% of the time against figures of 98.5%, 31% and 0%, inside the 95% intervals; over
  200,000 trials the figure and the count agree to a tenth of a percent (26.6% against 26.7%). The
  tracker that replaced the first filter is checked against its Python reference in the tests
  ([below](#tracks-without-names)).
- Also: a detected task with a risk limit ends failed and says which tower, the tank never drives
  through a roadblock, and the replay puts the vehicles back where the recording says.

The console's planning and tracking run in the browser; the Python modules are the reference for the
sensing arithmetic and the tracker, not a second console, and the C++ core doesn't have these yet.

### Tracks without names

![The console on the grassland, paused, after the tank and the three drones were sent on their fastest routes past the towers: TWR-2 is tracking, and its track on the drone UAV-03 is drawn on the ground as a 95% ellipse with a cross at its estimate, while the tank UGV-01 drives in view of TWR-4; the log reads "detected UAV-01 at 10 m", "track T13 confirmed on UAV-01", "detected UAV-03 at 8 m" and "track T14 confirmed on UAV-03"](docs/console-tracks.png)

A real tower doesn't know whose echo it got. So the console's towers now report each look's detections
in no particular order, with no names on them, and with false alarms among them: 0.1 a look per tower
on average, scattered evenly over its 24 m reach, so about one look in ten brings one. A tracker
(`robotnav/tracking.py`, ported to the page as `robotnav/tracker.js`) works out which detections
belong together:

- **A filter per track.** Each range and bearing becomes a position with its own covariance (a
  converted measurement), so the Kalman update is linear and stays sound right beside a tower, where a
  metre's move swings the bearing a long way.
- **Gating.** A detection can join a track only inside the track's 95% gate: its squared Mahalanobis
  distance from the predicted position, under the track's and the detection's uncertainty together,
  must be under 5.99.
- **Assignment.** Each look is one assignment problem: at most one detection per track and one track
  per detection, at the least total distance. The survey's Hungarian method (`robotnav/assign.py`)
  solves it exactly, which is called global nearest neighbour. Confirmed tracks choose first, then
  tentative ones, and a detection left over starts a tentative track.
- **Confirming by score.** A tentative track keeps a log-likelihood ratio, as in a sequential test.
  Each detection adds how much likelier it is to come from a target than from a false alarm (more for
  a close fit, less where false alarms are common), and each look that should have seen the target
  and didn't takes a little away. At 3 the track is confirmed; below −2, or still tentative after 4 s,
  it is deleted. A confirmed track is dropped after 2 s without a detection.

The console knows which detections were false alarms, since it made them, so its log can say a track
was built from them and the after-action report counts false tracks. The tracker never sees that.

**How it was chosen and scored.** Python simulates the towers' looks the way the page does. In each
mission the tank drives past one tower and three drones fly four passes each across it; there are 30
missions per map. The settings were chosen on missions over the viewer's three maps, and the test
missions run over three other maps, made with another seed and used once, at the end. Every mission is
run at four false-alarm rates: none, the console's 0.1 a look, 0.25 and 0.5.

The yardstick is **GOSPA** (generalized optimal sub-pattern assignment), taken once a second. It pairs
the tracker's confirmed tracks with the reference's, adds up the squared distances of the pairs, and
charges each track missed or extra like a pair 7.1 m apart (half the square of a 10 m cut-off; tracks
further apart than that aren't paired). So one number covers accuracy, missed tracks and false ones,
and lower is better. The reference isn't the vehicles' true positions. It is an oracle: the first
tracker's rules, told each detection's true source, with no false alarms. Its own tracks are about 4 m
from the vehicles on average, the limit of towers that see a drone at 12 m on a quarter of their looks,
so scoring against it measures what the missing names and the false alarms cost rather than that limit.

900 settings were screened on 10 missions per map: gate, acceleration noise, starting speed spread,
drop time, and either *M detections within a window* or the score's thresholds. The best 5 were scored
again on all 90 validation missions, and the rule was the least GOSPA averaged over the four rates. A
first pass chose at the console's rate alone and picked "two detections within 2 s". On the
validation missions that rule made 20 false tracks a minute at the highest rate and scored worse than
holding no tracks at all (6.7 m against 4.8 m), so the rule became the average over the rates before
the test missions were touched. The card (`robotnav/assets/tracking.card.json`) keeps both passes.

On the test missions, GOSPA in metres (lower is better), about 7,700 scored seconds at each rate:

| Tracker | No false alarms | 0.1 a look (the console's) | 0.25 | 0.5 |
|---|---|---|---|---|
| **Chosen**: global nearest neighbour, confirmed by score | **2.95** | **3.29** | **3.62** | **4.11** |
| The same, each detection to its nearest track | 3.02 | 3.40 | 3.83 | 4.28 |
| The best rule by count (3 detections within 3 s) | 3.72 | 3.75 | 3.95 | 4.44 |
| The first tracker's rules (2 detections, 4 s, nearest) without names | 3.49 | 6.55 | 10.54 | 15.46 |
| No tracks at all | 4.80 | 4.77 | 4.75 | 4.89 |

At the console's rate, against the first tracker's rules without names, the chosen tracker makes 0.2
false tracks a minute against 7.0, puts 80% of the vehicles' detections that reach a confirmed track on
that vehicle's own track against 54%, and its matched tracks are 2.3 m from the oracle's against 3.4 m.

What it doesn't do as well:

- **It holds tracks less of the time.** It wants more evidence before confirming and lets go after 2 s,
  so at the console's rate it holds 46% of the oracle's track-seconds, against 71% for the first
  tracker's rules. It wins on GOSPA by not making false tracks, not by holding more.
- **At the highest rate the margin is thin.** At 0.5 false alarms a look it is 16% better than
  holding no tracks at all: with false alarms that common, the score needs more detections to confirm
  a track, and it holds 30% of the oracle's track-seconds.
- **It's told the false-alarm rate.** The score uses the rate each mission runs at (in the console,
  0.1 a look); estimating the rate from the looks themselves isn't done.
- **The grid's edge.** The chosen gate, acceleration noise, score threshold and drop time are all the
  smallest the screen tried, so a wider search might do better.
- **One hypothesis.** Global nearest neighbour commits to one assignment per look. Joint probabilistic
  data association or multiple-hypothesis tracking would keep alternatives open; neither is here.

**What's checked** (`tests/test_tracking.py`, 9 tests). The filter's basics, and two tracks a metre
apart where giving the first its nearest detection leaves the second a poor one: the assignment finds
the better pairing and nearest-first doesn't. Confirming by count confirms and drops when it should; by
score, a steady target confirms and a lone false alarm fades. GOSPA's parts add up, the missions and
looks repeat exactly, and the Python towers' chance per look matches the sensing model's. The page's
tracker, run under Node (`tools/track_check.js`) on the same looks with false alarms, gives every
detection to the same track as Python and the same confirmed tracks, to the last bit, in four variants.
The card's chosen settings are the ones the page uses, and they beat the first tracker's rules on the
test missions at every rate with false alarms. `python main.py tracking show` prints the test table.

## Towers as radars

![The operator console on the island, paused four seconds into the demo, with the tower TWR-1 selected: its radar panel shows the range-Doppler map of the tower's last look with one CFAR detection circled at 7.5 m and +3.8 m/s, the top-down display with the detection south of the tower, and the read-outs (noise floor 0.0 dB, 1 detection, 0 false, 2.3 ms a look); the log reads "detected UAV-02 at 8 m, 3.8 m/s away (radar, 16 dB over the noise)"](docs/console-radar.png)

The formula above says how often a tower detects. Behind the console's **Formula / Radar** switch, each
tower is instead a simulated radar, and every look is worked out from the echoes up: the movers and the
map's trees, rocks and ground reflect, receiver noise and, in Storm, rain are added sample by sample,
and the radar's own processing decides what it detected. The detections, false alarms included, go to
the same tracker. The formula stays the default; to see the radar, open the island's demo,
[in Calm](https://henrykim-cs.github.io/brubus/#island/ops/demo/radar) or
[in Storm](https://henrykim-cs.github.io/brubus/#island/ops/demo/radar/storm) (the island's demo is the
one where the vehicles cross the towers' view), click a tower in the entity list to open its radar
panel, and set **10×**. The link word `radar` keeps the switch in the address.

**The chain** (`robotnav/radar.py` is the reference; `cpp/src/radar.cpp` the same in C++):

1. **Echoes.** Four panels of 90° cover the full circle, each with one transmitter and eight receivers (four across,
   two high), tilted 20° down. A look is 128 chirps of 32 samples. A mover adds a complex exponential whose step
   from sample to sample is set by its range, from chirp to chirp by its radial speed, and across the receivers by
   its direction; its power falls as 1/R⁴, with one Swerling 1 draw a look. The map's trees, rocks and ground add echoes at
   zero speed (884 scattering points round the study's tower). Noise is complex Gaussian.
2. **Beams.** The receivers are combined into four beams per panel (an FFT across the four columns).
3. **Processing.** A Hann window and the range FFT; a **zero-speed canceller** (the mean over the chirps is
   removed, which takes static echoes out exactly); a Hann window and the Doppler FFT; **cell-averaging CFAR**
   along the speed axis, with 2 guard and 8 training cells on each side; peak grouping (a detection is the
   strongest of its eight neighbours); then interpolated range and speed, the bearing from the phases across the
   columns and the height from the phase between the rows.

| Parameter | Value |
|---|---|
| Carrier, sweep | 24.125 GHz, 200 MHz: range bins of 0.75 m, 32 of them to 24 m |
| Chirps | 128, 200 µs apart (25.6 ms a look): speed bins of 0.243 m/s, unambiguous to ±15.5 m/s |
| Panels | 4 × 90°, 2 × 4 receivers each, tilted 20° down, the eye 6 m up |
| CFAR | Cell-averaging along speed, 2 guard and 8 training cells each side, 2.7 × 10⁻⁶ a cell: about 0.1 false alarms a look |
| Signal | Every mover 0.1 m², Swerling 1; SNR set so a look detects half the time at 10 m, as the formula does |
| Clutter | Trees 1 m², rocks 0.5 m², ground σ⁰ = 0.03 sin(grazing), water 0.001 |
| Rain (Storm) | 25 mm/h, Marshall–Palmer (Z = 200 R¹·⁶), 7 m/s fall speed, a Gaussian spread of speeds around the wind's radial part |

![Left: detection against range, one look: the simulated radar at random geometry in Calm (amber) and Storm (red) beside sensing.py's formula (dotted green), the simulated mover on a bin and a beam's axis (blue dots) on the CA-CFAR theory curve (blue), and the known-noise curve (grey dashes). Right: detection against radial speed at 8 m, near zero below 0.1 m/s and 0.62 at the minimum detectable speed of 0.15 m/s](docs/radar-validation.png)

**Validated by Monte Carlo** (`python main.py radar validate`, 8,000 looks or more for every figure, about
70 seconds with the C++ core; every figure is in `robotnav/assets/radar.card.json`):

- **False alarms.** 32,000 looks of noise alone: 0.105 a look (95%: 0.102–0.109), or 2.87 × 10⁻⁶ a cell against
  2.95 × 10⁻⁶ predicted. In Storm, 0.102 a look (0.095–0.109): the CFAR follows the rain.
- **Detection against range**, mover and geometry at random, against the formula's chance per look:

  | Range | 5 m | 8 m | 10 m | 12 m | 16 m |
  |---|---|---|---|---|---|
  | Formula (`sensing.py`) | 0.954 | 0.743 | 0.500 | 0.265 | 0.041 |
  | Radar, Calm (and Breeze and Windy) | 0.951 | 0.746 | 0.510 | 0.314 | 0.040 |
  | Radar, Storm | 0.924 | 0.701 | 0.460 | 0.284 | 0.035 |

  The radar is within 0.05 of the formula at every range, not on its curve: at 12 m it detects 0.31 against
  0.265, well outside the noise at 8,000 looks (the curves' shapes differ, since the radar's SNR varies with
  where a mover falls on the beams and bins). Breeze and Windy are the same looks as Calm: only rain changes
  what the radar sees. In Storm the rain raises the floor the CFAR measures, and detection drops by up to 0.05.
- **CFAR loss.** A mover on a bin and a beam's axis follows the CA-CFAR theory (blue). The loss against known
  noise is 3.09 dB simulated and 3.07 dB from the exact theory. The textbook figure, for 16 independent
  training cells, is 1.84 dB: the Hann window makes neighbouring speed bins correlated, so the 16 cells act like
  9.9 independent ones.
- **Accuracy** (7,487 detections of 8,000 at 5 m, median 25 dB): range 0.05 m RMS, bearing 0.022 rad (1.3°),
  height angle 0.031 rad, speed 0.027 m/s or better 95% of the time (a few detections in a neighbouring bin
  lift the RMS to 0.25 m/s). On the tracker's missions, where detections are weaker and further, the errors are
  0.29 m and 0.046 rad, against the formula's 1.5 m and 0.087 rad (5°); the tracker in radar mode uses them.
- **Resolution.** Two movers one range bin apart are both detected 11% of the time, two bins 38%, three bins
  91%. In speed: two bins 29%, twelve bins 97%, but three to six bins under 1%. That is the CA-CFAR's
  **target masking**: a mover in the other's training cells (3 to 10 bins off) raises its threshold.
- **The zero-speed notch** (right). The canceller removes the ground and trees: with it, 0.103 false alarms a
  look with all 884 clutter echoes in (the noise's own rate); without it, 21.6. It takes slow movers too: the
  **minimum detectable speed** is 0.15 m/s (detection 0.62 at 8 m, against 0.76–0.82 from 0.2 m/s up), and a
  drone hovering, or crossing a tower's beam square on, isn't seen. The unambiguous speed is ±15.5 m/s and the
  first blind speed above zero is 31.1 m/s; the drones cruise at 5 m/s.
- **Rain.** Its spread of speeds is worked out from the beam's width across the wind (1.38 m/s), the drops' fall
  through the tilted beam (2.67 m/s), the wind's shear (0.65) and gusts (0.66): 3.14 m/s in all, which gives 0.104
  false alarms a look over 16,000 looks, as without rain.

![One look of one panel, in Calm and in Storm: the range-Doppler maps, power over the noise in dB, with the CFAR detections circled and the three movers' true places crossed; the zero-speed notch is marked, and in Storm rain fills the near ranges at positive speeds, where one mover at 9 m is lost](docs/radar-map.png)

**The tracker on radar detections** (`python main.py radar track`, about 5 minutes with the C++ core). The same
tracker on the same 90 test missions as [above](#tracks-without-names), each sensor's detections in turn. Sensors
are compared on GOSPA against where the vehicles really are; the oracle column scores each sensor against an
oracle built from its own detections, so it compares trackers on the same detections and not sensors:

| Towers' sensor, tracker | GOSPA against the vehicles | Against its oracle | False tracks a minute | Detections on the right track |
|---|---|---|---|---|
| The formula (the console's default) | 9.13 m | 3.29 m | 0.20 | 80% |
| Radar, with the formula's errors in the tracker | 9.09 m | 3.11 m | 0.56 | 81% |
| Radar, with its measured errors | 9.14 m | 3.17 m | 0.66 | 87% |
| **Radar, with its errors and the false-alarm density** (the console's radar mode) | **9.15 m** | 3.18 m | **0.46** | **87%** |
| Radar in Storm, its errors | 9.22 m | 3.01 m | 0.50 | 85% |
| **Radar in Storm, with the density** | **9.23 m** | 3.02 m | **0.38** | **85%** |

- **Level with the formula.** Against the vehicles, the console's radar mode scores 9.15 m against the formula's
  9.13 m; the paired bootstrap's 95% interval for the difference is −0.02 to +0.07 m, so it is a draw. The
  radar's sharper detections put 87% of them on the right track, against 80%. GOSPA here is mostly the vehicles
  in a tower's view but too far off to be detected, which no tracker can help.
- **The false-alarm density came after the first scoring.** The first test run showed the radar making three
  times the formula's false tracks (0.66 a minute against 0.20). Its false alarms fall evenly in range, one
  chance per range bin, not evenly over the area as the tracker assumed, so per square metre they crowd in near
  the tower. The opt-in setting (`fa_span` 23.2 m, the span the radar's false alarms are measured to cover, and
  `fa_near` 1.5 m) tells the tracker's score that density. It was checked on the validation missions (0.67 false
  tracks a minute down to 0.39) before it went back to the test ones, but the test missions had already shown
  the problem, so its row is not as clean a hold-out as the others. It costs 0.007–0.028 m of GOSPA against the
  vehicles and saves 0.13–0.28 false tracks a minute (paired bootstrap, 95%); it stays on whenever the tracker
  runs on radar detections.
- **What builds the false tracks that are left.** Of the 59 on the test missions, 24 are false alarms alone and
  35 mix false alarms with a vehicle's detections; 27 of those are within 2 m of a vehicle, a vehicle's track
  split in two by a false alarm beside it. No look gave two detections from one vehicle (0 of 3,025 looks that
  detected one), so the splits are the tracker's, not double detections.
- **Storm.** Rescored after the rain was changed to a Gaussian spectrum. Against the vehicles Storm is worse
  than Calm by 0.05 to 0.12 m (95%), which is real: the rain costs detections. It looks better in the oracle
  column only because Storm's oracle, built from fewer detections, holds fewer tracks and is an easier target.

**Speed** (`python main.py radar bench`, on an Apple M3 Pro). A look of one tower, all four panels: the NumPy
reference takes 7.2 ms; the C++ core 0.70 ms in Calm and 1.13 ms in Storm on one core (the Gaussian draws are
most of it), or 8,000 and 5,150 looks a second on 11 cores; the WebAssembly build 1.5 and 2.3 ms under Node,
with the maps kept, and about 2.4 and 3.3 ms in the console's worker in Chromium. Four towers look once a second
each, so at 10× the console asks for 40 looks a second. On a slow machine the worker can fall behind; then the
mission waits for it (the status reads **Radar…**). No look is ever dropped, skipped or taken out of order, so a
slow computer gets the same radar, more slowly.

**In the page.** `robotnav/radar.js` runs the C++ core's WebAssembly build in a Web Worker: each look's movers,
where they are and how fast they go at the look's time, go out with a key from the mission's seed, and the
detections come back in turn to the tracker. If the worker fails, the looks still out run on the page's own
thread; without WebAssembly the switch stays on the formula. The planners still plan on the formula's hazard.

**Same everywhere.** Every sin, cos, log, exp and atan in the radar is built from + − × ÷ and √, which IEEE 754
rounds the same on every machine, and the random numbers come from SplitMix64 keyed by look. So the Python
reference, the C++ core and its WebAssembly build give the same echoes, maps and detections to the last bit:
`cpp/tests/radar.digest` holds 48 looks (four from each tower of the three maps, two of them in Storm), and all
three reproduce it byte for byte.

**What it doesn't do yet, or claim:**

- **Rain with a narrow spread of speeds.** The computed spread (3.14 m/s) gives the noise's own false-alarm
  rate, but at 1 m/s the rain piles into a few speed bins and the radar makes 0.46 false alarms a look (0.98 at
  0.85 m/s). That is cell-averaging CFAR's known weakness at the edges of clutter: the cells at a clutter band's
  edge get their threshold from training cells that are half noise. A clutter map (each cell's background learned
  over many looks) or an ordered-statistic CFAR (the threshold from a ranked training cell, not the mean) are the
  usual fixes; the ordered-statistic one would also ease the target masking above.
- **It isn't a real radar's model.** The parameters are those of a plausible 24 GHz sensor, and the SNR is set to
  match the formula at 10 m, not worked out from a real radar's link budget; nothing is checked against recorded
  data.
- **Simple targets and clutter.** Every mover is a point of 0.1 m² with no rotor or track micro-Doppler; there is
  no multipath, ground bounce or interference; trees don't sway, so the canceller takes their echoes out exactly;
  the rain fills two sectors per panel and its attenuation, which is negligible over 24 m, is left out.
- **The detection is only the radar's.** The planners' risk and the trials still use the formula's hazard, and
  the line of sight past hills and trees is the towers' existing one.

**What's checked** (`tests/test_radar.py`, 17 tests, and the `radar` and `radar_golden` ctest cases). Noise alone
gives false alarms within their interval; detection against range within its intervals of the CFAR theory; a
mover at a known range, speed and bearing found within half a bin; two movers resolved; the zero-speed clutter
taken out and the blind speed where it should be; the same seed giving the same detections; the C++ core against
the NumPy reference and its WebAssembly build against the native one, to the last bit; the tracker running on
radar detections; the card made with the radar that runs, and the settings the page reads from it; the page's markup for the switch, the panel and
the link word; and the page's radar under Node (`tools/radar_check.js`) with a worker made slow on purpose,
whose answers come back late and out of order: every look comes back once, in the order asked, with the mission's
clock held meanwhile, and with the same detections as a worker that answers at once.

## Learning from the planner

The pictures in this section record each stage as it was, so they show Bruce and the drones as they looked then
(with his spikes, and four-rotor drones).

The machine-learning work, in stages. Stage 1 built the data. Stage 2 trained a network to guide A\* and
measured it against the classical planners: it lost to a technique from 2005 (landmarks), which is now part of
the planner. Stage 3 takes the learning where it wins: Bruce learns his own terrain speeds from his driving, and
his routes on ground he has never seen come out 0.09% slower than the quickest instead of 6.9%. Stage 3b goes after
its two weak spots: ground he never drove, and rare steep moves the network didn't fit. Stage 3c lets him choose
his network's size from his own log. Stage 4 takes his map of the ground away, so he has to see it: perception
feeding the planner, with a network that labels his camera's pixels judged against two classical baselines by how
he drives, not only by how many pixels it gets right.
The classical planners stay as they are, exact and checked bit for bit; anything learned sits beside them and is
judged against them.

In the [live demo](https://henrykim-cs.github.io/brubus/#desert/p19/ai), **◆ AI** shows what he learned on any trip,
and the tour stops on the grassland to show it:

![The tour's AI stop on the grassland, path P15: the camera rises over the map while Bruce plans the trip three ways, with the terrain speeds he learned (blue), with his built-in model (amber) and with the true speeds he can't see (dashed, the quickest there is); then the drone camera follows him on his learned route and the caption gives the numbers: his built-in model expected 2:12 and its route really takes 2:50, his learned route takes 2:38, 0.2% off the quickest, and over 720 test trips learning cut the average from 6.9% slower than the quickest to 0.06%](docs/ai.gif)

### Stage 1: the data

**The data.** `python main.py dataset build` makes 450 new maps (150 per theme, seeds 1000 to 1149, from the
same generator as the viewer's maps) and labels each with the exact drive time from every cell to 8 goals
picked at random on it: Dijkstra run backwards from each goal, in the C++ core, about 10 seconds in all. That
is 26.4 million labelled (cell, goal) pairs and 121 MB, kept out of git and rebuilt from the seeds.

- **Split by map, never by cell.** A map's seed decides its split (80% train, 10% validation, 10% test), so a
  model is always tested on terrain it has never seen; it can also be trained on two themes and tested on the
  third. The viewer's three maps are never in the data, so they stay a fair showcase.
- **Exact labels, checked.** The C++ fields equal the Python reference's bit for bit (in the tests), and
  `python main.py dataset check` verifies every file's checksum and re-derives fields from the stored maps with
  the Python reference, which must match the stored labels exactly. Building again gives byte-identical data on
  the same machine. (On another machine, NumPy's math library may round the generated heights differently in
  the last bit; the labels are still exact for whatever maps it builds.)

**The baseline.** `python main.py dataset baseline` plans 1,440 trips on the 45 test maps (4 random starts
per goal, each at least 20 s away) and counts the cells each search takes off its frontier:

| Planner and estimate | Cells searched (mean) | Routes |
|---|---:|---|
| Dijkstra (no estimate) | 3,792 | quickest |
| A\* with the straight-line estimate (today's) | 1,329 | quickest |
| A\* with the climb-aware estimate (adds the least time the climb to the goal takes) | 1,168 | quickest |
| Weighted A\* (w = 2) | 214 | 6.6% slower on average |
| A\* with the true time left (a perfect estimate) | 47: the route itself | quickest |

Today's estimate is on average 67% of the true time, so A\* searches 24 times as many cells as the route it
finds. The best hand-made estimate that is never too high, the climb-aware one, only gets to 71% and saves
12%. Weighted A\* searches far less by trusting its estimate more, but its routes come out 6.6% slower on
average. A perfect estimate would search only the route. That gap is what a learned estimate aims at:
searching close to the route's own cells, with routes kept within a stated bound of the quickest.

![One test map (grassland-1009): on the left, the label, the true drive time from every cell to the goal, shaped by the hills and the slow ground; in the middle, today's estimate, the straight-line distance, in rings that ignore them; on the right, the 5,734 cells A* searched for a 101-cell route, against the 101 a perfect estimate would search](docs/learn-labels.png)

One of the longer trips on a test map; across all the test trips A\* searched 24 times the route, on average.
The code is in `robotnav/learn/` (the labels and A\* with a table of estimates in Python, the data set, the
baseline) and `cpp/src/fields.cpp`; `tests/test_learn.py` holds it all to account; `tools/learn_figure.py`
draws the picture.

### Stage 2: a learned estimate for A\*, against the classical ones

**The network.** A small network (16 inputs, two layers of 64, ReLU) reads 16 numbers about a cell and its
goal: the straight-line and climb-aware estimates, the drive time, obstacles, water and cliffs along the straight
line between them, and how boxed-in the cell and the goal are. It predicts how much longer than the climb-aware
estimate the drive really is. It was trained with PyTorch on 2.9 million examples from the 360 training maps (40
epochs, about 2 minutes on two CPU cores), with an overestimate costing four times as much as an underestimate in
the loss, because an estimate that is too high is what can cost A\* the quickest route. The weights are in
`robotnav/assets/heuristic.txt`, with a model card (`heuristic.card.json`). The C++ core and NumPy run it with
only +, -, x, / and max in a fixed order, so the two agree to the last bit and search the same cells; PyTorch is
needed only to train it again (`python main.py learn train`).

**As an estimate, it works.** Over every cell of the test maps at least 10 s from its goal (2.6 million cells):

| Estimate of the time left | On average | Off by | Too high on |
|---|---:|---:|---:|
| Straight-line distance (A\*'s own) | 67% of the truth | 33% | no cell |
| Climb-aware | 72% | 28% | no cell |
| The network | 94% | 9.0% | 23% of cells |
| 8 landmarks (below) | 94% | 5.8% | no cell |

It also generalises to terrain it has never seen: trained without a single island map, it is 10.0% off on the
island test maps, against 8.9% when islands are part of its training.

**Inside A\*, it doesn't pay.** `python main.py learn eval` plans the same 1,440 test trips with every planner,
in the C++ core:

| Planner | Cells searched | Routes longer than the quickest (mean, worst) | Found the quickest | Search |
|---|---:|---:|---:|---:|
| Dijkstra | 3,792 | none | every trip | 0.90 ms |
| A\* with the straight-line estimate | 1,329 | none | every trip | 0.38 ms |
| A\* with the climb-aware estimate | 1,168 | none | every trip | 0.34 ms |
| Weighted A\* (climb-aware x 1.25) | 681 | 1.1%, 10% | 15% | 0.21 ms |
| Weighted A\* (climb-aware x 1.5) | 410 | 3.1%, 17% | 7% | 0.12 ms |
| A\* with the network | 1,193 | 1.5%, 23% | 30% | 1.96 ms |
| A\* with the network, capped at 1.1 x climb-aware | 1,172 | 0.1%, 3.7% | 69% | 3.17 ms |
| **A\* with 8 landmarks** | **278** | none | every trip | 0.14 ms, + 26 ms once per map |
| A\* with the true time (perfect) | 47 | none | every trip | 0.02 ms |

![Every planner as a point: cells searched (log scale) against how much longer its routes are than the quickest. A* with landmarks sits at 278 cells with the quickest routes, well left of A* (1,329) and of the network (1,193 cells, 1.5% longer); Weighted A* trades longer routes for fewer cells](docs/learn-benchmark.png)

The network searches about as many cells as the climb-aware estimate, and its routes come out 1.5% longer on
average (23% in the worst case); simply inflating the climb-aware estimate (Weighted A\*) does better on both
counts. The reason is what A\* needs from an estimate: never too high, or it can miss the quickest route, and
consistent (changing between neighbouring cells by no more than the move between them), or it searches cells
over again. A network trained cell by cell promises neither: it is too high on a quarter of the cells, and its
errors jump from cell to cell. Capping it at 1.1 times the climb-aware estimate proves routes at most 10% longer
(measured: 0.1%), but the climb-aware estimate is so low that the cap takes the gain away. Also tried, in
experiments not kept in the code: a coarse-grid feature (about 6% off), a U-Net over the whole map (no better in
a short run), and the network correcting the landmark bound (it made A\* search more cells, not fewer).

**Landmarks win, and are now part of the planner.** A\* with landmarks (ALT, Goldberg and Harrelson, 2005)
picks 8 cells spread over the map and works out, once per map, the quickest times to and from each of them (16
Dijkstra searches, 26 ms in the C++ core). The triangle inequality then gives, for any cell and goal, a lower
bound that is never too high and is consistent: 94% of the true time on average. A\* searches 278 cells instead
of 1,329, 4.8 times fewer, and still finds the quickest route on every trip. It is in `robotnav/landmarks.py` and
the C++ core; `python main.py route --map desert --preset 19 --landmarks` adds it to the race.

**What this says.** On a map that is fully known and doesn't change, a little precomputation beats a learned
guess, and a learned guess has to be both accurate and smooth before A\* can use it. Learning earns its place
where the costs aren't known in advance. That is stage 3: Bruce learns how fast he can really drive on each kind
of ground from his own driving logs, and plans with what he learned.

### Stage 3: Bruce learns his own terrain speeds

Every planner here trusts one drive-time model: the 3-D distance, times a slowdown for the kind of ground, times
(1 + 3 x the uphill grade). On real ground that model is a guess, and a robot finds out how wrong it is by
driving. So stage 3 gives the simulator a **hidden true world** whose speeds differ from Bruce's model the way
real ground does, and Bruce has to learn them from his own driving:

- Every kind of ground has its own true slowdown: tall grass is quicker than he thinks; soft sand, rocky ground
  and jungle are slower.
- Climbing costs more on loose ground: a 10% climb adds 60% to the time on soft sand and 50% on the island's
  beach sand, against 25% on grass (his model says 30% everywhere).
- Descents steeper than 25% need braking.
- Driving across a slope slows him (x (1 + 1.5 x side slope²)), and so does rough, bumpy ground (x (1 +
  roughness in metres)).

These numbers are made up for this study. What is real is the problem: learn a cost model you can't see from noisy
logs of your own driving, then plan with it.

**How he learns.** Bruce drives trips between random points of the 360 training maps (stage 1's data set). Each
trip is planned with what he believes at the time: his built-in model for the first 10, then his latest network.
For every move, his log records what he could sense (the kind of ground, from his camera; the grade, side slope
and roughness, from his height map) and how long the move took, with about 8% noise. After 10, 30, 100 and 300
trips, a small network (14 inputs, two layers of 32, ReLU) is trained with PyTorch on every move logged so far, a
few seconds on a CPU each time. It predicts seconds per metre, never less than 1, so the straight-line estimate
stays a lower bound and A\* still finds the quickest route by what Bruce believes. The planner itself doesn't
change: it plans on a table of move times (`astar_costs` in the C++ core, equal to the Python reference bit for
bit).

**The score.** 720 trips on the 45 test maps, which Bruce never drove (2 starts per goal, each at least 20 s
from it): every trip planned with what he believes, then driven in the true world, against the quickest route
the true world allows (`python main.py speeds eval`):

| Planned with | Moves logged | Slower than the quickest: mean | Median | Worst | Within 1% of it |
|---|---:|---:|---:|---:|---:|
| His built-in model | none | 6.87% | 3.75% | 76% | 17% |
| What he learned in 10 trips | 418 | 2.22% | 1.21% | 40% | 42% |
| ... in 30 trips | 1,529 | 0.51% | 0.21% | 5.5% | 84% |
| ... in 100 trips | 5,047 | 0.17% | 0.05% | 5.0% | 97% |
| **... in 300 trips** (about 19 km) | 16,130 | **0.09%** | 0.01% | 13.7% | **99%** |
| The true speeds (not knowable) | | 0 | 0 | 0 | 100% |

It holds on every theme: after 300 trips, grassland 8.0% to 0.04%, desert 7.2% to 0.17% and island 5.4% to 0.07%.

**What he learned**, read off the network: the time per metre on flat, smooth ground, and what a climb adds, as a
multiple of the flat time per unit of grade (3.0: a 10% climb takes 30% longer):

| Ground | Moves driven (climbs over 10%) | Flat ground, s per m: built-in, true, learned | Climbing: built-in, true, learned |
|---|---:|---|---|
| Grass | 8,617 (2,688) | 1.00, 1.00, **1.00** | 3.0, 2.5, **2.5** |
| Tall grass | 892 (229) | 1.80, 1.40, **1.43** | 3.0, 3.0, **2.7** |
| Firm sand | 4,348 (657) | 1.00, 1.15, **1.15** | 3.0, 4.0, **3.8** |
| Soft sand | 386 (110) | 2.40, 2.90, **2.93** | 3.0, 6.0, **6.0** |
| Rocky ground | 945 (219) | 1.30, 1.70, **1.66** | 3.0, 3.0, **3.0** |
| Oasis grass | 390 (75) | 1.00, 1.05, **1.06** | 3.0, 2.5, **2.3** |
| Sand (beach) | 20 (3) | 1.60, 1.90, **1.96** | 3.0, 5.0, **2.8** |
| Jungle | 532 (150) | 2.00, 2.60, **2.55** | 3.0, 3.5, **3.2** |

He learned what he drove. The island's beach sand is rare and his routes stay off it: 20 moves in 300 trips, 3
of them climbs, so he still thinks climbing it costs about half what it does. That costs him little, because he
rarely meets it, but nothing tells him he is wrong: the limit of learning from your own logs.

**The worst trip, and what didn't fix it.** After 300 trips the worst test trip is 13.7% slow, worse than after
100 (5.0%). It turns on a single move: a 56% climb up soft sand across a steep side slope, 36 seconds in the true
world for 1.6 metres. Bruce had driven only 16 soft-sand climbs steeper than 45%; the network puts this one at
17.5 s per metre against a true 21.9, and takes it. An ensemble of five networks, planning with their mean plus
their spread to keep off moves Bruce is unsure of, didn't help (0.07% on average, the same 13.7% worst): all five
learned from the same few climbs and agree on the same wrong time. Stage 3b found out why, and fixed it.

**What this says.** Where the costs are known, search beats learning (stage 2). Where they aren't, learning from
experience is what makes the search right: 300 trips of logs cut the time lost to a wrong model from 6.9% to
0.09% on ground Bruce had never seen, and the planner is the same exact A\*. Learning changes what it believes
about the ground, not how it searches. The code is in `robotnav/learn/speeds.py` (the true world, the logs, the
network and the study) and `cpp/src/fields.cpp` (planning on a table of move times); stage 3's network is
`robotnav/assets/speeds-stage3.txt`. `tests/test_speeds.py` holds the committed networks to these results without
PyTorch; `python main.py speeds learn` repeats the whole study, stages 3b and 3c with it (about 25 minutes on two
CPU cores, and on the same machine the same networks, bit for bit).

### Stage 3b: exploring, and a better fit

Stage 3 left two weak spots. Bruce drove the island's beach sand 20 times in 300 trips, so he couldn't know how
hard it is to climb. And his worst trips turned on rare, steep soft-sand climbs across steeper side slopes, which
he guessed 20 to 40% too quick. Looked at closely, they are different problems: one is missing data, the other a
poor fit.

**Exploring.** Bruce keeps a tally of the moves he has logged, by sort: the kind of ground, 7 bands of grade, 4 of
side slope and 3 of roughness, 672 sorts in all. A sort he has driven n times has a novelty of 1/√(1 + n), the
count-based bonus of UCB-style exploration. He explores in two ways:

- **Cheap detours.** On each mission he also plans a hopeful route, on which each move's time above its bare
  length is cut in proportion to its novelty: a sort he has never driven looks as quick as the best ground
  (optimism in the face of uncertainty). He drives it only if he believes it costs at most 10% more than the
  quickest route; otherwise he halves the pull and plans again, three times at most.
- **Scouting trips.** One trip in ten, instead of the mission, he drives to the patch of ground he is least sure
  of (the 7 x 7 cells holding the most novelty), on the hopeful route.

**A better fit.** Stage 3's network guessed even the steepest climbs across steep slopes *in its own log* about
10% too quick: it was too small, or trained too briefly, to fit moves that rare. A bigger one (two layers of 64 and
6,000 training steps, instead of 32 and 3,000; still seconds on a CPU) fits them.

**Both fixes, measured apart.** Four careers drive the same 300 missions (the same maps, starts and goals in the
same order). Every choice here (the detour budget, how to scout, the network's size) was made on the 45
validation maps, and the test maps were scored once, on the 720 trips of stage 3:

| After 300 trips | Sorts of move driven | Beach sand driven (climbs) | Beach sand learned: flat, climbing (true 1.90, 5.0) | Slower than the quickest: mean | Worst trip | Within 1% |
|---|---:|---:|---:|---:|---:|---:|
| Stage 3: drives his missions, small network | 393 | 20 (3) | 1.96, 2.8 | 0.09% | 13.7% | 99% |
| Drives his missions, bigger network | 397 | 17 (2) | 2.24, 3.5 | 0.06% | 2.0% | 100% |
| Explores, small network | 541 | 56 (12) | 1.75, 4.2 | 0.08% | 2.2% | 99% |
| **Stage 3b: explores, bigger network** | 534 | 46 (11) | **1.89, 4.0** | **0.06%** | **1.2%** | **100%** |

- **Exploring is what teaches him the beach.** He drove more than twice the beach sand, and nearly four times the
  sand climbs, and his sand estimates moved toward the truth: flat ground now right, climbing 4.0 against a true 5.0
  (stage 3: 2.8). Eleven climbs still aren't many, so it is better, not solved.
- **The bigger network is what fixes the worst trip.** On the validation maps it cut the worst trip from 8.6% to
  2.9% without exploring, while exploring with the small network left it at 8.5%. On the test maps
  exploring alone cut it too (2.2%): the worst trip is one trip in 720 and moves around. Together they were best on
  both.
- **A bigger network needs more data.** Stage 3b is behind stage 3 until about 100 trips and ahead by 300 (the
  chart in stage 3c), and with as little beach sand as stage 3 drove, the bigger network got even flat sand 18% wrong.
  Exploring gives it the data it needs.
- **What exploring costs.** The 30 scouting trips took 13% of his driving time, and detours made his missions 1.8%
  longer in the true world. That is paid once, while he learns: on his missions afterwards he plans with what he
  learned, without exploring.

After 300 trips, per theme: grassland 0.06% (worst 0.6%), desert 0.08% (worst 1.2%), island 0.04% (worst 0.6%).

**Tried, and not kept** (on the validation maps): cheap detours alone, which reached more sorts of move (470 of 672)
but no more beach sand (the beach lies away from his missions) and gave a worse worst trip (18%); scouting the
nearest patch nearly as unfamiliar as the least familiar one, which cost half as much (6% of his driving) and
taught less; and planning with caution, a surcharge on moves of sorts he has rarely driven, which made the average
trip 2.5 to 17 times worse for little or no gain on the worst.

**What this says.** Two failures that looked alike needed different fixes: ground he never drives can only be
learned by going there, and rare moves he has driven still need a model able to fit them. Telling them apart took
looking at the failures (the network was wrong even on its own log), not more tuning. The price was a slow start,
which stage 3c removes.

### Stage 3c: Bruce chooses his network's size

The bigger network finishes better but starts worse: with little data it overfits. So Bruce now chooses for
himself, from his own log, as a robot in the field would have to: no true speeds, no test maps. One trip in every
five, picked at random, is held out. At each checkpoint he trains both sizes on the rest of his log, keeps the one
whose guesses of the held-out moves' times are nearer (by the error he trains on), and trains it again on the whole
log:

| After | Held-out trips (moves) | Held-out error: small, bigger | He chose |
|---|---:|---:|---|
| 10 trips | 2 (74) | 0.0155, 0.0205 | small |
| 30 trips | 6 (239) | 0.0081, 0.0126 | small |
| 100 trips | 20 (980) | 0.0077, 0.0078 | small |
| 300 trips | 60 (2,803) | 0.0071, 0.0069 | bigger |

The errors close in on about 0.0065, the floor his 8% sensor noise sets: no network can guess a noisy log nearer.
Keeping the small network until 100 trips, he drove the very same trips as the exploring small-network career, so
the quick start is the small network's to the last digit. On the 720 test trips, exploring every time:

| Network | 10 trips | 30 trips | 100 trips | 300 trips | Worst trip, at 300 |
|---|---:|---:|---:|---:|---:|
| Small | 1.83% | 0.43% | 0.10% | 0.08% | 2.2% |
| Bigger (stage 3b) | 3.68% | 1.14% | 0.20% | 0.06% | 1.2% |
| **Chosen from his log (stage 3c)** | **1.83%** | **0.43%** | **0.10%** | **0.06%** | 2.0% |

![Three panels, by trips driven (0, 10, 30, 100, 300), for stage 3 (dashed grey), stage 3b (dotted amber) and stage 3c (blue). Mean slower than the quickest, log scale: all start at 6.9% with the built-in model; stage 3b is behind until 100 trips; stage 3c is lowest or level at every count and ends at 0.06% against stage 3's 0.09%. Worst trip, log scale: stage 3 ends at 13.7%, stage 3b at 1.2%, stage 3c at 2.0%. Trips within 1% of the quickest: stage 3c leads at 10 and 30 trips; all reach 99 to 100% by 300 trips](docs/learn-speeds.png)

Early on he loses half as much time as stage 3b (1.8% against 3.7% after 10 trips), and at 300 trips the same on
average (0.06%). His worst trip is 2.0% against stage 3b's 1.2% here, and was 0.9% against 1.1% on the validation maps,
where this was decided: one trip in 720 moves around. Per theme after 300 trips: grassland 0.04% (worst 0.5%),
desert 0.07% (worst 2.0%), island 0.06% (worst 1.7%).

Two costs. Each checkpoint now trains three networks (two on the log less the held-out slice, one on all of it),
still under a minute on a CPU. And beach sand stays thin, 56 moves and 12 climbs: this network thinks flat sand is
6% slower than it is, and puts climbing it at 3.5 times the flat time per unit of grade against a true 5.0 (stage
3b's network: 1.89 s per metre and 4.0, stage 3's: 1.96 and 2.8). With a dozen climbs, the estimate moves from one network to the next.

**What this says.** Holding out part of your own data to choose a model is the oldest check in machine learning,
and it carries over to a robot learning on the job: Bruce matches the network to how much he has driven, with
nothing to go on but his own log. His network is now stage 3c's (`robotnav/assets/speeds.txt`, with a card holding
all five careers, and `speeds-10-trips.txt`, `-30-` and `-100-` for the way there); `python main.py speeds eval`
scores it against stage 3's. To watch him plan with it, press **◆ AI** in the [live demo](https://henrykim-cs.github.io/brubus/#desert/p19/ai).

### Stage 4: Bruce learns to see the ground

Until now Bruce has known his whole map. A real robot can have the heights before it sets out (satellite elevation
data), but not what the ground is made of: firm sand or soft, grass or tall grass. That it has to see for itself, and
it decides how fast it can go. So stage 4 takes the kinds of ground away. Bruce knows the heights, his short-range
sensor finds obstacles within 5 m as before, and a forward camera shows him the ground. A model labels every pixel,
what it sees goes onto his map, and D\* Lite plans again at every step.

**The camera.** 128 × 64 pixels, 90° wide, 1.2 m up and tilted 10° down, rendered in NumPy by marching each ray over
the height field (`robotnav/learn/camera.py`): steps that grow with distance and the crossing interpolated, checked
against a march in 4 mm steps; trees as cylinders, rocks as domes, water flat at its level. The colours are the
viewer's, with a texture for each kind of ground that fades with distance and a slight tint per cell, under a random
light: sun direction and height, haze, exposure, white balance and sensor noise. Every pixel's label is exact, since
the renderer knows what each ray meets. Each pixel also carries how far away the bare ground along its ray is, which
Bruce can work out from the elevation data before he sees anything. It's a simple camera (no cast shadows, motion
blur, mud or dust), so the numbers below measure the method, not a real sensor.

**The data.** `python main.py vision build` renders 12,960 frames from stage 1's maps, split the same way, by map
(11,520 frames from the 360 training maps, 720 each from the 45 validation and 45 test maps), from random places on
open ground, looking any way: 291 MB in 6 minutes, kept out of git like stage 1's data. `python main.py vision
check` verifies every file's checksum and the split against stage 1's, and renders six maps' frames again, which must
match bit for bit.

**Three ways to label a pixel.** Twelve classes: the eight kinds of ground, rock, tree, water and sky. Every model
knows what sort of country Bruce is in (on the grassland a pixel is grass, tall grass, a rock, a tree or sky), and
what the elevation data says about each pixel's ray (one that meets bare ground can't show sky).

- **Colour only**: a Gaussian over red, green and blue for each class, and Bayes' rule.
- **Classic machine learning**: logistic regression on 11 hand-made features per pixel: its colour, the mean and
  spread of the colours round it, how much edge there is round it (texture), and its distance.
- **A network**: a small U-Net (61,564 weights) that reads the picture and the distances and labels every 2 × 2
  pixels, trained with PyTorch on a CPU in 16 minutes (16 epochs, chosen over 8 on the validation frames). Bruce
  runs it in NumPy, about 0.1 s a frame, with its sums in one fixed order, so the tests check its output to the last
  bit.

On the 720 test frames (maps none of them trained on), how often each labels a pixel right: over all pixels, over
the ground (the right kind of ground), and on the ground by how far away it is:

| | All pixels | Ground | 0–5 m | 5–10 m | 10–20 m | 20–40 m | Over 40 m | Calibration error |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Colour only | 88.4% | 83.6% | 85.7% | 85.0% | 78.5% | 56.7% | 32.3% | 0.026 |
| Classic ML | 92.3% | 90.6% | 93.9% | 90.0% | 80.9% | 66.2% | 45.7% | 0.046 |
| **Network** | **95.2%** | **94.3%** | **96.5%** | **94.1%** | **88.7%** | **74.7%** | **56.6%** | **0.004** |

On the ground the network gets 5.7% of pixels wrong, against 9.4% for the classic model and 16.4% for colour
alone. The hard part is telling apart kinds that look alike: tall grass from grass (it takes 13% of the tall grass
for grass; colour alone, 35%) and soft sand from firm (5%; colour alone, 17%). Far away, a pixel covers a lot of ground
and all three fall off. The network is also calibrated, which the map needs since it adds up probabilities: when it
says 80% sure, it is right about 80% of the time (calibration error 0.004, against 0.026 and 0.046). Where it does
worse is the rarest ground: oasis grass and beach sand, each about half a percent of the training pixels, which
colour alone gets right more often (97% and 100% against 80% and 94%).

**From pixels to his map.** Each pixel a model thinks is ground goes on the cell the elevation data says it shows.
Each frame gives every cell it sees the average, over its pixels, of how likely each kind of ground is, and the
frames add up into a belief for each cell, starting from how common each kind is in the training frames. A move's
time uses the slowdown that belief expects. Ground he drives over he knows. A belief can make a move quicker as well
as slower (soft sand seen from afar may turn out firm up close), which D\* Lite handles.

**Ground comes in fields.** The first validation drives found a trap. Ground he hadn't seen was priced at the
average, so seeing tall grass ahead, he turned towards ground he hadn't seen, found more of the same field there, and
turned again: on one validation trip, with perfect labels, he drove over 36 cells of tall grass against the quickest
route's 15, and took 36% longer than the quickest, more than driving blind (28%). Cells taken one by one forget that
ground comes in fields. So ground he hasn't seen near ground he has seen or driven over is priced by the beliefs
round it (the prior counting as one cell). With perfect labels that halved his loss (4.3% to 2.0% on the 30
validation trips, worst 36% to 6%). With colour alone it made things worse (4.8% to 5.4%): spreading a belief
spreads its mistakes. So how far to spread is chosen for each model, with the rest of its settings, on the validation
drives:

| Bruce... | Pixels he uses | Unseen ground priced by the ground within |
|---|---|---|
| with no camera | | 3 cells |
| with colour only | all | (not spread) |
| with classic ML | within 20 m | 6 cells |
| with the network | within 20 m | 6 cells |
| with perfect labels | all | 10 cells |

In all of them a cell's time is the slowdown its belief expects; taking the likeliest kind's did worse in each
model's chosen settings.

**The drives.** Two trips on each of the 45 test maps, 40 to 70 m apart as the crow flies (about 55 steps, one
frame a step), each driven once every way, under the same light, and scored by its true drive time against the
quickest route the whole map allows:

| Bruce... | Mean | Median | Worst | Within 1% | Blind's loss won back |
|---|---:|---:|---:|---:|---:|
| knows the ground (only obstacles to find, within 5 m) | 0.7% | 0.2% | 8.1% | 79% | |
| with no camera (he knows only the ground he drives over) | 11.6% | 8.5% | 43.7% | 19% | |
| with colour only | 5.9% | 2.6% | 37.5% | 31% | 52% |
| with classic ML | 5.4% | 2.7% | 38.2% | 33% | 57% |
| **with the network** | **3.9%** | **1.8%** | **21.7%** | **34%** | **71%** |
| with perfect labels | 2.4% | 0.9% | 17.1% | 52% | 85% |

Seeing pays: from 11.6% slower than the quickest with no camera to 3.9% with the network, which wins back 71% of
what driving blind loses, against 57% for the classic model and 52% for colour alone. Trip by trip it beats the
classic model by 1.5 points (± 0.7, one standard error) and colour alone by 2.1 (± 0.9), and its worst trip is 22%
against their 38%. With perfect labels he would win back 85%; the rest is what one frame a step, looking only the
way he is about to go, never shows him.

By theme it follows the labels. On the grassland, where the network tells tall grass from grass far better (92.5% of
the ground right, against 86% and 77%), it drives 4.1% against 6.0% and 7.0%; colour alone is no better there than
no camera (6.9%). On the island, 2.8% against 5.3% and 5.9%. In the desert all three drive alike (4.7% to 4.8%,
against 2.4% with perfect labels), though they get 93%, 90% and 84% of its ground right: better pixels didn't turn
into better drives there. On the 30 validation trips the classic model had even looked a little better than the
network (3.7% against 4.2%); the 90 test trips, three times as many, are the sterner judge.

![Top: a test frame of median difficulty from island-1059, never trained on: the camera's picture (a bay, a sandy shore, grass and jungle slopes, palms), the renderer's exact labels, and the network's, right on 93% of the ground. Bottom left: the right kind of ground by distance for the network (blue, 96.5% within 5 m down to 56.6% beyond 40 m), classic ML (amber) and colour only (grey), with a dotted line at 20 m, as far as the learned models' pixels count. Bottom right: how much slower than the quickest route the 90 test trips were: no camera 11.6%, colour only 5.9%, classic ML 5.4%, network 3.9%, perfect labels 2.4%, knowing the ground 0.7%](docs/learn-vision.png)

**What this says.** A better eye makes a better driver, but not point for point, and only once the map makes good
use of what it sees. The network's labels are 40% fewer wrong than the classic model's and its drives lose 28% less
time, yet in the desert the same gain in labels bought nothing. And what made seeing pay was as much the map as the
model: priced cell by cell, ground he hadn't seen kept luring him into fields whose edge he had just seen, and with
perfect labels he sometimes did worse than blind. It is stage 2's lesson from the other side: a learned part is worth
what it changes in the planner's decisions, so it is scored by the drives, not only by the pixels.

The code is in `robotnav/learn/camera.py` (the camera) and `robotnav/learn/vision.py` (the frames, the models, the
map and the drives); the trained models and their card, with every validation run and the test's 540 drives, are
`robotnav/assets/vision.npz` and `vision.card.json`; `tests/test_camera.py` and `tests/test_vision.py` check the
geometry, the labels, the belief, the drives, and the committed network to the last bit. `python main.py vision
choose` drives the validation runs again (stage 4's 41, and stage 4c's and 4d's below), and `python main.py vision
eval --sensor-only` this test (about 16 minutes on two cores).

### Stage 4b: what Bruce sees, in the live demo

![The tour's camera stop on the desert, path P19: the drone camera comes down behind Bruce while a panel in the stage board's place shows each frame from his camera, through a 121° lens, looking ahead, right, ahead and left by turns, beside the network's labels for it (firm sand, soft sand, oasis grass, water, palms, sky), with red where it sees obstacles meet the ground; the ground he has seen takes the colour of the kind he believes it is, the rest is dimmed and faintly tinted with what the heights say it likely is, red squares mark the obstacles his camera spotted ahead, his plan is dashed ahead and the mini-map fills in with his map; then the overview and the board give the numbers: with his camera he took 2:27, 1.3% over the quickest, against 2:33 with no camera, and over 90 test trips the camera cut the average from 9.7% slower than the quickest to 3.2%](docs/camera.gif)

Press **◉ Camera** in the [live demo](https://henrykim-cs.github.io/brubus/#desert/p19/camera) and Bruce drives the trip
as in stage 4: he knows the heights, not the ground. A panel shows each frame from his camera beside what the network
makes of it, pixel by pixel. On the ground, a cell takes the colour of the kind he believes it is as soon as he has
seen it (dimmed: not seen yet, and priced by the ground round it; tinted faintly, since stage 4g, with what the
heights say it likely is); the camera's view (90°, or wider since stage 4e) and his sensor's 5 m reach are drawn round
the tank, and his plan (dashed) changes as he sees more. The mini-map shows his whole map filling in.
The stage board races the drive against the same trip with no camera, knowing the ground, and the quickest route
there is. **Classic ML**, **Colour** and **Perfect** read the camera the other ways instead, and **Show the truth**
puts the right labels in the panel and the true ground on the map, to compare. The ▶ Tour stops on the desert to
show it (above), on the same trip as its race, with the panel in the stage board's place.

![The camera mode on the desert's path P19, in the drone view: the panel shows Bruce's camera frame through its 121° lens, looking ahead, an oasis pool ahead with palms round it, beside the network's labels for it (firm sand, oasis grass, water, trees, sky) with red where the pool and the palms meet the ground, 53 obstacles spotted, 1,136 cells of ground seen and 93% of it believed right; on the ground, the cells he has seen are tinted with the kind he believes they are, with his sensor's reach drawn round the tank; the mini-map shows his map filling in along his trail, and the ground he hasn't reached faintly tinted with what the heights say it is; the stage board has the drive at 2:27, 1.3% over the quickest (2:25), against 2:33 with no camera](docs/camera.png)

The browser works all of it out itself, from the same numbers as Python. `robotnav/eyes.js` is a line-for-line port of
the camera, the three models, the map built from what he sees, and D\* Lite, with the sums in the same order (the
network's in NumPy's, so its scores come out to the last bit) and even NumPy's random numbers for the camera's sensor
noise: `robotnav/learn/rng.py` writes out what `np.random.default_rng` does (SeedSequence, PCG64, and the ziggurat
method for normal draws), and the page follows it. So the page's frames are the ones Python renders, byte for byte,
and a drive in the page is the drive Python makes, step for step. `tests/test_vision.py` runs `tools/eyes_check.js`
under Node and holds it to Python: the frames byte for byte, the network's scores to the card's checksum, the other
models' within 10⁻⁹ with the same label for every pixel, and a drive step for step, every way of seeing. On seven
trips across the three maps, each driven all six ways, every route, frame count and amount of search matched.

A drive is worked out while you watch: the camera, the model and D\* Lite run in a background thread (a Web Worker),
a step at a time, about 0.17 s a step with the network on the test machine (0.12 s of it the network, 0.05 s the
camera). The tank drives each step once it is worked out, and playback is slower in this mode so the frames can be
read; **Restart** replays the same drive. On the board a drive's ms is its thinking (D\* Lite and his map), not the
camera or the models. The camera mode adds 0.45 MB to the page, most of it the network's 61,564 weights as
committed (32-bit floats).

### Stage 4c: obstacles from the camera

![The tour's camera stop on the desert's path P19 in stage 4c, his camera looking ahead, 19 seconds into the drive: red squares on the ground mark the obstacles Bruce's camera has spotted, at the feet of two cacti ahead, beyond the ring of his 5 m sensor, and along the edge of the oasis pool by the palms on his left; in the panel, his camera frame beside the network's labels, with a red line where the palms and the pool meet the ground, and 19 obstacles spotted so far; the tour's caption says that the trees and rocks his camera spots go on his map as obstacles well before his 5 m sensor reaches them](docs/camera-obstacles.png)

In stage 4 Bruce saw the ground but found obstacles only with his 5 m sensor, though trees and rocks show up in his
frames 20 or 40 m off: he could see a stand of palms coming and still plan into it. Now his camera finds obstacles
too.

**Where an obstacle stands.** A pixel gives a direction, not a distance, and a tree stands up off the ground, so the
elevation data can't say how far away it is. Its foot it can: where a pixel the model takes for a tree, a rock or
water sits right on one it takes for ground, the obstacle meets the ground there, between the two pixels'
bare-ground points (the lower pixel's in front of the foot, the upper one's behind it, where its ray would have come
down had the tree not been there). Three things the validation frames showed. Far apart, those two points are more
likely a crest with something beyond it than a foot, so only feet pinned within 1.5 m count. A foot is the obstacle's near
face, so its cell is taken half a metre further on. And the pixel columns at an obstacle's sides put a foot or two
on the cells beside it, so a cell needs 3 feet from one frame. On 240 validation frames (16 from each of 15 maps),
within 20 m:

| | Marks on an obstacle | Within a cell of one | Trees and rocks found, 0–5 m | 5–10 m | 10–15 m | 15–20 m |
|---|---:|---:|---:|---:|---:|---:|
| Perfect labels, any foot | 53% | 85% | 64% | 57% | 41% | 29% |
| Perfect labels, 3 feet a cell | 95% | 100% | 59% | 49% | 29% | 17% |
| Network, any foot | 30% | 72% | 60% | 47% | 26% | 18% |
| **Network, 3 feet a cell** | **59%** | **87%** | **57%** | **37%** | **15%** | **8%** |

Farther off he finds fewer: at 128 × 64 a pixel row covers 0.3 m of ground 5 m away, 1.3 m at 10 m and 5 m at 20 m,
so far feet are seldom pinned down. The network's labels come in 2 × 2 blocks, which blurs its feet, and it takes
some ground for obstacles.

**Marks, not walls.** The obvious use failed. Blocking every cell the camera marked, until his sensor came within
reach and settled it, made the network's drives 26% slower than the quickest on the 30 validation trips, against
4.2% with his sensor alone: on one trip he drove 304 steps instead of 48, round 1,180 marks, three quarters of them
on open ground. Even perfect labels lost time that way (2.9% against 2.0%): a mark beside a tree closes the gap next
to it. Three feet a cell and two frames agreeing made the network's marks good enough to help (3.7%), but a wrong
mark in a gap could still send him the long way round. So a mark makes a cell four times dearer to drive onto
instead of shutting it: he steers round what his camera spotted where that is cheap, and where going round would
cost more, he drives on and lets his sensor settle it at 5 m. A mark doesn't stop him cutting a corner past it
diagonally, as an obstacle there would; pricing that too did no better than blocking (4.4% for the network, against
3.4%), since the camera can't place an obstacle to the cell.

**What it's worth.** First, how much finding obstacles early could win at best: an oracle that blocks every obstacle
the camera truly shows within 20 m takes the drives that know the ground from 1.7% slower than the quickest to 0.2%
on the validation trips, with perfect labels from 2.0% to 1.35%, and with the network from 4.2% to 3.9%. For the
network, most of what is still lost is the ground, not the obstacles. The 23 validation runs (`OBSTACLE_RUNS` in
`robotnav/learn/vision.py`) chose, the same way as stage 4's settings:

| Bruce... | A cell is marked after | A mark | Validation trips: sensor only → camera too |
|---|---|---|---:|
| with perfect labels | 1 frame, 3 feet | makes it 4 times dearer | 2.0% → 1.7% |
| with the network | 1 frame, 3 feet | makes it 4 times dearer | 4.2% → 3.4% |
| with classic ML | 2 frames, 3 feet each | blocks it | 3.7% → 3.5% |
| with colour only | (none: its best try lost, 5.4% against 4.8%) | | 4.8% |

On the 90 test trips, scored once, it helps, but less than the validation trips promised:

| Bruce... | Mean | Median | Worst | Within 1% | Against stage 4, trip by trip |
|---|---:|---:|---:|---:|---|
| with perfect labels | 2.3% | 0.8% | 17.1% | 57% | 0.06 points quicker (± 0.09): better on 17 trips, worse on 11 |
| **with the network** | **3.7%** | **1.6%** | **23.5%** | **36%** | **0.18 points quicker (± 0.11): better on 26, worse on 12** |
| with classic ML | 5.2% | 2.4% | 34.9% | 40% | 0.22 points quicker (± 0.44): better on 30, worse on 20 |
| with colour only | 5.9% | 2.6% | 37.5% | 31% | (no camera obstacles: as in stage 4) |

With the network, Bruce now wins back 73% of what driving blind loses (71% in stage 4). The gain is in the grassland's
stands of trees (4.1% to 3.5%); in the desert and on the island it changes little (4.7% to 4.6%, 2.8% to 2.9%). On
the validation trips the network had gone from 4.2% to 3.4%: the best of 23 runs on 30 trips looks better there than
it is, which is why the test is scored once, after the choice. Two things limit it. The camera finds the obstacles
near him and few far off (8% of the trees and rocks it shows 15–20 m away, with the network), and half of the
network's 66 marks a trip are on cells with nothing there (on the validation frames, two thirds of those were beside
an obstacle). And the oracle above says obstacles are not where the network-eyed drives lose most of their time: the
ground is.

**In the live demo.** The ◉ Camera mode shows it: a red square on his map where his camera spotted an obstacle, lit
until his sensor reaches it, then dark red if something is there, or gone if not; the panel draws the feet on the
model's labels in red and counts what he has spotted, and **Camera spots obstacles** turns it off, to drive the trip
with only his sensor finding obstacles ([#desert/p19/camera/sensoronly](https://henrykim-cs.github.io/brubus/#desert/p19/camera/sensoronly)).
The ▶ Tour's camera stop shows it too. The page's copy follows Python here as well: `tests/test_vision.py` drives
every model with camera obstacles under Node (marks dearer, dearer at the corners too, and blocking) and holds the
route, the marks and the wrong ones to Python's, step for step. `python main.py vision choose` scores the frames,
drives the 23 runs and the oracle again, and `python main.py vision eval --ahead` the test; the card keeps them all
(`obstacles` in `robotnav/assets/vision.card.json`).

### Stage 4d: a turning camera

![The tour's camera stop on the desert's path P19 in stage 4d, a second after stage 4c's picture above, now that his camera turns: the panel says his camera looks 45° left, and its frame shows the oasis pool and the palms beside him, with the network's labels and red where the pool's edge and the palms meet the ground; on his map, red squares along the pool and the palms on his left and at a cactus ahead; 26 obstacles spotted, 994 cells of ground seen and 93% of it believed right, 1.1% over the quickest](docs/camera-turning.png)

His camera used to look along his next move, a 90° wedge. Now it can turn between frames, to any of sixteen headings
(the eight neighbours, as before, and the eight knight's moves between them), and a rule says where. Four rules:
**ahead** (as in stage 4c), **plan** (toward the first cell of his plan a set distance off, 6 to 12 cells), **sweep**
(ahead, right, ahead, left, frame by frame, by 45° or 90°), and **unseen** (wherever the frame would show the most
ground near his plan he hasn't seen yet). The rules work in whole numbers or correctly rounded arithmetic, so the
page's copy picks the same heading as Python every frame.

**Chosen in two rounds.** First a screen of 18 runs on the usual 30 validation trips:

| Reads the camera | Ahead | Plan: 6 / 8 / 10 / 12 cells on | Sweep ±45° | Sweep ±90° | Unseen |
|---|---:|---:|---:|---:|---:|
| Perfect labels | 1.69% | 1.28 / 1.29 / 1.34 / 1.74% | 1.54% | 2.03% | 1.99% |
| Network | 3.44% | 4.67 / 5.21 / 4.45 / –% | 3.11% | – | – |
| Classic ML | 3.53% | – / 4.16 / – / –% | 3.79% | – | – |
| Colour | 4.79% | – / 5.67 / – / –% | 5.35% | – | – |

Looking along the plan seemed a big win with perfect labels, and it hurt every model. The unseen rule (three
settings, 1.99% each) turned one desert trip from 2.9% into 20%, and sweeping 90° hurt. On 30 trips one trip can move
a mean by a point (stage 4c's test showed how far a 30-trip winner can fall), so each model's best rule then met
looking ahead on all 90 validation trips, and the lower mean decided:

| Reads the camera | Looking ahead | Turning | Turning against ahead, trip by trip | Chosen |
|---|---:|---:|---|---|
| Perfect labels | 2.27% | 2.29% (plan, 6 cells) | 0.02 points slower (± 0.23): better on 25 trips, worse on 26 | ahead |
| **Network** | 4.70% | **4.59%** (sweep ±45°) | 0.11 points quicker (± 0.25): better on 44, worse on 27 | **sweep** |
| **Classic ML** | 6.66% | **5.64%** (sweep ±45°) | 1.02 points quicker (± 0.64): better on 38, worse on 40 | **sweep** |
| Colour | 6.42% | 6.61% (sweep ±45°) | 0.19 points slower (± 0.45): better on 33, worse on 35 | ahead |

The plan rule's lead was the 30 trips' doing: 0.41 points quicker on them, 0.23 slower on the other 60. Looking
along the plan sees less ground (1,765 cells a trip with perfect labels, against 1,994 looking ahead): it keeps
looking at the same corridor. Sweeping sees 17% to 21% more, and with the network that pays a little; with classic ML
the gain sits in a few trips (its worst, 58% slower than the quickest looking ahead, is 38% sweeping), and as many
trips got worse as better.

On the 90 test trips, scored once, sweeping is a small gain, and not a sure one:

| Bruce... | His camera | Mean | Median | Worst | Within 1% | Against stage 4c, trip by trip |
|---|---|---:|---:|---:|---:|---|
| with perfect labels | looks ahead | 2.3% | 0.8% | 17.1% | 57% | (as in stage 4c) |
| **with the network** | **sweeps ±45°** | **3.5%** | **1.9%** | **22.7%** | **37%** | **0.20 points quicker (± 0.20): better on 33 trips, worse on 37** |
| with classic ML | sweeps ±45° | 4.8% | 1.8% | 33.2% | 40% | 0.38 points quicker (± 0.53): better on 38, worse on 34 |
| with colour only | looks ahead | 5.9% | 2.6% | 37.5% | 31% | (as in stage 4c) |

With the network, Bruce now wins back 75% of what driving blind loses (73% in stage 4c, 71% in stage 4). But the
gain is one standard error, more trips got slower than quicker, and trip by trip it swings both ways, from 7.7 points
quicker on an island trip to 8.5 slower on a grassland one. By theme it gained in the desert and on the island (4.6%
to 4.0%, 2.9% to 2.3%) and gave back in the grassland what stage 4c had won there (3.5% to 4.2%). Classic ML's mean
fell from 5.2% to 4.8%, out of single trips that moved by up to 24 points either way. Both point the way the 90
validation trips did, and are about as uncertain.

**What this says.** Where the camera looks mattered less than how well he reads what it sees. A sweep shows him 17%
to 21% more ground and won a few tenths of a point. With perfect labels none of the four rules beat looking ahead over
the 90 validation trips, so the 1.6 points that perfect labels still lose to knowing the ground are not, as far as
these rules can tell, about where the camera looks. And this stage nearly took the wrong rule: the plan rule won the
usual 30 trips with perfect labels by four tenths of a point, and the other 60 reversed it. A screen on 30 trips is
for narrowing the field, not for picking the winner.

**In the live demo.** The camera's wedge on the ground turns with it, and so does a camera head on a mast on the
tank's roof; the panel says where it looks (*His camera · 45° right*), and the ▶ Tour's camera stop shows the
network's camera sweeping (above, and stage 4b's GIF). **Camera turns** switches it: on for the network and classic
ML, as chosen, and off for perfect labels and colour, where switching it on shows their finalist rule (since stage
4f, the value rule). Links: [#desert/p19/camera/ahead](https://henrykim-cs.github.io/brubus/#desert/p19/camera/ahead)
keeps the network's camera looking ahead, `/perfect/turning` turns the perfect one. `tests/test_vision.py` holds the
page's copy to Python on drives with every rule, heading for heading. `python main.py vision choose` drives the 18
runs and the 8 finals again (`TURN_RUNS` and `TURN_FINALS` in `robotnav/learn/vision.py`), and
`python main.py vision eval` this test (`--ahead` drives stage 4c's); the card keeps them all (`turning` in
`robotnav/assets/vision.card.json`).

### Stage 4e: a wider lens

![The tour's camera stop on the desert's path P19 again, 22 seconds into the drive, a couple of seconds after stage 4c's and 4d's pictures above, now through a 121° lens: looking ahead, his frame takes in the oasis pool and the palms on his left and the cactus ahead at once, beside the network's labels for it with red where the pool's edge and the palms meet the ground; on his map, red squares along the pool and the palms; 32 obstacles spotted, 1,066 cells of ground seen and 92% of it believed right; on this trip the wider lens took him 1.7% over the quickest, against 1.1% through 90°](docs/camera-wide.png)

His camera's 90° lens shows the way ahead and little beside it, and with perfect labels he still lost 2.3%: stage 4d
turned the camera, this stage widens its lens. The camera is a pinhole, 128 × 64 pixels for 90°. A wider lens here
keeps the pixels the same size (the same focal length) and adds columns to each side: 160 pixels make 103°, 192 make
113°, 224 make 121° and 256 make 127°. So the 90° frame is the middle of the wider one, ray for ray (with no sensor
noise, byte for byte), and the three models read the wider frames as they are, with no new training. They read the new
columns almost as well as the old: through the 121° lens, on 120 validation frames, the network gets 93.0% of the
ground within 20 m right in the side columns, against 93.8% in the middle (classic ML 88.1% against 89.4%, colour
alone 81.9% against 83.2%), and the frame shows 71% more of that ground. Towards the edges a pixel covers less angle
(at 121°, a quarter of one at the centre), as on any wide rectilinear lens, and things look stretched there, but the
models weren't thrown by it. The cost is time: a 224-pixel frame takes nearly twice as long to render and label.

**Chosen as in stage 4d.** A screen of 13 runs on the usual 30 validation trips, on top of each model's stage 4d
settings (the network and classic ML sweeping ±45°):

| Reads the camera | 90° (stage 4d) | 103° | 113° | 121° | 127° | 121°, not sweeping |
|---|---:|---:|---:|---:|---:|---:|
| Perfect labels | 1.69% | 1.52% | 1.53% | 1.52% | 1.52% | – |
| Network | 3.11% | 4.49% | 3.36% | 3.11% | – | 4.58% |
| Classic ML | 3.79% | – | 4.14% | 4.48% | – | 4.24% |
| Colour | 4.79% | – | 4.75% | 5.00% | – | – |

Then each model's best lens met its stage 4d settings on all 90 validation trips, and the lower mean decided:

| Reads the camera | 90° | Wider | Wider against 90°, trip by trip | Chosen |
|---|---:|---:|---|---|
| Perfect labels | 2.27% | 2.25% (103°) | 0.02 points quicker (± 0.09): better on 13 trips, worse on 13 | 103° |
| **Network** | 4.59% | **4.19%** (121°) | 0.40 points quicker (± 0.27): better on 34, worse on 29 | **121°** |
| Classic ML | 5.64% | 6.35% (113°) | 0.71 points slower (± 0.51): better on 32, worse on 39 | 90° |
| Colour | 6.42% | 6.30% (113°) | 0.12 points quicker (± 0.35): better on 29, worse on 41 | 113° |

Three of four went wider, but only the network's win is more than a trip or two. Perfect labels' 0.02 points is one
desert trip 6 points quicker (on the 60 trips outside the screen the wider lens was 0.05 slower), and colour's is one
island trip 24 points quicker, with more trips worse than better. The network's went the other way from stage 4d's plan
rule: on the screen's 30 trips the 121° lens only tied 90° (3.11% both), and on the other 60 it was 0.60 points
quicker (± 0.27). A wider lens sees 8% to 16% more ground a trip.

On the 90 test trips, scored once, the network's lead didn't come back:

| Bruce... | His lens | Mean | Median | Worst | Within 1% | Against stage 4d, trip by trip |
|---|---|---:|---:|---:|---:|---|
| with perfect labels | 103° | 2.1% | 0.7% | 17.1% | 56% | 0.15 points quicker (± 0.16): better on 13 trips, worse on 8 |
| with the network | 121°, sweeping | 3.5% | 1.9% | 20.2% | 37% | 0.02 points slower (± 0.22): better on 35, worse on 31 |
| with classic ML | 90°, sweeping | 4.8% | 1.8% | 33.2% | 40% | (as in stage 4d) |
| with colour only | 113° | 5.6% | 2.7% | 35.4% | 31% | 0.29 points quicker (± 0.42): better on 42, worse on 33 |

With the network the wider lens changed nothing on the whole: quicker in the grassland (4.2% to 3.6%), slower in the
desert and on the island (4.0% to 4.2%, 2.3% to 2.7%). Perfect labels and colour came out a little quicker, each by
less than its standard error, and perfect labels' gain is mostly one island trip, 12 points quicker. Every model saw
more ground a trip through its wider lens (9% to 18% more), and the drives came out within noise of the 90° ones.

**What this says.** More of the ground beside him didn't make quicker drives: the ground that decides his route seems
to be the ground ahead, which the 90° lens already shows. The network's 0.40-point lead over the 90 validation trips
was 1.5 standard errors and the biggest of the four models' finals, and the test, scored once, shows what a lead like
that can turn out to be worth: here, nothing. By this study's rule the wider lenses stay, as the validation trips
chose, but nothing here says they're worth their cost: for the network, nearly twice the work a frame.

**In the live demo.** The network reads the camera through the 121° lens now, perfect labels through 103° and colour
through 113°: the panel's two pictures widen with the lens, the view drawn on the ground opens to its angle, and the
caption names it (*His camera, 121° lens · ahead*). **Camera wide lens** switches it: on where chosen, and for
classic ML switching it on shows its finalist, 113°. Links:
[#desert/p19/camera/narrow](https://henrykim-cs.github.io/brubus/#desert/p19/camera/narrow) keeps the network's 90° lens,
`/classic/wide` widens classic ML's. The page's copy renders the wider frames byte for byte as Python does, and
`tests/test_vision.py` holds the models on a wide frame and drives through every lens to Python's. `python main.py
vision choose` drives the 13 runs and the finals again (`LENS_RUNS` and `LENS_FINALS` in `robotnav/learn/vision.py`),
and `python main.py vision eval` this test (`--narrow` drives stage 4d's); the card keeps them all (`lens` in
`robotnav/assets/vision.card.json`).

### Stage 4f: a camera that looks where a frame could change his plan

![Stage 4f on the desert's path P19 with perfect labels, 20 seconds into the drive: the value rule has turned his camera 27° left, and its frame shows the oasis pool and the palms beside him, the labels marking red where their trunks meet the ground; on the mini-map a pale lozenge runs from him to the finish, the ground he hasn't seen on routes at most 10% slower than his plan, which is where the camera turns; 13 obstacles spotted and 1,725 cells of ground seen; on this trip he came in 0.4% over the quickest](docs/camera-value.png)

With perfect labels he still lost 2.1% on the test trips, and neither turning the camera nor widening its lens won
that back. Stage 4d's rules turned it by a pattern, along his plan, or to unseen ground beside it; this one asks what
a frame could do. A frame is worth taking where the ground it shows could make another route the quicker one: ground
he hasn't seen, on routes nearly as quick as the one he means to drive. So before each frame he finds that ground,
the **band**: every cell on some route from where he is to the finish that takes at most (1 + slack) times his best,
priced by what he believes. The camera turns to the heading whose view (2 to 20 cells out, as wide as his lens) holds
the most cells of the band he hasn't seen or driven over, within ±90° of his move (±45° for the models that sweep),
and looks ahead if there are none.

The band is found exactly, in two searches. An A\* runs from the finish back towards him (its octile estimate is
consistent, so every cell it settles has its true cost to the finish) and carries on past him until its keys pass the
bound, (1 + slack) times his own cost to the finish; then a search out from him, through the cells it settled only,
keeps every cell whose cost from him and cost to the finish add up to no more than the bound. Every cell on his
quickest way to a cell of the band is in the band too, so the second search misses none. `tests/test_vision.py`
holds it against two plain Dijkstras over the whole map, cell for cell, and the page's copy finds the same band as
Python, cell for cell, frame by frame.

**Chosen as before.** A screen of 12 runs on the usual 30 validation trips, on top of each model's stage 4e settings:

| Reads the camera | Stage 4e | Value rule, slack 2% | 5% | 10% | 20% | 5%, at most ±45° |
|---|---:|---:|---:|---:|---:|---:|
| Perfect labels | 1.52% | 1.48% | 1.50% | 1.40% | 1.82% | 1.50% |
| Network | 3.11% | – | 4.57% | 4.77% | – | (as 5%) |
| Classic ML | 3.79% | – | 4.39% | 4.28% | – | – |
| Colour | 4.75% | – | 4.94% | 4.83% | – | – |

The network and classic ML turn at most ±45° in every run, as their sweeps did, so the network's last run was its 5%
again. Only perfect labels' screen favoured the value rule. Each model's best then met its stage 4e settings on all 90
validation trips, and the lower mean decided:

| Reads the camera | Stage 4e | Value rule | Value rule against stage 4e, trip by trip | Chosen |
|---|---:|---:|---|---|
| Perfect labels | 2.25% | 2.30% (10%) | 0.05 points slower (± 0.12): better on 29 trips, worse on 25 | stage 4e |
| Network | 4.19% | 4.80% (5%) | 0.61 points slower (± 0.33): better on 33, worse on 41 | stage 4e |
| Classic ML | 5.64% | 5.84% (10%) | 0.20 points slower (± 0.45): better on 33, worse on 43 | stage 4e |
| Colour | 6.30% | 6.88% (10%) | 0.58 points slower (± 0.35): better on 34, worse on 33 | stage 4e |

The value rule lost for all four. Perfect labels' screen lead went the way stage 4d's plan rule went: 0.12 points
quicker on the screen's 30 trips, 0.14 slower (± 0.18) on the other 60. With the network it took the sweep's place
and lost most on the island, two trips there 23 and 12 points slower. It looked off his move in 15% (the network) to
40% (classic ML) of frames, and it saw less ground a trip than what it replaced: 6% less than looking ahead with
colour, 8% with perfect labels, and 13% less than the sweep with the network, 24% with classic ML. Nothing changed, so
nothing was tested again: the test trips stand as in stage 4e.

**Where perfect labels' loss goes.** The same 90 validation trips, with what he doesn't know handed to him a piece at
a time, and then, as a check on any rule for pointing one camera, four frames a step all round him (not a setting:
he has one camera, and it takes one frame a step):

| Bruce, with perfect labels... | Mean | Median | Worst | Ground seen a trip |
|---|---:|---:|---:|---:|
| as chosen (a 103° lens, looking ahead) | 2.25% | 1.21% | 12.1% | 2,158 cells |
| knowing every obstacle his camera shows within 20 m | 1.99% | 0.87% | 16.9% | 2,152 |
| knowing the ground (the camera finding obstacles) | 0.84% | 0.22% | 17.2% | – |
| knowing the ground and every obstacle in view | 0.19% | 0.00% | 3.0% | – |
| four 90° frames a step, all round him | 2.30% | 1.14% | 19.1% | 3,469 |
| four frames a step for the ground, obstacles from the one ahead | 2.31% | 1.16% | 17.5% | 3,469 |

The ground he hasn't seen costs most: knowing it takes him from 2.25% to 0.84%, while knowing every obstacle his
camera could show takes off 0.26 points. But seeing more ground doesn't buy that back. Four frames a step, one every
quarter turn, show him all the ground round him that his camera can reach, 61% more a trip than looking ahead, and
his drives came out no quicker: 0.05 points slower (± 0.20), better on 20 trips, worse on 14 and the same on 56,
with one desert trip 16 points slower (the trip stage 4d's unseen rule had turned from 2.9% into 20%). Four frames
also mark half as many obstacles again, and more of them wrongly (5.1 a trip against 3.1), so the last row takes the
ground from all four and the obstacles from the frame ahead only: 2.31%, the same drive as with all four on 88 of
the 90 trips. No way of pointing one camera shows more in a step than these frames do.

**What this says.** The ground that costs perfect labels about 1.4 points isn't ground a frame from where he is
could show him in time. The likeliest reason: from an eye 1.2 m up, far ground hides behind rises and trees or falls
between the frame's pixel rows (one row covers 5 m of ground at 20 m), so he learns it only when he is close, and by
then another way no longer pays. Where the camera looks has now had three stages, turning it, widening it and aiming
it where a frame matters most, and with perfect labels none of them moved the drives by more than noise. What could close the gap is a better guess for ground he can't see: today he prices it by the ground
round it and by how common each kind is, while the heights he does know say something about some of it (in the
desert, soft sand lies on the dune crests and rocky ground on the broad high ground; on the island, sand along the
shore), though nothing about the grassland's tall grass. And, as stage 4d found, reading the camera better matters
too: the network still loses 1.9 points more than perfect labels on these trips.

**In the live demo.** For perfect labels and colour, which look ahead as chosen, **Camera turns** now turns the camera
by the value rule, their finalist (it showed stage 4d's before), and the band shows pale on the ground and on the
mini-map, frame by frame: the cells he hasn't seen on routes at most 10% slower than his plan. The network and
classic ML still sweep when it's on; the word `value` in the address swaps the value rule in for any model. Links:
[#desert/p19/camera/perfect/turning](https://henrykim-cs.github.io/brubus/#desert/p19/camera/perfect/turning) (above),
[#desert/p19/camera/value](https://henrykim-cs.github.io/brubus/#desert/p19/camera/value) for the network. The switch's
note quotes the finals. `python main.py vision choose` drives the 12 runs and the 8 finals again (`VALUE_RUNS` and
`VALUE_FINALS` in `robotnav/learn/vision.py`; a run with the same settings as an earlier one is driven once), and the
card keeps them and the breakdown above (`value` in `robotnav/assets/vision.card.json`).

### Stage 4g: a guess for the ground he hasn't seen

![Stage 4g on the desert's path P19, seen from above 11 seconds into the drive with the network: ground he hasn't seen is faintly tinted with the kind the heights round it say it likely is, the dune crests' soft sand pale, rocky ground darker and firm sand between, on the ground beside him and on the mini-map, where the desert's dunes and rocky rises show before his camera reaches them; the panel has the new switch, Unseen: from heights, on; the stage board has the camera drive at 2:27, 1.3% over the quickest, and no camera, which guesses from the heights too, at 2:33, 5.3% over](docs/camera-guess.png)

Stage 4f found where perfect labels' loss lies: about 1.4 of the 2.25 points he loses on the validation trips are
ground he hasn't seen, and no way of pointing his camera wins them back. Until now he priced ground he hasn't seen by
one guess for the whole map: how common each kind is in the training frames' pixels. But the maps tie some kinds to
the shape of the land (`robotnav/terrain.py`): in the desert, soft sand lies on the upper slopes of tall dunes and
rocky ground on the broad high ground; on the island, sand runs along the shore, from 0.6 to 1.5 m above the sea. He
knows the heights. So now a small network learns, from the training maps, how likely each kind is at a cell given the
heights round it, and every cell gets its own guess. The grassland's tall grass lies in patches that have nothing to
do with the heights.

**The guess.** Ten features of the heights round a cell: its height, its height against the mean of boxes 3, 5, 9,
17, 33 and 65 cells wide, how much the heights vary in boxes 9 and 17 cells wide, and its slope. A network per kind of
map (10 → 32 → 32 → each kind, ReLU), trained on the cells of that kind's 120 training maps (water left out), and kept
only where it beats the training cells' shares on its 15 validation maps' cells:

| Map | Guess | Log-loss | Likeliest kind right | Expected slowdown off (mean square) |
|---|---|---:|---:|---:|
| Grassland | the pixels' shares (stages 4 to 4f) | 0.618 | 72.5% | 0.134 |
| | the training cells' shares (**used**) | 0.588 | 72.5% | 0.128 |
| | the heights round each cell | 0.589 | 72.5% | 0.128 |
| Desert | the pixels' shares | 1.125 | 51.3% | 0.317 |
| | the training cells' shares | 1.123 | 51.3% | 0.316 |
| | **the heights round each cell (used)** | **0.438** | **81.6%** | **0.141** |
| Island | the pixels' shares | 0.910 | 63.6% | 0.236 |
| | the training cells' shares | 0.812 | 63.6% | 0.211 |
| | **the heights round each cell (used)** | **0.599** | **69.2%** | **0.207** |

In the desert the heights more than halve how far his guess is off. On the island most of the gain is a better share:
his camera sees little of the shore and of the jungle's floor, so the pixels' shares had sand at 1.3% and jungle at
18% where the cells have 6% and 30%; the heights add the shore. On the grassland the network learned nothing the
shares don't know, so there his guess is the shares (which, for the same reason, have more tall grass than the pixels:
28% against 18%).

Each cell he hasn't seen is priced at its own guess's expected slowdown, and what his camera sees of a cell starts
from that cell's guess. Where he has seen ground nearby, the beliefs round it pull the guess, as in stage 4 (`spread`);
the guess counts as so many cells against the cells seen round it, and a guess that knows the land can count for
more: `guess_weight`. The page computes the same guesses as Python, to the last bit: the features use SciPy's box
filter and Sobel, which the page already reproduces exactly, the network adds its products in a fixed order, and the
log-probabilities, which need exp and log, are rounded to a 2⁻²⁰ grid.

**Chosen as before.** A screen of 22 runs on the usual 30 validation trips, on top of each model's stage 4e settings:
the training cells' shares alone, then the guess from the heights, weighed as 1, 10 or 50 cells in the spread:

| Reads the camera | Stage 4e | Cells' shares | Guess, as 1 cell | as 10 cells | as 50 cells |
|---|---:|---:|---:|---:|---:|
| Perfect labels | 1.52% | 1.51% | 1.72% | 1.61% | 1.18% |
| Network | 3.11% | 2.79% | 2.65% | 2.77% | 1.97% |
| Classic ML | 3.79% | 3.39% | 3.41% | 3.61% | 3.00% |
| Colour | 4.75% | 4.79% | 3.40% | – | – |
| No camera | 9.17% | 9.10% | 8.61% | 8.74% | 8.83% |

Colour spreads no beliefs (stage 4 chose so), so its weight never comes in. Perfect labels also tried 200 cells
(1.26%), 50 cells with the grassland's shares weighed the same (1.23%), and the spread at 3 cells (1.72%) or none
(2.05%). Each model's best then met its stage 4e settings on all 90 validation trips, and the lower mean decided (by
kind of map, the change in points):

| Reads the camera | Stage 4e | With the guess | Trip by trip | Desert | Island | Grassland | Chosen |
|---|---:|---:|---|---:|---:|---:|---|
| Perfect labels | 2.25% | 1.98% | 0.27 points quicker (± 0.17): better on 30, worse on 16 | −0.34 | −0.44 | −0.04 | the guess (50 cells) |
| Network | 4.19% | 3.17% | 1.03 points quicker (± 0.31): better on 44, worse on 23 | −1.96 | −0.63 | −0.48 | the guess (50 cells) |
| Classic ML | 5.64% | 5.03% | 0.61 points quicker (± 0.64): better on 50, worse on 29 | −2.82 | −0.65 | +1.65 | the guess (50 cells) |
| Colour | 6.30% | 5.68% | 0.62 points quicker (± 0.42): better on 41, worse on 32 | −2.66 | +1.02 | −0.23 | the guess |
| No camera | 10.83% | 9.57% | 1.26 points quicker (± 0.57): better on 35, worse on 28 | −3.65 | +0.09 | −0.23 | the guess |

The guess won for every way of seeing, most in the desert, as the scores above said it would. On the grassland only
the shares changed, and classic ML lost one trip there badly (grassland-1088, from 38% to 76%). For the record, not
to choose, the training cells' shares alone drove all 90 validation trips too: perfect labels 2.24%, the network
3.92%, classic ML 6.10%, colour 6.37% and no camera 10.73%. So the gain is mostly the heights': the shares alone
moved perfect labels, colour and no camera by a tenth of a point at most and cost classic ML that grassland trip,
though for the network they were worth 0.27 of its 1.03 points, on the grassland and the island.

On the 90 test trips, scored once, every way of seeing came out quicker:

| Bruce... | Mean | Median | Worst | Within 1% | Against stage 4e, trip by trip | Desert | Island | Grassland |
|---|---:|---:|---:|---:|---|---|---|---|
| with perfect labels | 1.7% | 0.6% | 17.1% | 62% | 0.40 points quicker (± 0.14): better on 31 trips, worse on 12 | 2.0 → 1.2% | 2.0 → 1.6% | 2.5 → 2.5% |
| with the network | 3.2% | 1.8% | 25.2% | 36% | 0.28 points quicker (± 0.40): better on 36, worse on 28 | 4.2 → 2.5% | 2.6 → 3.1% | 3.6 → 4.0% |
| with classic ML | 4.2% | 1.9% | 33.2% | 37% | 0.62 points quicker (± 0.33): better on 37, worse on 34 | 4.5 → 2.9% | 4.2 → 3.7% | 5.7 → 5.9% |
| with colour only | 5.2% | 2.2% | 37.8% | 33% | 0.45 points quicker (± 0.47): better on 42, worse on 30 | 4.5 → 1.8% | 5.7 → 6.1% | 6.6 → 7.6% |
| with no camera | 9.7% | 6.5% | 43.7% | 17% | 1.94 points quicker (± 1.01): better on 36, worse on 31 | 15.1 → 7.6% | 12.9 → 14.3% | 6.9 → 7.3% |

Knowing the ground stays at 0.7%. The desert carried it for every model, as on the validation trips: with no camera
there, his drives went from 15.1% to 7.6% slower than the quickest, and with colour alone from 4.5% to 1.8%. Perfect
labels gained on the island too, 2.0% to 1.6%; the network gave some back there and on the grassland, so its
1.03-point lead on the validation trips came back as 0.28 points, within its standard error: the third time a
network's validation lead has shrunk on the test (stages 4c and 4e were the others).

**What this says.** Where the heights know the ground, guessing it from them pays, on the test trips as on the
validation ones: on the desert every way of seeing got quicker, and with perfect labels the whole test came out 0.40
points quicker, nearly three standard errors, the clearest gain on the test of any stage since the camera itself. On
the validation trips it won back 0.27 of the 1.4 points stage 4f put on ground he hasn't seen, so most of that is
still there: the guess is right on 82% of the desert's cells, not all of them, and the grassland's tall grass and the
island's jungle come in patches the shape of the land doesn't show. What might find those is the ground he has seen:
the spread already prices unseen ground by the ground round it, cell by cell; a network that reads his whole map so
far, with the heights, could learn where a patch goes on.

**In the live demo.** The panel has a new switch, **Unseen: from heights**, on as chosen; off prices ground he hasn't
seen by how common each kind is, as before (link word `noguess`). With it on, that ground shows tinted with the kind
the heights say it likely is, where they are at least 60% sure: on the desert the dune crests' soft sand, the troughs'
firm sand and the rocky high ground show before he sees them, on the island the shore's sand; the grassland's guess is
the shares, so nothing shows there. The switch's note quotes the finals. Links:
[#desert/p19/camera](https://henrykim-cs.github.io/brubus/#desert/p19/camera) (the network, guessing) and
[#desert/p19/camera/noguess](https://henrykim-cs.github.io/brubus/#desert/p19/camera/noguess) (pricing by the shares).
`python main.py vision heights` trains the three networks (PyTorch, under a minute; `robotnav/assets/heights.npz`,
24 KB, and `heights.card.json`), `python main.py vision choose` drives the 22 runs and the 10 finals again
(`PRIOR_RUNS` and `PRIOR_FINALS` in `robotnav/learn/vision.py`), and `python main.py vision eval` this test
(`--shares` drives stage 4e's); the card keeps them all (`prior` in `robotnav/assets/vision.card.json`).

### Stage 4h: filling in the ground he hasn't seen

![Stage 4h on the grassland's path P14 with colour alone, seen from above 20 seconds into the drive: the panel shows his camera's frame and colour alone's labels (grass, tall grass, trees, sky), 1,207 cells of ground seen; the new switch, Unseen: filled in, is on beside from heights; on the ground and on the mini-map, ground he hasn't seen near what he has is tinted in 2 × 2 blocks with the kind the network expects there, the tall grass's patches carried on past what he has seen; the stage board has the camera drive at 2:07, 8.7% over the quickest, and no camera at 2:07 too; the panel's study line ends 5.2% guessing unseen ground from the heights, 4.5% filling it in from what he had seen](docs/camera-fill.png)

Stage 4g guessed each unseen cell's ground from the heights round it, and where he had seen ground nearby, the spread
mixed in the beliefs round it, cell by cell, a few cells out. The grassland's tall grass and the island's jungle lie in
patches the shape of the land doesn't show, though, and a patch's shape goes on past what he has seen. So now a
network reads his whole map so far and fills in the rest.

**The network.** A small U-Net for each kind of map (about 23,500 weights) reads his map at half resolution, a block
of 2 × 2 cells at a time: how much of the block he knows, what he believes of the cells he knows (the kind he felt,
or his belief), and stage 4g's guess. It works on three scales (48, 24 and 12 blocks across, with 12, 16 and 24
channels: 3 × 3 convolutions, max-pooling down, copies up, skips across), and says for every block how likely each kind
is among the cells he doesn't know. It learns from partial maps like a drive's: a route between two cells 40 to 70
apart, driven part of the way, the camera's view ahead every second step (out to 8 to 30 cells, now and then turned),
some of the view lost, and labels softened or wrong now and then, as a camera's are. The target is each block's
shares of the kinds among its unknown open cells.

The first try learned on the data set's 120 training maps of each kind, and learned them by heart: on the desert's and
the island's validation maps it did worse than the guess it was given (log-loss 0.66 against 0.43, and 0.72 against
0.59). Stage 4g's guess traces each map's hills, so the network could tell which map it was on and recall the rest.
The generator makes a map in about 10 ms, so the networks now learn from 2,000 fresh maps of each kind, three partial
maps each, from seeds whose last digit puts them in training (100,000 up, never a validation or test map). On the
validation maps' partial maps (the open cells he doesn't know):

| Map | Unseen ground priced by | Log-loss | Likeliest kind right | Expected slowdown off (mean square) |
|---|---|---:|---:|---:|
| Grassland | stage 4g's guess alone | 0.588 | 72.5% | 0.128 |
| | the spread, 6 cells (the guess as 50) | 0.570 | 73.5% | 0.123 |
| | the spread, 10 cells | 0.566 | 73.7% | 0.122 |
| | **the network** | **0.527** | **75.4%** | **0.113** |
| Desert | stage 4g's guess alone | 0.433 | 81.8% | 0.140 |
| | the spread, 6 cells | 0.442 | 82.2% | 0.142 |
| | the spread, 10 cells | 0.475 | 81.3% | 0.152 |
| | **the network** | **0.384** | **83.6%** | **0.134** |
| Island | stage 4g's guess alone | 0.594 | 69.4% | 0.205 |
| | the spread, 6 cells | 0.565 | 72.6% | 0.188 |
| | the spread, 10 cells | 0.573 | 72.5% | 0.185 |
| | **the network** | **0.529** | **74.3%** | **0.162** |

It beats both everywhere, the desert included, where the spread only made things worse. The gain is near what he has
seen: within 10 cells of ground he knows, its log-loss is 0.38 against the spread's 0.51 on the grassland, 0.36
against 0.61 on the desert and 0.38 against 0.57 on the island. Farther off it adds little (0.578 against the guess's
0.580 on the grassland, 0.386 against 0.422 on the desert), and on the island it does worse than the guess (0.642
against 0.579). The page runs the same networks as Python, to the last bit: each convolution adds its products one at
a time in one order, and the probabilities go on the 2⁻²⁰ grid.

**Chosen as before.** On top of each model's stage 4g settings, the network in place of the spread, run again once 8
or 32 more cells are known; then, because of the island, only within 10 (or 5) cells of ground he knows, with stage
4g's guess beyond. The screen, on the usual 30 validation trips:

| Reads the camera | Stage 4g | Network, every 8 cells | every 32 | within 10 cells | within 5 |
|---|---:|---:|---:|---:|---:|
| Perfect labels | 1.18% | 2.15% | 2.12% | 2.15% | 2.14% |
| Network | 1.97% | 2.75% | 3.20% | 2.64% | 2.85% |
| Classic ML | 3.00% | 2.99% | 2.86% | 3.07% | – |
| Colour | 3.40% | 3.05% | 2.96% | 2.95% | – |
| No camera | 8.61% | 8.36% | 8.32% | 8.79% | – |

With perfect labels, filling in only near what he knows drove all 30 trips exactly as filling in everywhere: ground
that far off never changed his route. Each model's best then met its stage 4g settings on all 90 validation trips, and
the lower mean decided (by kind of map, the change in points):

| Reads the camera | Stage 4g | Filled in | Trip by trip | Desert | Island | Grassland | Chosen |
|---|---:|---:|---|---:|---:|---:|---|
| Perfect labels | 1.98% | 2.26% | 0.28 points slower (± 0.37): better on 38, worse on 37 | −0.47 | +1.29 | +0.03 | stage 4g's |
| Network | 3.17% | 3.63% | 0.46 points slower (± 0.34): better on 36, worse on 38 | −0.13 | +0.27 | +1.23 | stage 4g's |
| Classic ML | 5.03% | 5.02% | 0.01 points quicker (± 0.73): better on 37, worse on 44 | +0.75 | +1.54 | −2.33 | the network (every 32) |
| Colour | 5.68% | 4.75% | 0.93 points quicker (± 0.51): better on 47, worse on 27 | −0.34 | −1.83 | −0.63 | the network (within 10) |
| No camera | 9.57% | 9.22% | 0.35 points quicker (± 0.41): better on 47, worse on 39 | −1.63 | +0.46 | +0.13 | the network (every 32) |

On the 90 test trips, scored once, for the three ways of seeing that took it (the other three drive as before, the
same drives trip for trip):

| Bruce... | Mean | Median | Worst | Within 1% | Against stage 4g, trip by trip | Desert | Island | Grassland |
|---|---:|---:|---:|---:|---|---|---|---|
| with classic ML | 4.1% | 1.8% | 30.1% | 41% | 0.04 points quicker (± 0.37): better on 36 trips, worse on 35 | 2.9 → 3.0% | 3.7 → 3.4% | 5.9 → 6.0% |
| with colour only | 4.5% | 2.1% | 47.9% | 37% | 0.70 points quicker (± 0.49): better on 46, worse on 31 | 1.8 → 2.0% | 6.1 → 4.3% | 7.6 → 7.2% |
| with no camera | 8.9% | 5.7% | 40.3% | 21% | 0.80 points quicker (± 0.52): better on 54, worse on 27 | 7.6 → 6.5% | 14.3 → 13.0% | 7.3 → 7.2% |

Perfect labels stay at 1.7%, the network at 3.2% and knowing the ground at 0.7%. Colour alone and driving blind came
out quicker by about as much as on the validation trips (0.70 and 0.80 points, each about one and a half standard
errors), colour most on the island and blind most in the desert and on the island; classic ML's tie stayed a tie.

**What this says.** The network is the better guess by every score, and much the better near what he has seen,
where it counts most. Yet it made drives quicker only where the beliefs it reads are poor or missing: colour alone,
whose mistakes the spread used to spread (stage 4 gave it none), and no camera at all, where it reads only the
ground he has driven over. With good labels, the spread was already good near seen ground, and the network did worse
on the validation trips' island with perfect labels (1.9% to 3.2%) for all its better log-loss there. A likely reason:
the partial maps it learned from lose ground at random, where a real camera loses it behind crests and trees, so on
real drives the ground he hasn't seen near ground he has is not like what it learned on. Training it on maps that
real drives leave is the next thing to try. Two more lessons it taught on the way: a network this size learns 120
maps by heart, and fresh maps from the generator cure that; and a better score on every cell isn't a better drive,
which is why every choice here is made on validation drives, not on scores.

**In the live demo.** The panel has a new switch, **Unseen: filled in**, beside *from heights*: on for colour alone,
classic ML and no camera, as chosen, and off for the network and perfect labels, whose finals it lost. With it on,
ground he hasn't seen near what he has (within 10 cells for colour; everywhere for the others) shows tinted with the
kind the network expects there, where it is at least 60% sure, in its 2 × 2 blocks, and the tint moves as he sees
more. The switch's note quotes the finals. Links:
[#grassland/p14/camera/colour](https://henrykim-cs.github.io/brubus/#grassland/p14/camera/colour) (colour alone, filled
in), [#grassland/p14/camera/colour/nofill](https://henrykim-cs.github.io/brubus/#grassland/p14/camera/colour/nofill)
(the spread) and [#desert/p19/camera/fill](https://henrykim-cs.github.io/brubus/#desert/p19/camera/fill) (the network,
filled in). `python main.py vision fill` trains the three networks with PyTorch (about 25 minutes on two cores,
the first try's record included; `robotnav/assets/fill.npz`, 270 KB, and `fill.card.json`), `python main.py vision
choose` drives the 17 runs and the 10 finals again (`FILL_RUNS` and `FILL_FINALS` in `robotnav/learn/vision.py`),
and `python main.py vision eval` this test (`--spread` drives stage 4g's); the card keeps them all (`fill` in
`robotnav/assets/vision.card.json`).

## The rover

The rover is modelled on the British Mark IV/V "male" tank of 1917–18, at about a quarter scale (1.9 m long):

![The tank from the front, the back and above](output/rover_design.png)

- **Rhomboid hull**: the tracks run right round each side frame (high front horns, a long sloped
  nose, a flat top run, a sloped rear). The track is 55 plates a side, each with raised grousers.
- **Running gear**: below a skirt line the side frames are open, so you see five road wheels a side on short
  trailing arms, the front idler and the rear drive sprocket, whose teeth mesh with the plates. Each wheel rides on
  its own spring, and each track's lower run follows the wheels, so the plates lie on the ground under them and only
  slide over it by the track's slip. Each track runs at its own speed: in a turn the inner one slows, and in a pivot
  turn they run opposite ways. See [How Bruce and the drones move](#how-bruce-and-the-drones-move). The 1917 tank
  had no suspension at all (its rollers were bolted to the frame); Bruce's running gear is modern.
- **Sponsons** on both sides with an angled lower face and a short gun in a ball mount. The guns
  swing toward the next bend and sweep from side to side at the finish.
- **A raised cab** at the front of the roof with a hatch, vision ports with dark slits, pistol ports,
  a rear door, and about 480 rivets along the plate edges and seams.

Everything except the running gear is matte black: a physically based paint (rough, non-metallic) that picks up only
a soft sheen from an environment map built from each map's sky and toned toward grey.

## How Bruce and the drones move

![Bruce cresting a hill: his rear road wheels hang at full droop while the front ones carry him over (cinematic look)](docs/dynamics-crest.png)

The planners decide every route and every time. Under them, a motion layer (`robotnav/dynamics.js`) makes each
vehicle follow its plan the way a real one would: Bruce through his suspension and tracks, each drone through its
thrust, its attitude and the wind. **It is display-only.** Route times, the console's detections, tracks, risk and
separation warnings, and every number on the page or in this README use the planned state, so nothing that was
measured changed (a test holds every function that plans, times, senses, tracks or reports to its text from before
the motion layer, and none of them reads it).

The drones carry green lights on their rotor tips that draw a ring when the rotors turn.

It runs on the simulation clock in fixed steps of 1/240 s, accumulated across frames, so a state depends only on the
clock: drawn at 30 fps or at 144 fps, the states are identical to the last bit. All randomness (the ground's bumps,
the gusts) is seeded or indexed by place and time, so a replay looks the same. After a jump (a restart, a new map,
scrubbing the console's timeline) a vehicle is put at its equilibrium for that moment instead of being simulated
through a transient. At high playback the fast wobble is smoothed for the eye, in real time and never fed back.

### Bruce: road wheels, springs and tracks

| | |
|---|---|
| Mass | 450 kg: the 28 t Mark IV scaled by volume to a quarter (28,000 / 64) |
| Inertia | pitch 144, roll 49, yaw 159 kg·m², from his box (1.84 × 0.92 × 0.67 m) |
| Centre of mass | 0.24 m up, over the middle road wheel |
| Road wheels | 5 a side, 0.075 m radius, 0.51 m between the tracks; contact across the track's width |
| Suspension | a torsion-bar spring and a damper per wheel: 0.10 m of travel, 1/3 of it static sag (k = 13.2 kN/m), damping ratio 0.4 in heave, bump stops 20 times as stiff |
| Contact | one-sided: a wheel only pushes, and off the ground it hangs at full droop; the track's sloped runs up to the idler and the sprocket, and the sponsons' lower corners, are rigid contacts |

Each wheel samples the drawn ground under it, less the surface's sinkage, plus its bumps. The hull's height and
tilt come from the wheels' forces and gravity; his place and heading come from the plan. The tracks hold him to the
plan across the ground, and that force acts where they touch it, under his centre of mass: braking, accelerating,
cornering and climbing move load between the wheels, as they do on a real tank. He turns about his own up axis, so
his tilt stays put in the world while he turns under it. Each track runs at the plan's speed ∓ yaw rate × gauge / 2,
plus its slip. Wheels or contacts that end a step past a stop are pushed back out (a small contact solver), so a hard
hit never sends a wheel into the ground.

| Ground | Sinkage | Slip | Bumps (spacing) |
|---|---|---|---|
| Grass | 1.0 cm | 2% | 0.4 cm (0.30 m) |
| Tall grass | 1.5 cm | 3% | 0.6 cm (0.30 m) |
| Firm sand | 2.5 cm | 6% | 0.3 cm (0.40 m) |
| Soft sand | 5.0 cm | 12% | 0.4 cm (0.40 m) |
| Rocky ground | none | 4% | 1.6 cm (0.18 m): you feel it as vibration |
| Oasis grass | 1.2 cm | 3% | 0.4 cm (0.30 m) |
| Sand (the island) | 2.5 cm | 7% | 0.3 cm (0.40 m) |
| Jungle | 2.0 cm | 5% | 0.8 cm (0.25 m) |

Slip grows when he accelerates. Softer ground leaves deeper, darker and wider tread marks; slipping tracks throw a
spray of sand; the dust drifts with the wind. On rocky ground the chase camera picks up a little of the hull's shake
(none with reduced motion).

**What it found.** The planners limit the grade along a move (60%), not across it. Along the 60 preset routes the
ground's side slope under Bruce passes 45° for 0.7% (grassland) to 2.7% (desert) of the driving time, up to 61° on a
dune's slip face; with his tall, narrow build he would tip at about 53°. The plan says he made it, so past 12° of lean
against the ground under him a righting moment holds him upright. It acts for 0.2% of the driving time on the
grassland, 2.1% in the desert and 0.5% on the island, and the tests report it. With
[Motion limits](#motion-limits-routes-the-vehicles-can-really-drive-and-fly) on, his routes keep to a side-slope limit,
and over the desert test map's 120 trips that time falls from 47 s (243 s at the speeds his limits allow) to 18 s.

### The drones: tiltrotors with an autopilot

Each drone is a small tiltrotor: a slim fuselage, a straight wing, a V-tail and twin skids, and on each wingtip a
nacelle carrying a rotor that tilts from straight up toward straight ahead. Up to about 17 m/s through the air, as on
these routes, it flies in helicopter mode: the nacelles tilt forward and back to move and to lean into the wind, the
body rolls to move sideways (one rotor pushes harder than the other), and the nacelles tilt apart to turn it. The
body stays nearly level, as a tiltrotor's does.

| | |
|---|---|
| Mass, size | 20 kg; 2.4 m between the rotor hubs, 1.2 m rotors, a 0.6 m² wing |
| Thrust | up to twice its weight (it hovers at half); 150 rad/s in a hover, 212 at most |
| Rotors | each lags its command with an 80 ms time constant (big, slow rotors); they turn opposite ways |
| Nacelles | from 20° aft to 60° forward, at up to 2 rad/s with a 0.1 s lag; up to 10° apart to turn |
| Body | roll and pitch together within 35°, a 0.12 s lag and 2.5 rad/s at most |
| Drag | the body: quadratic, over 0.25 m² edge-on to the air, up to 0.7 m² flat to it (the wing counts flat); the rotors' H-force across their discs: 0.01 N per N of thrust per m/s |
| Wing | lift in forward flight: C_L = 0.3 + 4.5 α, at most 1.1 |
| Ground effect | Cheeseman and Bennett, T / (1 − (R / 4z)²), capped at 1.3 |
| Skids | a spring and a damper under each end, friction on the ground |
| Position loop | PD (6 /s², 5 /s) with the plan's acceleration fed forward, and a disturbance observer (0.4 s) |
| Power | momentum theory per rotor over a figure of merit of 0.7, plus the body's drag (shown on the drone's tag) |

The autopilot is never told the wind. It flies the planned position and velocity, with the plan's acceleration
(finite differences, smoothed) fed forward, and a disturbance observer learns the push of the air from what the
drone feels: its measured acceleration less what its own thrust and gravity explain. The thrust vector that asks for
is shared out: its sideways part sets the body's roll, its forward part the nacelles' tilt, and what the nacelles'
range can't reach (braking hard, say) the body's pitch. Along the rotors' axis it is the collective thrust. Heading
follows the path and holds in a hover; in a strong crosswind the drone crabs, turning its nose up to 70° toward the
force it needs so the nacelles carry what rolling alone could not. Roll, pitch and the nacelles follow with lags and
rate limits, the closed loops of a real autopilot and its actuators; a mixer splits the collective and the roll
moment between the two rotors and the yaw moment into the nacelles' differential tilt, and the translation feels
the thrust of the rotors as they actually spin, along the nacelles as they actually point. Each rotor disc on
screen spins at its own rotor's speed, its blur and its blade-tip ring brighter the faster it turns.

In air mode a flight starts on the ground: the rotors spin up, it climbs out of ground effect, flies the route on the
route's own clock, then descends, flares, settles on its skids at the ground's slope (20° at most) and spins down.

![The tiltrotor in a storm off the island, seen from the front: the wing, both nacelles with the green rings their rotor tip lights draw, and the skids, rolled hard into the wind in the rain (cinematic look)](docs/dynamics-storm.png)

### The wind

| Weather | Wind at 20 ft (6.1 m) | At 10 m: mean, gusts (σ along, σ up) |
|---|---|---|
| Calm | 0 | none |
| Breeze (default) | 3 m/s | 3.2 m/s; 0.57, 0.30 m/s |
| Windy | 7 m/s | 7.5 m/s; 1.32, 0.70 m/s |
| Storm | 11 m/s, with rain, a low grey sky and closer haze | 11.8 m/s; 2.08, 1.10 m/s |

The mean wind grows with height (power-law shear, exponent 1/7) and blows the way the trees always swayed, from 300°.
On it rides Dryden turbulence in the low-altitude form of MIL-HDBK-1797 / MIL-F-8785C (the formulas take feet):
σ_w = 0.1 W20, σ_u = σ_v = σ_w / (0.177 + 0.000823 h)^0.4, L_w = h, L_u = L_v = h / (0.177 + 0.000823 h)^1.2.
It is a frozen field carried by the mean wind, as the Dryden form assumes, made of 48 seeded waves per component whose
wavenumbers along the wind are drawn from the Dryden spectra; a function of place and time only, so a replay meets
the same gusts. The plants' sway, the water's chop and the clouds' drift follow the weather; the desert's sand
ripples run across the wind. Bruce is too heavy to notice it, but his dust drifts with it.

### Tested

`tests/test_dynamics.py` runs the file under Node (`tools/dynamics_check.js`):

| Check | Result |
|---|---|
| Static sag | m g / (N k) = 33.3 mm, to the last digit |
| Pulling away on flat ground | squats 2.0°, level again within 2 s (0.04°) |
| A 20% slope | 13.14° against 13.24° from the static balance: steeper than the 11.31° slope, as the climb loads his rear wheels; with his centre of mass at the ground, 11.31° |
| The tracks in a turn and a pivot | they average the plan's speed and differ by yaw rate × gauge (to 1e-15); in a pivot they run opposite ways |
| His wheels on all 60 preset routes | never more than 1.03 mm into the ground past their sinkage (limit 2 mm), travel within its limits |
| Hover | thrust = m g to 1e-9, both rotors alike; 1.67 kW |
| A steady wind | the rotors' axis tilts 2.15°, 6.69°, 14.14° at 3, 7, 11 m/s (the body rolls 12.3° and the nacelles tilt 7.1° at 11 m/s), within 0.0001° of the forces' balance; the position error goes to zero; power 1.67, 1.73, 1.98 kW |
| Every air route (120) in every weather | the body within 35°, the nacelles within their range, thrust within its limits, every flight lands and stops its rotors |
| The turbulence over 10,000 s | its σ within 1.3% and its correlation lengths within 5% of Dryden's (the test allows 10%); the same seed, the same gusts |
| Frame rate | the same drive and flight at 30 and at 144 fps: identical states |
| Nothing measured changed | every function that plans, times, senses, tracks or reports is its text from before the motion layer |

How closely a drone follows the plan, from 2 s into each route (the plan starts from rest at 5 m/s at once):

| | Calm | Breeze | Windy | Storm |
|---|---|---|---|---|
| Grassland: RMS mean (worst), peak | 0.63 (1.08), 5.0 m | 0.65 (1.11), 5.7 m | 0.72 (1.14), 4.4 m | 0.98 (3.97), 8.0 m |
| Desert | 0.54 (1.12), 3.5 m | 0.56 (1.35), 3.6 m | 0.59 (1.62), 4.2 m | 0.71 (1.48), 4.0 m |
| Island | 0.80 (1.52), 4.5 m | 0.80 (1.45), 4.0 m | 0.88 (1.59), 3.9 m | 1.15 (3.40), 8.6 m |

Most of that is the plan, not the wind: the air routes are voxel paths that turn sharp corners and step 3 m between
flight levels at 5 m/s, which asks for up to 29 m/s² sideways, and 35° of roll gives 6.9 m/s². No choice of gains
changes it much; a plan within the drone's limits does. With
[Motion limits](#motion-limits-routes-the-vehicles-can-really-drive-and-fly) on, the RMS falls to 0.04 m in calm air and
0.12 m in a storm (the same three maps).
In a storm the wind at flight height (about 12 m/s plus its gusts) is near the limit of what rolling can hold; the
crab into the wind is what keeps the worst flights within a few metres.

The physics costs 0.03–0.16 ms a frame for all the vehicles together at the default speeds on an M3 Pro (0.30 ms in
the console at 10×), and the benchmark's frame rates are unchanged.

**What it doesn't claim.** The parameters are chosen to be plausible for a vehicle this size, not identified from a
real one. The attitude is a model of a closed attitude loop, not a simulation of the rotors' moments, and the pitch
moment a tiltrotor takes from its rotors' cyclic isn't modelled. It stays in helicopter mode (the nacelles reach
60°), as these slow routes need; the conversion to wing-borne flight isn't modelled. The power uses the hover form of
momentum theory, so it ignores the lift a rotor gains in forward flight. It is
display-only, so the planners' numbers are unchanged. The weather doesn't affect planning yet, and it affects sensing
only through the radar's rain, behind the console's switch ([Towers as radars](#towers-as-radars)).

## The maps

| Map | Terrain | Surfaces (time factor) | Obstacles |
|---|---|---|---|
| Grassland | rolling green hills, up to 12 m | grass 1.0, tall grass 1.8 | trees, rock clusters |
| Desert | dune field: gentle windward slopes, steep slip faces, three oases | firm sand 1.0, soft sand 2.4, rocky ground 1.3, oasis grass 1.0 | cacti, sandstone boulders, oasis ponds and palms |
| Island | ragged coast, beach, central peak | grass 1.0, sand 1.6, jungle 2.0 | palm trees, rocks, the sea |

![The viewer on the desert map, in the drone view: the tank, tagged UGV-01, drives its quickest route (blue) past an oasis of palms, with the compass strip and altitude tape on screen and the planners ranked on the stage board](docs/screenshot.png)

The desert's oases are carved in Python, so they are real obstacles: the planners route around them
and the browser and Python still agree. Each sits in the lowest broad ground between the dunes, stretched
along the troughs like a real interdune lake, in a basin levelled over about 8 m so its shores stay
drivable. It's filled to just below its rim, so it can never spill. Firm wet sand, a patchy ring of
oasis grass and palms surround it.

## How the water is drawn

The island's sea and the desert's ponds share one water surface, drawn in a single pass. It is a
Three.js `MeshStandardMaterial` (so it gets the sun, shadows, fog and a small sky map to reflect),
with its shader extended in `viewer3d.html`:

- **Ripples**: a few travelling waves, warped and stronger in gusty patches, bend the surface per pixel.
- **Sun glitter**: a 128×128 tiling texture of random wave slopes, made once at startup and sampled
  as two layers drifting different ways, supplies tiny facets that flash when they mirror the sun into
  the camera. Its mipmaps calm it with distance, so far water doesn't flicker, and the broad sun
  reflection is kept soft so the sparkles carry it.
- **Clear water**: colour and opacity follow the depth, so the shallows show the sandy bed (with
  moving caustics) and deep water turns dark teal. The depth is a vertex attribute: the water mesh
  reuses the terrain's grid and triangle split, so it matches the ground exactly and the shoreline
  falls where the ground meets the water.
- **Foam**: a thin, lapping rim at the waterline (a wider surf line on the island).

There's no second camera rendering a mirror reflection or the scene under the water, which is
what usually makes water expensive. In software rendering, with the sea filling the screen, the
full effect costs under 1 ms more per frame than a plain surface.

## The sky, light and scenery

![The cinematic look on the desert's path P19, from the chase camera low behind the tank: an oasis pool of turquoise water ringed by palms and reeds, a tall saguaro, wind-rippled sand, long shadows from a low golden sun, haze toward the far dunes, the rover's quickest route in blue, and the console's panels on top](docs/cinematic.png)

Every texture below is drawn in code when the page starts. The page still loads nothing but Three.js. There are two
looks, switched with **Cinematic** beside the camera views (or **L**, or `cinematic` in the address):

- **The console** (the default) mutes each map to a dark map under a graphite sky, so colour is left for what
  means something: routes, searches, sight domes, what Bruce believes.
- **Cinematic** keeps each map's own colours, a shade less saturated, under a natural sky: a deep blue zenith paling
  to a warm haze at the horizon, the sun's disc with a tight halo and a wide bloom, fuller clouds, and a low golden
  sun (about 30° up) whose long shadows show the shape of the land, with a cool blue fill from the sky in the shade.
  Light goes through a filmic tone curve (ACES), contour lines are off, and a soft vignette frames the picture.
  Switching rebuilds the scenery in the new palette and recompiles each shader once each way.

What's on the ground, in both looks:

- **Sky**: a dome round the camera with a graphite gradient, a faint glow toward the sun and a slow
  deck of faint cloud from a tiling noise texture. The light is a neutral sun and a grey sky fill;
  each map keeps its own palette, muted to a dark map (most of the saturation and some brightness
  taken out), so colour is left for what means something. When the camera looks down at a floating
  map, the dome tips up, so the map floats in front of sky rather than the empty haze below the
  horizon. The island's sea runs to the real horizon instead.
- **Haze that matches the sky**: Three.js's fog shader chunks are replaced, so every material fades
  toward the sky's colour in that direction, and distant hills melt into the horizon behind them.
  Water and the tank's steel reflect a small cube map of the same sky.
- **Contour lines**: drawn by the ground's shader from each pixel's height, a thin line every metre
  and a firmer one every 5 m, about a pixel wide at any distance (screen-space derivatives) and
  fading out where they would crowd together, on steep faces and far away. None under the sea.
- **Palms** on the island and round the oases are modelled on the Canary Island date palm: a stout
  trunk with diamond leaf scars, the "pineapple" knob under the crown, and 36 feathery fronds on a
  golden-angle spiral. Young fronds stand up and old ones hang down. Each frond is a V-shaped strip
  textured with leaflets and alpha-tested, so it casts a leafy shadow.
- **Broadleaf trees** have crowns of leafy clumps that shade as one soft mass, and the **cacti** are
  ribbed saguaros with spines along the ribs. Leaf alpha is scaled up with the mipmap level, so
  crowns stay full from far away instead of thinning to twigs.
- **Wind**: palms, tree crowns and grass sway in the vertex shader, after instancing, so gusts roll
  across the map and the shadows sway with them.
- **Ground**: smooth-shaded and textured per pixel from world position. Grass is mottled at three
  scales, with broad patches of lusher and drier ground so no two hillsides look alike; sand carries
  wind ripples (crests across the wind, gone on steep faces and far away, gentle on the island's
  wave-packed beaches); steep or rocky ground is lumpy, and steep faces show layered strata with dark
  seams. Ground within a few metres of water is wet: darker and glossy, so it catches the sun. Grassy
  cells grow seven-blade tufts, taller and denser in tall grass and jungle, so slow ground reads at a
  glance.
- **Ambient occlusion**, baked once per map: for every point of the ground, how much of the sky it
  sees (the horizon round it in 16 directions, out to 16 m), less again round the foot of every tree
  and rock. It dims the sky's light in hollows, gullies and under the trees, so the hills read in
  depth from any angle and trees stand on the ground instead of floating over it, at no cost per frame.
- **Shadows**: the sun's 2048×2048 shadow map covers the whole map from afar and a tight box round
  the rover from close by, so its running gear and treads cast crisp shadows. The box moves in whole
  shadow-map texels, so shadow edges don't crawl as it follows.
- **Quality governor**: if frames stay under about 40 fps for a few seconds, the viewer steps down
  once at a time: render scale, then soft leaf edges, then grass and shadow-map size. After a long
  smooth spell (about 12 s at 50 fps or better) it tries one step back up, so a passing slow moment
  doesn't cost the rest of the visit; if that brings a slow spell within 6 s, it steps back down and
  stays there for that map. Add `?quality=high` to the address to keep full quality.

## Frame rate

Add `#bench` to the address ([on the live demo](https://henrykim-cs.github.io/brubus/#bench))
and the viewer measures itself on that device, at full quality, in about a minute. On each map it
drives the tour path and records the frame rate in the drone view, the overview and the split-screen
search (the median and the slowest 1% of frames), then times drawing single frames while waiting for
the GPU to finish. That draw time shows the headroom: the frame rate itself can't go above the
display's refresh rate, 60 Hz on most screens. The last row repeats the desert's drone view at the
lowest quality, and **Copy results** copies the table. For a live counter, add `?fps` to the address
or press **F**.

What the GPU has to draw: 70 to 80 draw calls and 0.24 to 0.43 million triangles per frame (the grassland, with the
most trees and grass, is the heaviest). The search view draws the scene twice. The headless browser used for the tests
has no GPU at all: rendering in software on two CPU cores, it manages 1 to 4 fps, a floor rather than a typical device.
A real GPU is many times faster, so `#bench` is the way to get your device's numbers.

**Faster, with the same picture.** Where a frame's time went, measured by hiding one thing at a time: the trees' leaves
(drawn from both sides, alpha-tested, in the picture and again in the sun's shadow map), then the ground, then the
shadows. Six changes cut it:

- **Soft shadows read 5 texels, not 16, where they can.** Three.js's soft filter reads 16 texels of the shadow map for
  every pixel. The page reads the four corners of its footprint and the middle first; where all five agree (in the open
  sun or deep in a shadow, most of the picture) that is the answer, and only near a shadow's edge are the other eleven
  read, so the edges come out as before.
- **The far side of the leaves is lit by the sky alone.** A crown's inside, seen through the gaps, and a frond's
  underside are in the plant's own shade, so they skip the sun, the shadow map and the rest of the lighting: half of
  every tree's leaves. A closed crown also casts its shadow from its sunward side only, the same shadow.
- **Shared corners.** The trees' crowns and trunks are drawn with an index, so each corner is transformed (and swayed
  by the wind) once instead of once for each triangle that meets there, about 4 times fewer.
- **Grass in tiles.** The grass tufts, up to 20,000 of them, are drawn in 16 m tiles with their own bounds, and the
  tiles beyond the tufts' 34 m reach are skipped. They used to be drawn everywhere and shrunk to nothing far away, so
  the overview drew all of them for nothing.
- **The haze only where it shows.** Every pixel worked out the sky's colour for the haze; now only those beyond the
  haze's start (90 m) do.
- **The four sides of the map's earth skirt are one mesh**, and the page asks for the faster GPU on laptops with two.

The headless browser's own `#bench`, before and after, at full quality on a 1280×800 window (frames per second, and the
time to draw one frame while waiting for the GPU):

| Map | View | Before | After | Draw time, before → after |
|---|---|---:|---:|---|
| Grassland | Drone | 2.40 fps | **2.86 fps** | 405 → 323 ms |
| | Overview | 1.76 fps | **2.14 fps** | 563 → 449 ms |
| | Search, split | 0.91 fps | **1.07 fps** | 1,037 → 932 ms |
| Desert | Drone | 3.53 fps | **3.75 fps** | 264 → 263 ms |
| | Overview | 3.33 fps | **4.00 fps** | 256 → 249 ms |
| | Search, split | 1.76 fps | **1.88 fps** | 534 → 521 ms |
| Island | Drone | 2.40 fps | **2.61 fps** | 416 → 362 ms |
| | Overview | 1.67 fps | **1.82 fps** | 581 → 566 ms |
| | Search, split | 1.07 fps | **1.13 fps** | 1,000 → 808 ms |

The median went from 1.76 to 2.14 fps (22% more frames) and the median draw time from 534 to 449 ms (16% less), most
where there are most trees and grass: the grassland's drone view and overview draw 20% faster. The cinematic look costs
about the same as the console's: 2.86, 4.00 and 2.40 fps in the three drone views (343, 251 and 383 ms). The picture
is the same but for the far side of the leaves, which was all but in shade already, and the crowns' shadows, which let a
little more light through their gaps.

## Cost model: drive time

The rover cruises at 1 m/s on the fastest surface and slows on rough ground and climbs:

    seconds per move = 3D distance × surface factor × (1 + 3 × uphill grade)

Moves steeper than the 60% grade limit, into rocks, trees or water, or squeezing diagonally
between two obstacles are impossible. Every surface factor is at least 1, so the octile
distance never overestimates and A* always finds the quickest route. The viewer plays the
rover back by this clock, so it visibly slows in soft sand and on climbs.

## The shortest route: a robot that ignores hills

`shortest_route()` in `robotnav/terrain.py` runs Dijkstra with each move priced by its flat
distance. It obeys the same rules as the rover (no obstacles, no water, no slope over the grade
limit), but it doesn't care about climbs or soft ground. Many routes on a grid are equally short,
so each move also carries a hair (1e-6) of its drive time: among equally short routes it takes
the quickest. That makes it a fair baseline rather than an unlucky pick. Its time is then measured
with the real drive-time model, so it can be ranked against the planners.

## How the 20 preset paths are picked

`preset_routes()` looks for routes that show hill-aware planning at its clearest:

- **Long and crossing**: start and destination at least about half the land's width apart (the
  island's limit is its coastline, not the map edge), in every direction across the map.
- **Shaped by the hills**: the quickest path must clearly beat the shortest route, and visibly split
  from it, running several metres apart for much of the way.
- **New ground**: each pick may share only a little of its path with the routes picked before it,
  and endpoints are kept apart so the labels don't pile up.

Candidates are screened fast: a whole-map Dijkstra from about 500 lattice cells (scipy) gives every
pair's quickest time and the time its shortest route really takes. The best are then re-planned
exactly with A* and `shortest_route`, the same searches the browser runs. If a map is too small
for 20 such routes, the limits loosen step by step. There's no randomness, so the list is the
same every time, sorted from quickest to slowest, and `python main.py paths` matches the panel
row for row.

## The C++ core

The code that decides the routes is also written in C++17 (`cpp/`): the five planners, the shortest
route, D\* Lite with the limited sensor, the air route with the towers' lines of sight, the towers'
[radar](#towers-as-radars), [flying without GPS](#flying-without-gps) and the routes within the
[motion limits](#motion-limits-routes-the-vehicles-can-really-drive-and-fly). It has a
command-line tool that prints the same tables as `main.py`, unit tests, and a pybind11 module that
lets Python run it (`--engine cpp`) and check it. Python still makes the maps, since NumPy and SciPy
generate the terrain and pick the preset trips, and hands them over directly or as a map file.

```bash
pip install pybind11
cmake -S cpp -B cpp/build
cmake --build cpp/build
ctest --test-dir cpp/build
cpp/build/robotnav route maps/desert.map --preset 19
python main.py parity
```

`maps/` holds the three maps of the live demo (`python main.py export` writes them), so the tool runs
without Python too. `python main.py parity` compares the two on every one of the 60 preset trips, with
`==` and no tolerance:

| Compared | Count | Identical |
|---|---|---|
| Drive time of every move on every map | 217,740 | all |
| Planner runs: the route, every cell searched (in order), the frontier peak, the drive time | 360 | all |
| Route statistics (distance, climb, rough ground) | 360 | all |
| D\* Lite drives: every step's news, work and plan, the cells sensed, the time (each sensor range, each prior knowledge, roadblocks) | 300 | all |
| Airspaces: the free cells and which ones each tower sees | 3 | all |
| Flights, stealth and direct | 120 | all |

And how much faster it is (both on the same machine, all 60 trips, each side timing its own searches):

| | Python | C++ | Faster |
|---|---|---|---|
| Five planners and the shortest route (360 searches) | 13.1 s | 0.19 s | 68× |
| D\* Lite drives, A\* baseline included (300) | 73.7 s | 2.7 s | 27× |
| Air routes, stealth and direct (120) | 52.3 s | 0.79 s | 66× |

Getting the very same bits takes more than the same algorithm. Both sides do the same operations in
the same order (`sqrt(run² + rise²)` rather than `hypot`, times added up left to right), pick the
same neighbour on ties, and the build turns off fused multiply-add, which compilers otherwise use on
Apple Silicon and with `-march=native`. With it on, 51 of the 360 planner times changed in their last
bits and D\* Lite searched a different number of cells on half the drives. [cpp/README.md](cpp/README.md)
has the details, the layout and the commands.

### Monte Carlo on a thread pool

The console's trials are in the C++ core too (`cpp/src/sensing.cpp`): the towers' detection field, the
plans that pay for hazard, and a plan run thousands of times with the towers' looks left to chance.
For the tank, half the runs meet a roadblock and it plans again from where it notices it, so a trial
is mostly a fresh A\* search. `monte_carlo` spreads the trials over a small thread pool
(`cpp/include/robotnav/thread_pool.hpp`: worker threads on one queue).

```bash
./cpp/build/robotnav mc maps/grassland.map --preset 3 --trials 200000
./cpp/build/robotnav mc-bench maps/grassland.map maps/desert.map maps/island.map
```

```
Grassland (seed 3): tank (43, 71) -> (15, 27), paying 4 s per unit of hazard
  plan      1:21, hazard 0.166: detected with probability 15.3%
  200,000 trials on 2 threads in 6602 ms (30,294 trials a second), seed 20261111
  detected   15.3%  (95% interval 15.1% to 15.5%)   without a roadblock; the plan says 15.3%
  tracked     0.4%  (95% interval 0.3% to 0.4%)   two detections within 4 s
  roadblock in 99,978 trials, no way past in 0
  succeeds   84.7%  (95% interval 84.5% to 84.8%)   arrives undetected; mean time 1:21
```

**The same answer on any number of threads.** Every trial draws from its own random stream, set by
the seed and the trial's number, and the results are added up in a fixed order. So one thread and
sixty-four give the same counts and the same sum of times, bit for bit; the unit tests and
`mc-bench` check it on every run. `mc-bench` runs the tank's plan on all 20 preset trips of a map.
On the build machines (GitHub's runners, from the CI log; trials a second on the grassland):

| Machine | 1 thread | 2 threads | all threads | Speed-up |
|---|---:|---:|---:|---:|
| Linux ARM64, 4 cores | 15,200 | 30,200 | 56,700 (4) | 3.7× |
| Linux x86-64, 2 cores × 2 threads | 11,900 | 23,600 | 34,900 (4) | 2.9× |
| macOS ARM64, 3 cores | 10,200 | 18,700 | 28,700 (3) | 2.8× |

Two real cores double the speed; the two extra hyperthreads of the x86-64 runner add half as much again.

**Where the time went.** A profile (`valgrind --tool=callgrind`) of the first version put 80% of a
run in the tank's re-plan: working out each move's drive time again (a square root, two divisions and
the grade check per move), and more in allocating and clearing the search's arrays. `risk_drive`
now reads each move's time from a table built once per map and keeps its arrays from one search to
the next, marking a cell as "touched in this search" with a stamp instead of clearing. That cut the
instructions per trial by a third and the time by 22 to 30%, and it returns exactly the route the
planners' shared search returns (`risk_drive_reference`; the tests compare them on every trip, with
and without a closed cell). What's left is the search itself, about a third of it in the heap. A
better estimate of the distance to go would search far fewer cells, but it could break ties between
equal routes differently, so it stays out until that can be shown not to change a result.

**Checked against plain Python.** `robotnav/sensing.py` has the same field, the same plans and the
same trial in a few dozen lines of Python. `tests/test_cpp.py` compares the C++ with it: every cell
of the field to the last bit, the risk-weighted routes cell for cell, and trials one by one (roadblock
met, detected, tracked, seconds).

### The same core in the browser: WebAssembly

`tools/build_wasm.sh` compiles the same sources to WebAssembly with wasi-sdk (no threads, no
exceptions, still `-ffp-contract=off`): `robotnav/assets/robotnav_core.wasm`, 316 KB, carried inside
the page. `node cpp/wasm/test.mjs` loads the three map files into it and compares its digest with
`cpp/tests/golden.digest`: every result on every preset trip is the same **byte for byte** as the
native builds, so the routes agree across x86-64, ARM64 and WebAssembly. CI runs that test on the
committed file and on a fresh build.

In the page the console runs its Monte Carlo trials in this core: 20,000 of them in the time the
JavaScript takes for 1,000, which narrows the 95% interval about four and a half times. The
JavaScript version stays as the fallback and as an independent check. The browser test compares the
two in the page itself: the core's A\* gives the page's own routes and times on all 20 trips to the
last bit, the same risk-weighted plans, and the same trials one for one (the drone's first 1,000, and
600 of the tank's with roadblocks and re-plans).

## Python, C++ and the browser give identical answers

Driving a route can't wait for Python, so the browser runs the five planners and the shortest
route too: a line-for-line port with the same neighbour order, costs, heuristic and heap
tie-breaking. A headless-browser test ran 90 random start/finish pairs across the three maps, with
all six searches on each: every route was identical cell for cell, every planner searched exactly
as many cells as in Python, and every drive time was identical. All 60 preset lines embedded in the
viewer are identical to the browser's own A* path, with the same time. D\* Lite and the air route are
checked the same way (see above), and the C++ core matches Python on all of it (see
[The C++ core](#the-c-core)). Every way of setting a start and finish (clicks, typed
positions, flag drags with mouse and touch, swapping) was checked the same way: after each one, the
browser's six routes matched Python's cell for cell, and `main.py route` printed the same times.
Hand-drawn routes are scored by the same rules in both (`robotnav.terrain.evaluate_route`).

### Checked on every push, on x86-64 and ARM64

GitHub Actions (`.github/workflows/ci.yml`) builds the C++ core on every push with four compilers on two
processor families: GCC and Clang on Linux x86-64, GCC on Linux ARM64, Apple Clang on macOS ARM64 and MSVC
on Windows. Each build runs the unit tests and a **golden check**: `robotnav digest` prints every result on
every preset trip of the three maps as its exact 64 bits (times) and a hash (routes and search order), and
the output must equal `cpp/tests/golden.digest`, made on x86-64 Linux, byte for byte. So an ARM64 build
gives the same bits as an x86-64 one, not merely close ones. Where Python is set up, the job also runs
`python main.py parity` on that machine; the Linux GCC job runs the Python tests; and one more job repeats
the C++ tests under AddressSanitizer and UndefinedBehaviorSanitizer.

## Why three.js, and not CesiumJS

CesiumJS is the usual choice for geospatial work: a WGS84 globe, streamed real-world terrain and imagery, and
geographic coordinates done right. It was weighed for BRUBUS and not adopted, because nothing here needs it yet:

- **Coordinates and terrain.** The three maps are generated 96 × 96 m terrains in local metres; they have no latitude,
  longitude or datum, so there are no coordinate transformations for Cesium to get right, and no real elevation or
  imagery for it to stream.
- **Paths and vehicles.** The routes draped on the ground, Bruce's running gear, the tiltrotors and the overlays are
  custom three.js work that Cesium would not improve; with both, the page would run two renderers and keep two
  cameras in step.
- **Speed and size.** The page holds the display's frame rate with the physics at 0.3 ms a frame or less, as one
  self-contained file. Cesium would add a large library and its own render loop to that.
- **The page is plain HTML and three.js r128**, with no React; a React port was tried and dropped because it looked
  worse.

What would change the answer: running BRUBUS on real places (a real elevation model and imagery, missions given in
latitude and longitude). Then Cesium would carry the globe, the terrain and the imagery, and three.js would keep the
vehicles and the effects, with the planners working on a local grid cut from the real terrain.

## Layout

| File | What it does |
|---|---|
| `robotnav/terrain.py` | Height maps, drive-time model, the three themed maps (`make_map`) and the desert's oases, `plan_pair`, `shortest_route`, `preset_routes`, `evaluate_route` |
| `robotnav/algorithms.py` | BFS, Dijkstra, A*, Weighted A*, Greedy — one shared priority-queue engine |
| `robotnav/replan.py` | Driving with a limited sensor: D\* Lite, the rover's belief about the terrain, roadblocks, and the A\*-from-scratch comparison |
| `robotnav/airspace.py` | The air route: flight levels, watchtowers and their lines of sight, the stealth and direct flights |
| `robotnav/nav.py` | Flying without GPS: the sensors' errors, the marginalized particle filter and the Kalman baseline, the alarm, the autopilot and the landing, the wider berth, waking up lost |
| `robotnav/nav_study.py`, `robotnav/assets/nav.card.json` | The study behind its settings and the README's numbers, and its card: the values tried, the validation and test maps' results |
| `robotnav/nav.js` | The page's flights without GPS: runs the C++ core's WebAssembly build in a Web Worker and plays a flight back by the clock; `tools/nav_check.js` runs it under Node for the tests |
| `robotnav/limits.py` | Motion limits: the limits, the drone's table of moves and its lattice search, Bruce's search over cells and headings with his corners and speeds, and today's routes given the same limits |
| `robotnav/limits_study.py`, `robotnav/assets/limits.card.json` | The study behind the berth and the moves, and its card: the values tried, the test maps' results, and the viewer's trips flown as the page flies them |
| `robotnav/limits.js` | The page's side: rebuilds a flight or a drive from its moves, and runs the C++ core's WebAssembly build in a Web Worker for any other trip; `tools/limits_page_check.js` runs it under Node for the tests, and `tools/limits_check.js` times the WebAssembly build |
| `robotnav/limits_page.py`, `robotnav/assets/limits.routes.json` | The 60 preset paths' routes within the limits, which the page carries |
| `robotnav/sensing.py` | How the towers detect, for the operator console: the chance per look against range (Swerling 1), hazard and route risk, the first tracker's extended Kalman filter, Wilson's interval; the page takes its constants from here |
| `robotnav/tracking.py` | The towers' tracker: converted-measurement Kalman filters, gating, global nearest neighbour assignment, confirming by count or by score; the missions, false alarms, oracle and GOSPA it is scored with, and the screen that chose its settings |
| `robotnav/radar.py` | The towers as radars: the FMCW echoes, the beams, the range and Doppler processing, CA-CFAR and peak grouping, ground, tree and rain clutter, the maths built from + − × ÷ and √, SplitMix64, the Monte Carlo study and the tracker study on radar detections, and the settings the page reads |
| `robotnav/radar.js` | The page's radar: runs the C++ core's WebAssembly build in a Web Worker, keys each look from the mission's seed, hands the looks back in the order asked; `tools/radar_check.js` runs it under Node with a worker made slow on purpose |
| `robotnav/assets/radar.card.json` | The radar's card: the Monte Carlo study's figures and the tracker study on radar detections |
| `robotnav/tracker.js` | The tracker's port, inlined in the page for the console; `tools/track_check.js` runs it under Node for the tests |
| `robotnav/dynamics.js` | How Bruce and the drones move (display only): Bruce's suspension, tracks and soils, the tiltrotor and its autopilot, take-off and landing, the wind (shear and Dryden turbulence); plain numbers, no three.js, inlined in the page |
| `tools/dynamics_check.js` | Runs `dynamics.js` under Node on cases from `tests/test_dynamics.py`: the physics checks, every preset route and air route, the wind's statistics, the same states at any frame rate |
| `robotnav/tiplights.js` | The drones' green rotor tip lights (display only): a ring on each rotor that grows with its speed, a soft glow and a wash on the ground below; inlined in the page |
| `tools/tiplights_check.js` | Runs `tiplights.js` under Node on cases from `tests/test_tiplights.py`: each ring against its rotor at every nacelle angle, the spin-up, the glow in each weather, the G key |
| `robotnav/scene3d.py` | Exports the three maps and their preset paths into the self-contained viewer (and the live demo page, with link previews), with Bruce's learned networks and the hidden world for the AI mode, and his camera's models, lights and constants for the camera mode |
| `robotnav/intro_art.py` | The intro's art: draws the sonar backdrop (range rings, bearing lines and a tick every 5 degrees, in the badge's olive on near-black) as SVG and inlines the badge |
| `tools/shark_logo.py` | Prepares the badge (`robotnav/assets/logo.webp`) from the logo's artwork: clears its black ground so the backdrop shows around it, and saves a 900 px WebP |
| `robotnav/viewer3d.html` | Three.js viewer: maps, sky, water, contour lines, palms and trees, planners, D\* Lite and the air route in the browser, watching the search, the sensor drive, the drone and its watchtowers, the operator console (entities, tasking, timeline, report, command bar), the AI mode (Bruce's network and the hidden world, ported from Python digit for digit), the camera mode (his camera, a model's labels and his map as he drives), MIL-STD-2525 symbols and callsign tags, preset paths, picking, drawing, drone camera and its compass and altitude read-outs, the tank, the tour, links to a view, the frame-rate benchmark |
| `robotnav/eyes.js` | The camera mode's engine (stage 4b), inlined in the page and run in a Web Worker: the camera, the three models, the map built from what he sees, and D\* Lite, ported from Python; `tools/eyes_check.js` runs it under Node for the tests |
| `cpp/` | The C++ core: planners, D\* Lite, the air route, the detection field and Monte Carlo trials on a thread pool, the towers' radar (`cpp/src/radar.cpp`), flying without GPS (`cpp/src/nav.cpp`), motion limits (`cpp/src/limits.cpp`), map files, the `robotnav` tool, unit tests, the pybind11 module and the WebAssembly build (`cpp/wasm/`, `tools/build_wasm.sh`) ([cpp/README.md](cpp/README.md)) |
| `robotnav/learn/` | The learning work: the labels (true time to the goal, A\* with a table of estimates, re-expanding A\*), the data set, the baseline, the network's features and inference (`features.py`, `model.py`), training with PyTorch (`train.py`), the benchmark (`evaluate.py`), stage 3's learned terrain speeds (`speeds.py`: the hidden true world, the driving logs, the network and the study), and stage 4's seeing (`camera.py`: the camera and its exact labels; `vision.py`: the frames, the colour and classic baselines, the U-Net and its NumPy inference, the map built from what he sees, the drives and the study; `rng.py`: NumPy's random numbers written out, which the page's camera noise follows; `heights.py`: stage 4g's guess for the ground he hasn't seen, from the heights round each cell; `fill.py`: stage 4h's network that fills it in from his whole map so far, its partial maps and fresh training maps) |
| `robotnav/landmarks.py` | A\* with landmarks (ALT): the landmarks, their fields, the lower bound and the search |
| `robotnav/assets/heuristic.txt`, `speeds*.txt`, `vision.npz`, `heights.npz`, `fill.npz` | The trained networks, with model cards: the A\* estimate, and Bruce's learned speeds (plain text, exact doubles; stage 3c's after 10, 30, 100 and 300 trips, and stage 3's for comparison), stage 4's three ways of labelling a pixel (the network's weights as 32-bit floats, with the frame they are checked on), stage 4g's three guesses from the heights and stage 4h's three fill-in networks (32-bit weights); `normal-tables.json` is NumPy's ziggurat tables, for the page's camera noise |
| `robotnav/assets/tracking.card.json` | The tracker's card: the settings screened, the validation finals and both passes of the choice, the chosen settings and the test missions' scores |
| `tools/learn_figure.py` | Draws the learning section's four pictures: the labels and the search, the benchmark, the learning curve, and what the camera sees and what it is worth |
| `robotnav/assign.py` | Who goes where: the Hungarian method for a survey's assignment, and the nearest-first rule it is compared with |
| `robotnav/cpp.py`, `parity.py`, `mapfile.py` | Run the C++ core from Python, compare it with the reference, and write the map files it reads |
| `maps/` | The live demo's three maps as map files, for the C++ tool |
| `docs/` | The live demo served by GitHub Pages (`index.html`, built by `python main.py course`), its preview image, and the README's pictures |
| `robotnav/terrain_bench.py` | Sweeps hill height, slope limit and obstacle density |
| `robotnav/grid.py`, `visualize.py`, `benchmark.py` | Original 2D grid world, plots and benchmark |
| `tests/` | 575 checks: motion limits (every move and whole trips within the limits, the searches against ones without an estimate, the C++ core and its WebAssembly build to the last bit, the physics flying a dozen plans, the shipped routes, the page's playback and its switch in a browser), flying without GPS (the drift's formula, the filters against the bound, the alarm, the wider berth, waking up lost, the C++ core, its WebAssembly build and the page's flights to the last bit, the playback at 30 and 144 fps), the rotor tip lights (each ring on its rotor's axis at the tip radius for every nacelle angle, dark with the rotors stopped, the G key), the towers' radar (false alarms and detection within their intervals, a mover found within half a bin, two resolved, clutter cancelled, the blind speed, the same looks from the same seed, the C++ core and its WebAssembly build to the last bit, the tracker on its detections, the card, the page's switch and panel, a slow worker that loses no look, the card), the motion layer (Bruce's sag, settling, slopes and track speeds, his wheels on every preset route, a drone's hover and steady wind, every air route in every weather, Dryden's statistics, the same states at 30 and 144 fps, and nothing measured changed), the towers' tracker (assignment, confirming and dropping, GOSPA, repeatable missions, the page's port bit for bit, the card), stage 4's camera (rays against a fine march, labels against the map, a flat field against geometry) and seeing (the frames reproducible, what a pixel can be, the belief and the fields it spreads to, drives that get there, the committed network to the last bit), stage 4c's obstacles from the camera (where they meet the ground, a mark's price, drives that see them coming), stage 4d's turning camera (where it can look, each rule's headings), stage 4e's wider lens (the 90° frame its middle, byte for byte; drives that see more), stage 4f's value rule (the routes nearly as quick as his, against two plain searches, cell for cell), stage 4g's guess from the heights (the features on known shapes, the committed networks' guesses, a belief with a guess for every cell, drives with each prior), stage 4h's fill-in network (its convolutions' order to the last bit, PyTorch's network, partial maps like a drive's, fresh maps never from validation or test, the committed networks, a belief filled in near what he knows, drives with it), the page's camera mode against Python under Node (frames byte for byte, the network to the last bit, drives step for step, camera obstacles, every turning rule, the value rule's band cell for cell, wider lenses, the heights' guesses and the fill-in network's probabilities bit for bit too), the tour's camera stop, and NumPy's random numbers step by step, Bruce's learned speeds (the move tables against the planners, the true world, exploring, choosing the network's size, the committed networks' accuracy and routes, and the copies the viewer carries, weight for weight), landmarks (never too high, consistent, the quickest route), the network (its file, its accuracy on fresh maps, the capped search's promise), the learning data's exact labels and split by map, optimality on every map, the shortest route, all 20 presets per map, the desert's oases, grade limit, water, route rules, D\* Lite (legal routes, optimal repairs, roadblocks), the air route (towers, lines of sight, hiding behind a ridge), the C++ core against Python, map rebuilds, the command line, the page head and link previews, the survey's assignment against every pairing, the console look (fonts, map symbols, tags, read-outs), the intro's flag and logo |

## Findings

Over each map's 20 preset paths (seed 3), how much longer each approach takes than A*
(median, and the worst case). A* and Dijkstra always tie for the quickest time.

| Map | Weighted A* | Greedy | BFS | Shortest route |
|---|---|---|---|---|
| Grassland | +8% (up to +22%) | +38% (up to +65%) | +27% (up to +52%) | +29% (up to +48%) |
| Desert | +9% (up to +34%) | +56% (up to +86%) | +47% (up to +100%) | +42% (up to +82%) |
| Island | +6% (up to +40%) | +32% (up to +79%) | +28% (up to +66%) | +27% (up to +61%) |

A* searched a median of 950–2,100 cells per route, Dijkstra 3,200–6,300, Weighted A* 160–320 and
Greedy 50–70.

- **Reading the hills matters most in the desert**: soft sand on the dune crests, steep slip faces
  and the oases make the hill-blind shortest route take a median 42% longer, and up to 82% longer.
- **Short isn't quick**: on these routes the shortest route always loses to A*, though it drives
  fewer metres.
- **Greedy** heads straight for the goal and often ends up slower than even the hill-blind
  shortest route. In the desert it once took 1.9× the optimal time.
- **Weighted A\*** is the best trade-off: usually within 6–9% of the optimum while searching about
  a sixth of A*'s cells or fewer.

From the terrain benchmark (64 m courses, 12 trials per level):

- **A\*** always matched Dijkstra's optimal time while searching about 3× fewer cells.
- **Its advantage shrinks on taller hills**: A* searched ~1,100 cells at 4 m hills but ~2,800 at
  20 m, because flat distance underestimates climbing time more as hills grow.
- **Hills limit reachability more than obstacles**: only a third of courses with 20 m hills
  were drivable at a 60% grade limit, while even "very dense" rocks and trees left every course drivable.

Driving with a limited sensor (`python main.py explore-bench`: every preset path, knowing nothing
beforehand). Time lost is the extra drive time over A\* with the whole map known; the last column is
how many times more cells A\* would have searched, planning again from scratch each time the plan
broke, than D\* Lite expanded (medians):

| Map | Sensor | Time lost | Worst | Re-plans | A\* again ÷ D\* Lite |
|---|---|---|---|---|---|
| Grassland | 5 m | +25% | +54% | 66 | 1.84× |
| | 10 m | +8% | +40% | 57 | 0.89× |
| | 20 m | +1% | +8% | 42 | 0.51× |
| Desert | 5 m | +38% | +139% | 92 | 2.51× |
| | 10 m | +10% | +105% | 73 | 1.18× |
| | 20 m | +3% | +36% | 52 | 0.53× |
| Island | 5 m | +23% | +119% | 47 | 1.40× |
| | 10 m | +4% | +76% | 41 | 0.72× |
| | 20 m | +0% | +12% | 30 | 0.45× |

- **Not knowing costs time**: with a 5 m sensor the rover's routes take a median 23–38% longer
  than with the whole map, and over twice as long in the worst case, when it explores a dead end
  between dunes or along the coast. At 20 m it's within 3%.
- **D\* Lite pays off when the sensor is short**: at 5 m it does 1.4–2.5× less work than planning
  again from scratch. At 20 m, planning from scratch is about twice as cheap. Each step reveals a
  ring of cells at the edge of the sensor's reach. D\* Lite searches backwards from the finish, so
  it has to repair the cost of every cell between the rover and that ring, an area that grows with
  the square of the range. A\* over unknown ground, assumed flat, heads almost straight for the
  finish and searches little. D\* Lite is built for robots that see little and re-plan often.

The air route, over each map's 20 preset trips (medians; `python main.py fly` for one trip):

| Map | Direct flight in sight | Stealth flight in sight | Stealth's extra flight time |
|---|---|---|---|
| Grassland | 6.9 s | 0.1 s (unseen on 10 of 20 trips) | +33% (up to +225%) |
| Desert | 9.4 s | 4.3 s | +21% (up to +89%) |
| Island | 9.4 s | 2.9 s | +51% (up to +269%) |

- **Hills hide best**: the grassland's rolling hills cut the time in sight by a median 98%. The
  desert's low dunes hide less, so the stealth route only about halves it, and on the island, with
  its open coast, hiding costs half as much flight time again.
- **Some exposure can't be avoided**: when a tower sees the start or the finish itself, the stealth
  route can only keep that stretch short.

## Ideas for next steps

- Two side beams for the drone's laser when it flies without GPS: three strips of ground instead of one should fix its
  position much faster, but the map's errors under the beams are related, so the claimed uncertainty needs work first
- Air routes that prefer ground worth measuring, so a flight without GPS passes over hills rather than flat sand or sea
- Flying without GPS in the operator console, with several drones and the risk of getting lost in the plans
- Weather in planning: the radar sees the storm's rain, but the planners' risk, the camera and the drones still don't
  (haze cutting the camera's view, wind slowing the drones)
- An ordered-statistic CFAR or a clutter map for the radar, for rain with a narrow spread of speeds and for two
  movers a few speed bins apart
- Wind-aware air routes: plan the flights with the wind's cost as well as the drone's limits, so a storm's headwind is
  avoided rather than fought
- Motion limits together with flying without GPS: a plan the drone can hold, with the wider berth its position error needs
- Motion limits in the operator console, so its three plans and their risk are for routes the vehicles can really take
- Wrap the C++ planners as a ROS 2 Nav2 planner plugin
- Moving obstacles, and a rover sensor blocked by hills (the towers already use line of sight)
- Teaching the fill-in network on the maps real drives leave (the camera loses ground behind crests and trees, not at
  random, as the partial maps it learned from do), so it pays with the best labels too, on the island most; and
  finding out why better labels didn't pay in the desert (colour alone is quicker there than the network)
- Obstacles from the camera at range: beyond 10 m it finds few of the trees and rocks it shows (a pixel row covers
  metres of ground there), so the trees behind a forest's edge and far rocks still wait for the sensor
- Exploring by what a sort of move could change in his plans, not only by how rarely he has driven it
- Bruce's learned speeds in the viewer: the route he believes in against the one the true world rewards
- Landmarks in the browser, so the viewer's race and the console plan with them too
