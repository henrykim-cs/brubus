// robotnav_cpp: the C++ core as a Python module (pybind11). robotnav/cpp.py wraps it so a Terrain goes in and the
// Python reference's own result types come out, which is how the tests compare the two number for number.
#include <array>
#include <complex>

#include <pybind11/complex.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "robotnav/airspace.hpp"
#include "robotnav/fields.hpp"
#include "robotnav/landmarks.hpp"
#include "robotnav/learned.hpp"
#include "robotnav/limits.hpp"
#include "robotnav/mapio.hpp"
#include "robotnav/nav.hpp"
#include "robotnav/planners.hpp"
#include "robotnav/radar.hpp"
#include "robotnav/replan.hpp"
#include "robotnav/digest.hpp"
#include "robotnav/sensing.hpp"
#include "robotnav/thread_pool.hpp"

namespace py = pybind11;
using namespace robotnav;

namespace {

using Grid2D = py::array_t<double, py::array::c_style | py::array::forcecast>;
using Ints2D = py::array_t<int, py::array::c_style | py::array::forcecast>;

template <class T>
std::vector<T> flat(const py::array_t<T, py::array::c_style | py::array::forcecast>& a, int rows, int cols,
                    const char* what) {
    if (a.ndim() != 2 || a.shape(0) != rows || a.shape(1) != cols)
        throw std::invalid_argument(std::string(what) + " must be a rows x cols array");
    return std::vector<T>(a.data(), a.data() + a.size());
}

template <class T>
py::array_t<T> grid(const std::vector<T>& v, std::vector<py::ssize_t> shape) {
    py::array_t<T> out(shape);
    std::copy(v.begin(), v.end(), out.mutable_data());
    return out;
}

py::array_t<bool> bool_grid(const std::vector<char>& v, std::vector<py::ssize_t> shape) {
    py::array_t<bool> out(shape);
    bool* d = out.mutable_data();
    for (std::size_t i = 0; i < v.size(); ++i) d[i] = v[i] != 0;
    return out;
}

}  // namespace

PYBIND11_MODULE(robotnav_cpp, mod) {
    mod.doc() = "Robot obstacle navigation: the route-deciding core in C++ (planners, D* Lite, the air route).";

    py::class_<Pond>(mod, "Pond")
        .def(py::init([](double level, std::vector<int> cells) { return Pond{level, std::move(cells)}; }),
             py::arg("level"), py::arg("cells"))
        .def_readwrite("level", &Pond::level)
        .def_readwrite("cells", &Pond::cells);

    py::class_<Preset>(mod, "Preset")
        .def(py::init([](int start, int goal, std::string name) { return Preset{start, goal, std::move(name)}; }),
             py::arg("start"), py::arg("goal"), py::arg("name") = "")
        .def_readwrite("start", &Preset::start)
        .def_readwrite("goal", &Preset::goal)
        .def_readwrite("name", &Preset::name);

    py::class_<Map>(mod, "Map", "A map and its drive-time model. Cells are flat indices, row * cols + col.")
        .def(py::init<>())
        .def("set_grids",
             [](Map& m, const Grid2D& height, const Ints2D& surface, const Ints2D& obstacle) {
                 if (height.ndim() != 2) throw std::invalid_argument("height must be a 2-D array");
                 m.rows = static_cast<int>(height.shape(0));
                 m.cols = static_cast<int>(height.shape(1));
                 m.height = flat<double>(height, m.rows, m.cols, "height");
                 m.surface = flat<int>(surface, m.rows, m.cols, "surface");
                 m.obstacle = flat<int>(obstacle, m.rows, m.cols, "obstacle");
             },
             py::arg("height"), py::arg("surface"), py::arg("obstacle"))
        .def_readwrite("theme", &Map::theme)
        .def_readwrite("seed", &Map::seed)
        .def_readonly("rows", &Map::rows)
        .def_readonly("cols", &Map::cols)
        .def_readwrite("cell", &Map::cell)
        .def_readwrite("max_grade", &Map::max_grade)
        .def_readwrite("uphill", &Map::uphill)
        .def_readwrite("short_tie", &Map::short_tie)
        .def_readwrite("surface_cost", &Map::surface_cost)
        .def_readwrite("surface_names", &Map::surface_names)
        .def_readwrite("sea", &Map::sea)
        .def_readwrite("ponds", &Map::ponds)
        .def_readwrite("start", &Map::start)
        .def_readwrite("goal", &Map::goal)
        .def_readwrite("presets", &Map::presets)
        .def_property_readonly("height", [](const Map& m) { return grid(m.height, {m.rows, m.cols}); })
        .def_property_readonly("surface", [](const Map& m) { return grid(m.surface, {m.rows, m.cols}); })
        .def_property_readonly("obstacle", [](const Map& m) { return grid(m.obstacle, {m.rows, m.cols}); })
        .def("edge_cost", [](const Map& m, int a, int b) -> py::object {
                 const double c = m.edge_cost(a, b);
                 return c < 0 ? py::object(py::none()) : py::object(py::float_(c));
             }, "Seconds to drive a -> b, or None if steeper than the grade limit.")
        .def("heuristic", &Map::heuristic)
        .def("path_cost", &Map::path_cost)
        .def("water_levels", [](const Map& m) { return grid(m.water_levels(), {m.rows, m.cols}); });

    py::class_<SearchResult>(mod, "SearchResult")
        .def_readonly("algorithm", &SearchResult::algorithm)
        .def_readonly("path", &SearchResult::path)
        .def_readonly("cost", &SearchResult::cost)
        .def_readonly("nodes_expanded", &SearchResult::nodes_expanded)
        .def_readonly("max_frontier", &SearchResult::max_frontier)
        .def_readonly("runtime_ms", &SearchResult::runtime_ms)
        .def_readonly("explored", &SearchResult::explored)
        .def_property_readonly("found", &SearchResult::found);

    const auto release = py::call_guard<py::gil_scoped_release>();
    mod.def("bfs", &bfs, py::arg("map"), py::arg("start"), py::arg("goal"), release);
    mod.def("dijkstra", &dijkstra, py::arg("map"), py::arg("start"), py::arg("goal"), release);
    mod.def("astar", &astar, py::arg("map"), py::arg("start"), py::arg("goal"), release);
    mod.def("weighted_astar", &weighted_astar, py::arg("map"), py::arg("start"), py::arg("goal"), py::arg("w") = 2.0,
            release);
    mod.def("greedy", &greedy, py::arg("map"), py::arg("start"), py::arg("goal"), release);
    mod.def("shortest_route", &shortest_route, py::arg("map"), py::arg("start"), py::arg("goal"), release);
    mod.def("plan_pair", &plan_pair, py::arg("map"), py::arg("start"), py::arg("goal"), release,
            "BFS, Dijkstra, A*, Weighted A* and Greedy from start to goal.");
    mod.def("cost_to_go",
            [](const Map& m, int goal) {
                std::vector<double> d;
                {
                    py::gil_scoped_release unlocked;
                    d = cost_to_go(m, goal);
                }
                return grid(d, {m.rows, m.cols});
            },
            py::arg("map"), py::arg("goal"), "Fewest seconds from every cell to the goal (inf where it can't be reached).");
    mod.def("astar_table",
            [](const Map& m, int start, int goal, const Grid2D& h, double w, const std::string& name) {
                const std::vector<double> table = flat<double>(h, m.rows, m.cols, "h");
                py::gil_scoped_release unlocked;
                return astar_table(m, start, goal, table, w, name);
            },
            py::arg("map"), py::arg("start"), py::arg("goal"), py::arg("h"), py::arg("w") = 1.0, py::arg("name") = "A* (table)",
            "A* with h[row, col] as the estimate of the time left (times w).");
    mod.def("octile_table", [](const Map& m, int goal) { return grid(octile_table(m, goal), {m.rows, m.cols}); },
            py::arg("map"), py::arg("goal"));
    using Costs = py::array_t<double, py::array::c_style | py::array::forcecast>;
    auto costs_of = [](const Map& m, const Costs& c) {
        if (c.ndim() != 2 || c.shape(0) != m.size() || c.shape(1) != 8)
            throw std::invalid_argument("move times must be a (rows * cols) x 8 array");
        return std::vector<double>(c.data(), c.data() + c.size());
    };
    mod.def("astar_costs",
            [costs_of](const Map& m, const Costs& c, int start, int goal, const std::string& name) {
                const std::vector<double> costs = costs_of(m, c);
                py::gil_scoped_release unlocked;
                return astar_costs(m, costs, start, goal, name);
            },
            py::arg("map"), py::arg("costs"), py::arg("start"), py::arg("goal"), py::arg("name") = "A* (move times)");
    mod.def("cost_to_go_costs",
            [costs_of](const Map& m, const Costs& c, int goal) {
                const std::vector<double> costs = costs_of(m, c);
                std::vector<double> d;
                {
                    py::gil_scoped_release unlocked;
                    d = cost_to_go_costs(m, costs, goal);
                }
                return grid(d, {m.rows, m.cols});
            },
            py::arg("map"), py::arg("costs"), py::arg("goal"));
    mod.def("route_time", [costs_of](const Map& m, const Costs& c, const std::vector<int>& path) {
                return route_time(m, costs_of(m, c), path); },
            py::arg("map"), py::arg("costs"), py::arg("path"));

    py::class_<Heuristic>(mod, "Heuristic", "The learned estimate of the time left to the goal (robotnav/assets/heuristic.txt).")
        .def(py::init([](const std::string& text) { return parse_heuristic(text); }), py::arg("text"))
        .def_readonly("note", &Heuristic::note)
        .def_property_readonly("sizes", [](const Heuristic& h) {
            std::vector<int> s{kFeatures};
            for (const Dense& L : h.layers) s.push_back(L.out);
            return s;
        })
        .def("estimate", &Heuristic::estimate, py::arg("map"), py::arg("cell"), py::arg("goal"))
        .def("output", [](const Heuristic& h, const std::vector<double>& x) {
            if (x.size() != static_cast<std::size_t>(kFeatures)) throw std::invalid_argument("expected 16 inputs");
            std::array<double, kFeatures> a{};
            std::copy(x.begin(), x.end(), a.begin());
            return h.output(a);
        });
    mod.attr("FEATURES") = kFeatures;
    mod.def("features",
            [](const Map& m, int goal, const std::vector<int>& cells) {
                py::array_t<double> x({static_cast<py::ssize_t>(cells.size()), static_cast<py::ssize_t>(kFeatures)});
                py::array_t<double> climb(static_cast<py::ssize_t>(cells.size()));
                double* xd = x.mutable_data();
                double* cd = climb.mutable_data();
                {
                    py::gil_scoped_release unlocked;
                    for (std::size_t i = 0; i < cells.size(); ++i) {
                        const Features f = features(m, cells[i], goal);
                        cd[i] = f.climb;
                        std::copy(f.x.begin(), f.x.end(), xd + i * kFeatures);
                    }
                }
                return py::make_tuple(x, climb);
            },
            py::arg("map"), py::arg("goal"), py::arg("cells"), "The network's inputs (n x 16) and the climb-aware estimate (n).");
    mod.def("learned_table",
            [](const Heuristic& h, const Map& m, int goal, double w) {
                std::vector<double> t;
                {
                    py::gil_scoped_release unlocked;
                    t = learned_table(h, m, goal, w);
                }
                return grid(t, {m.rows, m.cols});
            },
            py::arg("model"), py::arg("map"), py::arg("goal"), py::arg("w") = kInf);
    mod.def("astar_reopen",
            [](const Map& m, int start, int goal, const Grid2D& h, const std::string& name) {
                const std::vector<double> table = flat<double>(h, m.rows, m.cols, "h");
                py::gil_scoped_release unlocked;
                return astar_reopen(m, start, goal, table, name);
            },
            py::arg("map"), py::arg("start"), py::arg("goal"), py::arg("h"), py::arg("name") = "A* (re-expanding)");
    py::class_<Landmarks>(mod, "Landmarks", "A* with landmarks: the landmarks of one map and their fields.")
        .def_readonly("cells", &Landmarks::cells)
        .def_readonly("setup_ms", &Landmarks::setup_ms)
        .def_property_readonly("from_", [](const Landmarks& lm) {
            std::vector<double> flat_;
            for (const auto& f : lm.from) flat_.insert(flat_.end(), f.begin(), f.end());
            return grid(flat_, {static_cast<py::ssize_t>(lm.from.size()), static_cast<py::ssize_t>(lm.from.empty() ? 0 : lm.from[0].size())});
        })
        .def_property_readonly("to", [](const Landmarks& lm) {
            std::vector<double> flat_;
            for (const auto& f : lm.to) flat_.insert(flat_.end(), f.begin(), f.end());
            return grid(flat_, {static_cast<py::ssize_t>(lm.to.size()), static_cast<py::ssize_t>(lm.to.empty() ? 0 : lm.to[0].size())});
        });
    mod.def("cost_from", [](const Map& m, int source) { return grid(cost_from(m, source), {m.rows, m.cols}); },
            py::arg("map"), py::arg("source"));
    mod.def("largest_region", [](const Map& m) { return bool_grid(largest_region(m), {m.rows, m.cols}); }, py::arg("map"));
    mod.def("pick_landmarks", &pick_landmarks, py::arg("map"), py::arg("k") = 8, release);
    mod.def("landmark_table", [](const Map& m, const Landmarks& lm, int goal) { return grid(landmark_table(m, lm, goal), {m.rows, m.cols}); },
            py::arg("map"), py::arg("landmarks"), py::arg("goal"));
    mod.def("astar_landmarks", &astar_landmarks, py::arg("map"), py::arg("landmarks"), py::arg("start"), py::arg("goal"), release);
    mod.def("astar_learned", &astar_learned, py::arg("map"), py::arg("start"), py::arg("goal"), py::arg("model"),
            py::arg("w") = kInf, py::arg("name") = "A* (learned)", release);
    mod.def("path_stats", [](const Map& m, const std::vector<int>& path) {
        const PathStats s = path_stats(m, path);
        py::dict d;
        d["distance_m"] = s.distance_m;
        d["climb_m"] = s.climb_m;
        d["descent_m"] = s.descent_m;
        d["max_grade_pct"] = s.max_grade_pct;
        d["rough_m"] = s.rough_m;
        return d;
    }, py::arg("map"), py::arg("path"));

    py::class_<SensorStep>(mod, "SensorStep")
        .def_readonly("cell", &SensorStep::cell)
        .def_readonly("changed", &SensorStep::changed)
        .def_readonly("work", &SensorStep::work)
        .def_readonly("broke", &SensorStep::broke)
        .def_readonly("astar", &SensorStep::astar)
        .def_readonly("has_plan", &SensorStep::has_plan)
        .def_readonly("plan", &SensorStep::plan);

    py::class_<SensorRun>(mod, "SensorRun")
        .def_readonly("found", &SensorRun::found)
        .def_readonly("driven", &SensorRun::driven)
        .def_readonly("time", &SensorRun::time)
        .def_readonly("optimal", &SensorRun::optimal)
        .def_readonly("steps", &SensorRun::steps)
        .def_readonly("dstar_work", &SensorRun::dstar_work)
        .def_readonly("astar_work", &SensorRun::astar_work)
        .def_readonly("replans", &SensorRun::replans)
        .def_readonly("sensed", &SensorRun::sensed)
        .def_readonly("runtime_ms", &SensorRun::runtime_ms)
        .def_readonly("max_check_error", &SensorRun::max_check_error)
        .def_readonly("first_seen", &SensorRun::first_seen)
        .def_property_readonly("extra", &SensorRun::extra);

    mod.def("disk", &disk, py::arg("sensor_range"));
    mod.def("sensor_drive",
            [](const Map& m, int start, int goal, double sensor_range, const std::string& prior,
               const std::vector<std::pair<int, int>>& roadblocks, bool check, long max_steps) {
                std::vector<Roadblock> blocks;
                for (const auto& [cell, appears] : roadblocks) blocks.push_back({cell, appears});
                const Prior p = parse_prior(prior);
                py::gil_scoped_release unlocked;
                return sensor_drive(m, start, goal, sensor_range, p, blocks, check, max_steps);
            },
            py::arg("map"), py::arg("start"), py::arg("goal"), py::arg("sensor_range") = 10.0, py::arg("prior") = "none",
            py::arg("roadblocks") = std::vector<std::pair<int, int>>{}, py::arg("check") = false,
            py::arg("max_steps") = 0,
            "Drive seeing only sensor_range metres, re-planning with D* Lite. roadblocks: (cell, appears at step).");

    py::class_<Airspace>(mod, "Airspace")
        .def_readonly("towers", &Airspace::towers)
        .def_readonly("alt", &Airspace::alt)
        .def_readonly("eyes", &Airspace::eyes)
        .def_property_readonly("shape", [](const Airspace& a) { return py::make_tuple(a.L, a.R, a.C); })
        .def_property_readonly("free", [](const Airspace& a) { return bool_grid(a.free, {a.L, a.R, a.C}); })
        .def_property_readonly("seen", [](const Airspace& a) { return bool_grid(a.seen, {a.L, a.R, a.C}); })
        .def_property_readonly("top", [](const Airspace& a) { return grid(a.top, {a.R, a.C}); })
        .def("voxel", &Airspace::voxel, py::arg("cell"));

    py::class_<Flight>(mod, "Flight")
        .def_readonly("name", &Flight::name)
        .def_readonly("voxels", &Flight::voxels)
        .def_readonly("found", &Flight::found)
        .def_readonly("cost", &Flight::cost)
        .def_readonly("time", &Flight::time)
        .def_readonly("seen", &Flight::seen)
        .def_readonly("nodes", &Flight::nodes)
        .def_readonly("runtime_ms", &Flight::runtime_ms)
        .def_readonly("distance", &Flight::distance)
        .def_readonly("top", &Flight::top);

    mod.def("place_towers", &place_towers, py::arg("map"), py::arg("n") = AIR.towers, py::arg("spacing") = AIR.spacing);
    mod.def("make_airspace",
            [](const Map& m, std::optional<std::vector<std::pair<int, int>>> towers) {
                py::gil_scoped_release unlocked;
                return towers ? make_airspace(m, *towers) : make_airspace(m);
            },
            py::arg("map"), py::arg("towers") = py::none());
    mod.def("fly", py::overload_cast<const Airspace&, int, int, bool, bool>(&fly), py::arg("air"), py::arg("start"), py::arg("goal"), py::arg("stealth") = true,
            py::arg("heuristic") = true, release);
    mod.def("move_time", &move_time);

    // Sensing: the towers' detection field, plans that pay for hazard, and Monte Carlo trials on a thread pool.
    py::class_<Field>(mod, "Field", "Every place as the towers see it: a look's chance of detection, and the hazard.")
        .def_readonly("towers", &Field::T)
        .def_property_readonly("ground_pd", [](const Field& f) { return grid(f.ground_pd, {f.N, f.T}); })
        .def_property_readonly("ground_hazard", [](const Field& f) { return grid(f.ground_hazard, {f.N}); })
        .def_property_readonly("air_pd", [](const Field& f) { return grid(f.air_pd, {static_cast<py::ssize_t>(f.L) * f.N, f.T}); })
        .def_property_readonly("air_hazard", [](const Field& f) { return grid(f.air_hazard, {static_cast<py::ssize_t>(f.L) * f.N}); });
    py::class_<RiskRoute>(mod, "RiskRoute", "A route with its steps' times and its risk of detection.")
        .def_readonly("found", &RiskRoute::found)
        .def_readonly("air", &RiskRoute::air)
        .def_readonly("nodes", &RiskRoute::nodes)
        .def_readonly("step", &RiskRoute::step)
        .def_readonly("time", &RiskRoute::time)
        .def_readonly("hazard", &RiskRoute::hazard)
        .def_readonly("risk", &RiskRoute::risk)
        .def_readonly("searched", &RiskRoute::searched);
    mod.def("make_field", &make_field, py::arg("map"), py::arg("air"), release);
    mod.def("risk_drive", &risk_drive, py::arg("map"), py::arg("field"), py::arg("start"), py::arg("goal"), py::arg("w"),
            py::arg("avoid") = -1, release);
    mod.def("risk_drive_reference", &risk_drive_reference, py::arg("map"), py::arg("field"), py::arg("start"), py::arg("goal"),
            py::arg("w"), py::arg("avoid") = -1, release);
    mod.def("risk_flight", &risk_flight, py::arg("air"), py::arg("field"), py::arg("start"), py::arg("goal"), py::arg("w"), release);
    mod.def("route_from", &route_from, py::arg("map"), py::arg("air"), py::arg("field"), py::arg("is_air"), py::arg("nodes"));
    mod.def("run_trial",
            [](const Map& m, const Field& f, const RiskRoute& rt, double w, std::uint32_t seed, long number) {
                const Trial t = run_trial(m, f, rt, w, seed, number);
                return py::make_tuple(t.stuck, t.block, t.detected, t.tracked, t.time);
            },
            py::arg("map"), py::arg("field"), py::arg("route"), py::arg("w"), py::arg("seed"), py::arg("number"),
            "One run: (stuck, met a roadblock, detected, tracked, seconds).");
    mod.def("monte_carlo",
            [](const Map& m, const Field& f, const RiskRoute& rt, double w, long trials, std::uint32_t seed, double arrive_by, int threads) {
                McResult r;
                {
                    py::gil_scoped_release unlocked;
                    r = monte_carlo(m, f, rt, w, trials, seed, arrive_by, threads);
                }
                py::dict d;
                d["n"] = r.n; d["block"] = r.block; d["stuck"] = r.stuck; d["detected"] = r.detected; d["tracked"] = r.tracked;
                d["late"] = r.late; d["clean"] = r.clean; d["clean_detected"] = r.clean_detected; d["ok"] = r.ok; d["time_sum"] = r.time_sum;
                return d;
            },
            py::arg("map"), py::arg("field"), py::arg("route"), py::arg("w"), py::arg("trials"), py::arg("seed") = 20261111u,
            py::arg("arrive_by") = -1.0, py::arg("threads") = 1);
    mod.def("pd_at", &pd_at);
    mod.def("hazard_of", &hazard_of);
    mod.def("wilson", &wilson);
    mod.def("hardware_threads", &ThreadPool::hardware);
    mod.def("digest_text", &digest_text, py::arg("map"), release);
    mod.def("load_map", &load_map, py::arg("path"));
    mod.def("save_map", &save_map, py::arg("map"), py::arg("path"));

    py::dict air;
    air["levels"] = AIR.levels;
    air["dz"] = AIR.dz;
    air["clear"] = AIR.clear;
    air["tree"] = AIR.tree;
    air["rock"] = AIR.rock;
    air["towers"] = AIR.towers;
    air["spacing"] = AIR.spacing;
    air["eye"] = AIR.eye;
    air["sight"] = AIR.sight;
    air["speed"] = AIR.speed;
    air["climb"] = AIR.climb;
    air["exposure"] = AIR.exposure;
    mod.attr("AIR") = air;

    // the towers' radar (robotnav/radar.py's chain)
    auto rd = mod.def_submodule("radar", "The towers' FMCW radar: one look, from echoes to detections.");
    py::class_<radar::Tower>(rd, "Tower")
        .def(py::init([](double x, double y, double z, const std::vector<std::array<double, 5>>& sc) {
                 std::vector<radar::Scatterer> v;
                 for (const auto& q : sc) v.push_back({q[0], q[1], q[2], q[3], q[4]});
                 return radar::Tower(x, y, z, std::move(v));
             }),
             py::arg("x") = 0.0, py::arg("y") = 0.0, py::arg("z") = 0.0,
             py::arg("scatterers") = std::vector<std::array<double, 5>>{})
        .def_readonly("x", &radar::Tower::x)
        .def_readonly("y", &radar::Tower::y)
        .def_readonly("z", &radar::Tower::z)
        .def_property_readonly("scatterers", [](const radar::Tower& t) {
            std::vector<std::array<double, 5>> v;
            for (const auto& q : t.scatterers) v.push_back({q.dx, q.dy, q.dz, q.rcs, q.phase});
            return v;
        })
        .def_property_readonly("clutter", [](const radar::Tower& t) {
            py::array_t<std::complex<double>> a({4, radar::NB, radar::NS});
            auto* p = a.mutable_data();
            for (std::size_t i = 0; i < t.clr.size(); ++i) p[i] = {t.clr[i], t.cli[i]};
            return a;
        });
    rd.def("tower_of", &radar::tower_of, py::arg("map"), py::arg("airspace"), py::arg("n"));
    auto movers_of = [](const std::vector<std::vector<double>>& ms) {
        std::vector<radar::Mover> v;
        for (const auto& m : ms) {
            if (m.size() < 6) throw std::invalid_argument("a mover is (dx, dy, dz, vx, vy, vz[, rcs])");
            v.push_back({m[0], m[1], m[2], m[3], m[4], m[5], m.size() > 6 ? m[6] : 0.0});
        }
        return v;
    };
    auto det_dict = [](const radar::Detection& d) {
        py::dict o;
        o["panel"] = d.panel; o["rbin"] = d.rbin; o["dbin"] = d.dbin; o["beam"] = d.beam; o["power"] = d.power;
        o["thr"] = d.thr; o["snr"] = d.snr; o["range"] = d.range; o["speed"] = d.speed; o["psa"] = d.psa;
        o["pse"] = d.pse; o["bearing"] = d.bearing; o["rho"] = d.rho; o["elev"] = d.elev; o["x"] = d.x;
        o["y"] = d.y; o["z"] = d.z;
        return o;
    };
    rd.def("look",
           [movers_of, det_dict](const radar::Tower& t, const std::vector<std::vector<double>>& movers, std::uint64_t key,
                                 double rain, double wind, double sigma, const std::vector<int>& panels, bool keep,
                                 bool cancel) {
               radar::Look lk;
               {
                   py::gil_scoped_release nogil;
                   lk = radar::look(t, movers_of(movers), key, radar::Weather{rain, wind, sigma}, panels, keep, cancel);
               }
               py::dict out;
               py::list dets;
               for (const auto& d : lk.dets) dets.append(det_dict(d));
               out["dets"] = dets;
               out["hits"] = lk.hits;
               if (keep) {
                   const py::ssize_t P = static_cast<py::ssize_t>(panels.size());
                   out["power"] = grid(lk.power, {P, radar::NB, radar::NS, radar::NC});
                   out["thr"] = grid(lk.thr, {P, radar::NB, radar::NS, radar::NC});
               }
               return out;
           },
           py::arg("tower"), py::arg("movers"), py::arg("key"), py::arg("rain") = 0.0, py::arg("wind") = 0.0,
           py::arg("sigma") = -1.0, py::arg("panels") = std::vector<int>{0, 1, 2, 3}, py::arg("keep") = false,
           py::arg("cancel") = true);
    rd.def("batch",
           [movers_of, det_dict](const radar::Tower& t, const std::vector<std::vector<std::vector<double>>>& movers,
                                 const std::vector<std::uint64_t>& keys, double rain, double wind, double sigma,
                                 const std::vector<int>& panels, bool cancel, std::array<int, 4> probe, int threads) {
               std::vector<radar::Job> jobs(keys.size());
               for (std::size_t i = 0; i < keys.size(); ++i) {
                   jobs[i].movers = movers_of(movers.size() == 1 ? movers[0] : movers.at(i));
                   jobs[i].key = keys[i];
                   jobs[i].weather = {rain, wind, sigma};
                   jobs[i].panels = panels;
                   jobs[i].cancel = cancel;
                   jobs[i].probe = {probe[0], probe[1], probe[2], probe[3]};
               }
               std::vector<radar::Look> res;
               {
                   py::gil_scoped_release nogil;
                   res = radar::batch(t, jobs, threads);
               }
               py::list out;
               for (const auto& lk : res) {
                   py::list dets;
                   for (const auto& d : lk.dets) dets.append(det_dict(d));
                   out.append(py::make_tuple(dets, lk.hits, lk.probe));
               }
               return out;
           },
           py::arg("tower"), py::arg("movers"), py::arg("keys"), py::arg("rain") = 0.0, py::arg("wind") = 0.0,
           py::arg("sigma") = -1.0, py::arg("panels") = std::vector<int>{0, 1, 2, 3}, py::arg("cancel") = true,
           py::arg("probe") = std::array<int, 4>{-1, 0, 0, 0}, py::arg("threads") = 0,
           "Many looks on the thread pool: (detections, cells over threshold, probe cell over threshold) each. movers: "
           "one list for every look, or one per look.");
    rd.def("set_snr10", [](double v) { radar::Params p = radar::params(); p.snr10 = v; radar::set_params(p); });
    rd.def("params", [] {
        const radar::Params& p = radar::params();
        py::dict o;
        o["alpha"] = p.alpha; o["snr10"] = p.snr10;
        return o;
    });
    rd.def("gain", &radar::gain);
    rd.def("rain_sigma", &radar::rain_sigma, py::arg("wind"));
    rd.def("rlog", &radar::rlog);
    rd.def("rexp", &radar::rexp);
    rd.def("ratan", &radar::ratan);
    rd.def("ratan2", &radar::ratan2);
    rd.def("sincos_turns", [](double t) { double s, c; radar::sincos_turns(t, s, c); return py::make_tuple(s, c); });
    rd.def("uniform", &radar::uniform);
    rd.def("look_seed", &radar::look_seed);

    auto nv = mod.def_submodule("nav", "Flying without GPS: a flight, from its plan to where it comes down.");
    py::class_<nav::Ground>(nv, "Ground")
        .def(py::init([](Grid2D surf, Grid2D top, Ints2D cover) {
                 nav::Ground g;
                 g.rows = static_cast<int>(surf.shape(0));
                 g.cols = static_cast<int>(surf.shape(1));
                 g.surf = flat<double>(surf, g.rows, g.cols, "surf");
                 g.top = flat<double>(top, g.rows, g.cols, "top");
                 g.cover = flat<int>(cover, g.rows, g.cols, "cover");
                 return g;
             }),
             py::arg("surf"), py::arg("top"), py::arg("cover"));
    auto params_of = [](const py::dict& d) {         // settings by name; the rest keep their defaults
        nav::Params p;
        for (const auto& [k, v] : d) {
            const std::string name = py::cast<std::string>(k);
            bool known = false;
#define X(field, value) if (name == #field) { p.field = py::cast<double>(v); known = true; }
            ROBOTNAV_NAV_PARAMS(X)
#undef X
            if (!known) throw std::invalid_argument("no such setting: " + name);
        }
        return p;
    };
    auto run_dict = [](const nav::Run& r) {
        const py::ssize_t n = r.steps;
        py::dict o;
        o["end"] = r.end; o["seconds"] = r.seconds; o["error"] = r.error; o["route"] = r.route; o["alarms"] = r.alarms;
        o["true"] = grid(r.truth, {n, 3}); o["vel"] = grid(r.vel, {n, 3}); o["est"] = grid(r.est, {n, 3});
        o["cov"] = grid(r.cov, {n, 3}); o["r95"] = grid(r.r95, {n}); o["ground"] = grid(r.ground, {n});
        o["state"] = grid(r.state, {n}); o["reading"] = grid(r.reading, {n}); o["cloud"] = grid(r.cloud, {n});
        o["onboard"] = grid(r.onboard, {static_cast<py::ssize_t>(r.onboard.size())});
        o["dots"] = grid(r.dot, {r.found < 0 ? r.dots ? static_cast<py::ssize_t>(r.dot.size()) / (3 * r.dots) : n : n - r.found - 1, r.dots, 3});
        return o;
    };
    nv.def("defaults", [] {
        const nav::Params p;
        py::dict d;
#define X(field, value) d[#field] = p.field;
        ROBOTNAV_NAV_PARAMS(X)
#undef X
        return d;
    });
    nv.def("batch",
           [params_of, run_dict](const nav::Ground& g, const std::vector<std::pair<Grid2D, double>>& plans, const std::vector<int>& which,
                                 const std::vector<std::uint64_t>& keys, const std::vector<int>& modes,
                                 const std::vector<std::array<double, 2>>& off, bool stop, bool land, int dots, const py::dict& settings,
                                 int threads, bool bound) {
               std::vector<nav::Plan> ps;
               for (const auto& [at, total] : plans) ps.push_back({flat<double>(at, static_cast<int>(at.shape(0)), 3, "plan"), total});
               std::vector<nav::Job> jobs;
               const nav::Params p = params_of(settings);
               for (std::size_t i = 0; i < keys.size(); ++i)
                   jobs.push_back({&ps.at(which.at(i)), keys[i], modes.at(i), p, {off.at(i)[0], off.at(i)[1], stop, land, dots}});
               std::vector<nav::Run> runs;
               {
                   py::gil_scoped_release nogil;
                   runs = nav::batch(g, jobs, threads);
               }
               py::list out;
               for (std::size_t i = 0; i < runs.size(); ++i) {
                   py::dict d = run_dict(runs[i]);
                   if (bound) d["bound"] = grid(nav::bound(g, runs[i], nav::MODES[jobs[i].mode], p), {static_cast<py::ssize_t>(runs[i].steps)});
                   out.append(d);
               }
               return out;
           },
           py::arg("ground"), py::arg("plans"), py::arg("which"), py::arg("keys"), py::arg("modes"), py::arg("off"),
           py::arg("stop") = true, py::arg("land") = true, py::arg("dots") = 0, py::arg("settings") = py::dict(),
           py::arg("threads") = 0, py::arg("bound") = false, "Many flights on the thread pool: flight i flies plans[which[i]] with keys[i] and modes[i].");
    nv.def("wake",
           [params_of, run_dict](const nav::Ground& g, const Airspace& air, const std::vector<std::array<int, 2>>& trips,
                                 const std::vector<std::uint64_t>& keys, const std::vector<bool>& stealth, bool stop, int dots, int early,
                                 const py::dict& settings, int threads) {
               const nav::Params p = params_of(settings);
               nav::Options o;
               o.stop = stop;
               o.dots = dots;
               o.early = early;
               std::vector<nav::Lost> jobs;
               for (std::size_t i = 0; i < keys.size(); ++i) jobs.push_back({trips.at(i)[0], trips.at(i)[1], keys[i], stealth.at(i)});
               std::vector<nav::Run> runs;
               {
                   py::gil_scoped_release nogil;
                   runs = nav::wake_batch(g, air, jobs, p, o, threads);
               }
               py::list out;
               for (const nav::Run& r : runs) {
                   py::dict d = run_dict(r);
                   d["found"] = r.found;
                   d["voxels"] = r.voxels;
                   d["early"] = grid(r.early_dot, {r.found < 0 ? r.early ? r.steps : 0 : r.early ? r.found + 1 : 0, r.early, 3});
                   out.append(d);
               }
               return out;
           },
           py::arg("ground"), py::arg("airspace"), py::arg("trips"), py::arg("keys"), py::arg("stealth"), py::arg("stop") = true,
           py::arg("dots") = 0, py::arg("early") = 0, py::arg("settings") = py::dict(), py::arg("threads") = 0,
           "Many flights that wake up lost, on the thread pool: trips are (start, goal) flat cells.");
    nv.def("wide_berth", &nav::wide_berth, py::arg("airspace"), py::arg("pads"), py::arg("margin"), py::arg("pad"));
    nv.def("digest", &nav::digest_text, py::arg("map"));

    auto lm = mod.def_submodule("limits", "Motion limits: routes the vehicles can really drive and fly (robotnav/limits.py).");
    auto limits_of = [](const py::dict& d) {         // settings by name; the rest keep their defaults
        limits::Params p;
        for (const auto& [k, v] : d) {
            const std::string name = py::cast<std::string>(k);
#define X(field, value) if (name == #field) p.field = py::cast<double>(v);
            ROBOTNAV_LIMITS(X)
#undef X
        }
        return p;
    };
    lm.def("defaults", [] {
        const limits::Params p;
        py::dict d;
#define X(field, value) d[#field] = p.field;
        ROBOTNAV_LIMITS(X)
#undef X
        return d;
    });
    py::class_<limits::Moves>(lm, "Moves")
        .def(py::init([](Ints2D rows, Grid2D vel, double speed, double climb) {
                 const std::vector<int> r = flat<int>(rows, static_cast<int>(rows.shape(0)), 6, "rows");
                 const std::vector<double> v = flat<double>(vel, static_cast<int>(vel.shape(0)), 2, "vel");
                 std::vector<limits::Move> ms;
                 for (std::size_t i = 0; i < r.size(); i += 6) ms.push_back({r[i], r[i + 1], r[i + 2], r[i + 3], r[i + 4], r[i + 5]});
                 std::vector<std::array<double, 2>> vs;
                 for (std::size_t i = 0; i < v.size(); i += 2) vs.push_back({v[i], v[i + 1]});
                 return limits::make_moves(std::move(ms), std::move(vs), speed, climb);
             }),
             py::arg("rows"), py::arg("vel"), py::arg("speed"), py::arg("climb"))
        .def_property_readonly("rows", [](const limits::Moves& m) {
            std::vector<int> v;
            for (const limits::Move& q : m.rows) v.insert(v.end(), {q.from, q.to, q.dk, q.dx, q.dy, q.n});
            return grid(v, {static_cast<py::ssize_t>(m.rows.size()), 6});
        })
        .def_property_readonly("vel", [](const limits::Moves& m) {
            std::vector<double> v;
            for (const auto& q : m.vel) v.insert(v.end(), {q[0], q[1]});
            return grid(v, {static_cast<py::ssize_t>(m.vel.size()), 2});
        })
        .def_property_readonly("under", [](const limits::Moves& m) {
            std::vector<std::vector<std::tuple<int, int, double>>> out;
            for (const auto& u : m.under) {
                out.emplace_back();
                for (const limits::Under& q : u) out.back().emplace_back(q.r, q.c, q.h);
            }
            return out;
        })
        .def_property_readonly("near", [](const limits::Moves& m) {
            std::vector<std::vector<std::array<int, 4>>> out;
            for (const auto& u : m.near) {
                out.emplace_back();
                for (const limits::Near& q : u) out.back().push_back({q.k, q.r, q.c, q.w});
            }
            return out;
        });
    lm.def("standard_moves", &limits::standard_moves, py::return_value_policy::reference);
    py::class_<limits::Flight>(lm, "Flight")
        .def_readonly("start", &limits::Flight::start).def_readonly("moves", &limits::Flight::moves)
        .def_readonly("found", &limits::Flight::found).def_readonly("cost", &limits::Flight::cost)
        .def_readonly("time", &limits::Flight::time).def_readonly("seen", &limits::Flight::seen)
        .def_readonly("berth", &limits::Flight::berth).def_readonly("nodes", &limits::Flight::nodes)
        .def_readonly("most_queued", &limits::Flight::most_queued).def_readonly("runtime_ms", &limits::Flight::runtime_ms);
    lm.def("estimate", [limits_of](const Airspace& air, int start, int goal, bool stealth, double berth, double speed, const py::dict& settings) {
               const limits::Params p = limits_of(settings);
               return grid(limits::estimate(air, limits::room(air, start, goal, berth, p.pad), air.voxel(goal), stealth, speed, p.exposure), {air.L, air.R, air.C});
           }, py::arg("airspace"), py::arg("start"), py::arg("goal"), py::arg("stealth"), py::arg("berth"), py::arg("speed"), py::arg("settings") = py::dict());
    lm.def("search", [limits_of](const Airspace& air, int start, int goal, bool stealth, double berth, const limits::Moves& mv, bool guided, const py::dict& settings) {
               const limits::Params p = limits_of(settings);
               py::gil_scoped_release nogil;
               return limits::search(air, start, goal, stealth, berth, mv, p, guided);
           }, py::arg("airspace"), py::arg("start"), py::arg("goal"), py::arg("stealth"), py::arg("berth"), py::arg("moves"), py::arg("guided") = true, py::arg("settings") = py::dict());
    lm.def("batch", [limits_of](const Airspace& air, const std::vector<std::tuple<int, int, bool>>& trips, const limits::Moves& mv, bool guided, const py::dict& settings, int threads) {
               const limits::Params p = limits_of(settings);
               std::vector<limits::FlightJob> jobs;
               for (const auto& [a, b, stealth] : trips) jobs.push_back({a, b, stealth});
               py::gil_scoped_release nogil;
               return limits::batch(air, jobs, mv, p, guided, threads);
           }, py::arg("airspace"), py::arg("trips"), py::arg("moves"), py::arg("guided") = true, py::arg("settings") = py::dict(), py::arg("threads") = 0,
           "Many flights on the thread pool: each (start, goal, stealth), with the widest berth that has a way through (guided = false: only the one asked for).");
    lm.def("flown", [limits_of](const Airspace& air, const std::vector<int>& voxels, double dt, const py::dict& settings) {
               const limits::Track t = limits::flown(air, voxels, dt, limits_of(settings));
               return py::make_tuple(grid(t.pos, {static_cast<py::ssize_t>(t.t.size()), 3}), t.time);
           }, py::arg("airspace"), py::arg("voxels"), py::arg("dt") = 0.1, py::arg("settings") = py::dict());
    lm.def("sight", [](const Airspace& air, Grid2D pos, double time) {
               limits::Track t;
               t.pos = flat<double>(pos, static_cast<int>(pos.shape(0)), 3, "pos");
               t.t.resize(static_cast<std::size_t>(pos.shape(0)));
               t.time = time;
               return limits::sight(air, t);
           }, py::arg("airspace"), py::arg("pos"), py::arg("time"));
    py::class_<limits::Legs>(lm, "Legs");
    lm.def("make_legs", &limits::make_legs, py::arg("map"));
    py::class_<limits::Drive>(lm, "Drive")
        .def_readonly("found", &limits::Drive::found).def_readonly("legs", &limits::Drive::legs)
        .def_readonly("cost", &limits::Drive::cost).def_readonly("time", &limits::Drive::time)
        .def_readonly("steep", &limits::Drive::steep).def_readonly("nodes", &limits::Drive::nodes)
        .def_readonly("runtime_ms", &limits::Drive::runtime_ms);
    lm.def("plan_drive", [limits_of](const Map& m, const limits::Legs& legs, int start, int goal, bool guided, const py::dict& settings) {
               return limits::plan_drive(m, legs, start, goal, limits_of(settings), guided);
           }, py::arg("map"), py::arg("legs"), py::arg("start"), py::arg("goal"), py::arg("guided") = true, py::arg("settings") = py::dict());
    lm.def("digest", &limits::digest_text, py::arg("map"), py::arg("flights") = std::vector<int>{2, 19});
}
