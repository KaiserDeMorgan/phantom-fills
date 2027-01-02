// Python sees plain numpy arrays. No order book logic lives here.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include "engine.hpp"
#include "synth.hpp"

namespace py = pybind11;
using namespace ql;

template <class T, class V, class F>
py::array_t<T> column(const V& rows, F get) {
    py::array_t<T> a(static_cast<py::ssize_t>(rows.size()));
    auto w = a.template mutable_unchecked<1>();
    for (std::size_t i = 0; i < rows.size(); ++i) w(static_cast<py::ssize_t>(i)) = static_cast<T>(get(rows[i]));
    return a;
}

static py::dict replay(const std::string& path, const Config& cfg) {
    Engine e(cfg);
    { py::gil_scoped_release go; e.run(path); }
    using i64 = std::int64_t;
    py::dict tob, lives, trims, halts, snaps, sims, counts, out;
    trims["t"] = column<i64>(e.trims, [](auto& r) { return r.t; });
    trims["life"] = column<i64>(e.trims, [](auto& r) { return r.life; });
    out["trims"] = trims;
    halts["t"] = column<i64>(e.halts, [](auto& r) { return r.t; });
    halts["state"] = column<std::int8_t>(e.halts, [](auto& r) { return r.state; });
    out["halts"] = halts;
    tob["t"] = column<i64>(e.tob, [](auto& r) { return r.t; });
    tob["bid"] = column<i64>(e.tob, [](auto& r) { return r.bid; });
    tob["ask"] = column<i64>(e.tob, [](auto& r) { return r.ask; });
    tob["bsz"] = column<i64>(e.tob, [](auto& r) { return r.bsz; });
    tob["asz"] = column<i64>(e.tob, [](auto& r) { return r.asz; });
    lives["id"] = column<i64>(e.lives, [](auto& r) { return r.id; });
    lives["t0"] = column<i64>(e.lives, [](auto& r) { return r.t0; });
    lives["t1"] = column<i64>(e.lives, [](auto& r) { return r.t1; });
    lives["shares"] = column<i64>(e.lives, [](auto& r) { return r.shares; });
    lives["px"] = column<i64>(e.lives, [](auto& r) { return r.px; });
    lives["buy"] = column<bool>(e.lives, [](auto& r) { return r.side == 'B'; });
    lives["fate"] = column<std::int8_t>(e.lives, [](auto& r) { return r.fate; });
    snaps["t"] = column<i64>(e.snaps, [](auto& r) { return r.t; });
    snaps["life"] = column<i64>(e.snaps, [](auto& r) { return r.life; });
    snaps["rank"] = column<i64>(e.snaps, [](auto& r) { return r.rank; });
    snaps["orders"] = column<i64>(e.snaps, [](auto& r) { return r.orders; });
    snaps["ahead"] = column<i64>(e.snaps, [](auto& r) { return r.ahead; });
    snaps["queue"] = column<i64>(e.snaps, [](auto& r) { return r.queue; });
    snaps["signal"] = column<double>(e.snaps, [](auto& r) { return r.signal; });
    sims["t0"] = column<i64>(e.sims, [](auto& r) { return r.t0; });
    sims["t1"] = column<i64>(e.sims, [](auto& r) { return r.t1; });
    sims["buy"] = column<bool>(e.sims, [](auto& r) { return r.side == 'B'; });
    sims["px"] = column<i64>(e.sims, [](auto& r) { return r.px; });
    sims["queue0"] = column<i64>(e.sims, [](auto& r) { return r.queue0; });
    sims["end"] = column<std::int8_t>(e.sims, [](auto& r) { return r.end; });
    const char* names[kChannels] = {"s_cancel_ahead", "s_cancel_behind", "s_market", "s_limit"};
    for (int k = 0; k < kChannels; ++k) sims[names[k]] = column<double>(e.sims, [k](auto& r) { return r.score[k]; });
    sims["signal0"] = column<double>(e.sims, [](auto& r) { return r.signal0; });
    sims["stayed"] = column<i64>(e.sims, [](auto& r) { return r.stayed; });
    sims["made_up"] = column<i64>(e.sims, [](auto& r) { return r.made_up; });
    sims["log_weight"] = column<double>(e.sims, [](auto& r) { return r.log_weight; });
    counts["time"] = column<double>(e.counts, [](auto& r) { return r.time; });
    counts["order_time"] = column<double>(e.counts, [](auto& r) { return r.order_time; });
    counts["share_time"] = column<double>(e.counts, [](auto& r) { return r.share_time; });
    counts["cancel"] = column<double>(e.counts, [](auto& r) { return r.cancel; });
    counts["market"] = column<double>(e.counts, [](auto& r) { return r.market; });
    counts["limit"] = column<double>(e.counts, [](auto& r) { return r.limit; });
    out["counts"] = counts;
    out["tob"] = tob; out["lives"] = lives; out["snaps"] = snaps; out["sims"] = sims;
    out["messages"] = e.messages; out["gaps"] = e.gaps; out["executions"] = e.executions; out["front_hits"] = e.front_hits;
    out["left_on_book"] = e.book.live();
    return out;
}

PYBIND11_MODULE(_core, m) {
    py::class_<Rates>(m, "Rates").def(py::init<>())
        .def_readwrite("q_edges", &Rates::q_edges).def_readwrite("cancel", &Rates::cancel)
        .def_readwrite("market", &Rates::market).def_readwrite("limit", &Rates::limit)
        .def_readwrite("place_slope", &Rates::place_slope).def_readwrite("pace", &Rates::pace).def_readwrite("spare", &Rates::spare);
    py::class_<Policy>(m, "Policy").def(py::init<>())
        .def_readwrite("ahead_edges", &Policy::ahead_edges).def_readwrite("signal_edges", &Policy::signal_edges)
        .def_readwrite("table", &Policy::table).def_readwrite("delay", &Policy::delay);
    py::class_<Config>(m, "Config").def(py::init<>())
        .def_readwrite("symbol", &Config::symbol).def_readwrite("open", &Config::open).def_readwrite("close", &Config::close)
        .def_readwrite("count_edges", &Config::count_edges)
        .def_readwrite("memory", &Config::memory).def_readwrite("pace_edges", &Config::pace_edges).def_readwrite("snap_every", &Config::snap_every).def_readwrite("sim_every", &Config::sim_every)
        .def_readwrite("horizon", &Config::horizon).def_readwrite("sim_shares", &Config::sim_shares)
        .def_readwrite("rates", &Config::rates).def_readwrite("policy", &Config::policy)
        .def_readwrite("signal_decay", &Config::signal_decay).def_readwrite("thin", &Config::thin)
        .def_readwrite("fade_edges", &Config::fade_edges).def_readwrite("fade", &Config::fade).def_readwrite("midnight", &Config::midnight).def_readwrite("seed", &Config::seed)
        .def_property("gamma", [](const Config& c) { return std::vector<double>(c.gamma, c.gamma + kChannels); },
                      [](Config& c, const std::vector<double>& g) {
                          if (g.size() != kChannels) throw std::runtime_error("gamma needs 4 values");
                          std::copy(g.begin(), g.end(), c.gamma);
                      });
    py::class_<Synth>(m, "Synth").def(py::init<>())
        .def_readwrite("limit", &Synth::limit).def_readwrite("market", &Synth::market).def_readwrite("c0", &Synth::c0)
        .def_readwrite("gamma", &Synth::gamma).def_readwrite("slope", &Synth::slope).def_readwrite("q0", &Synth::q0)
        .def_readwrite("busy", &Synth::busy).def_readwrite("regime_seconds", &Synth::regime_seconds)
        .def_readwrite("excite", &Synth::excite).def_readwrite("decay", &Synth::decay)
        .def_readwrite("lag", &Synth::lag).def_readwrite("news", &Synth::news)
        .def_readwrite("tilt", &Synth::tilt).def_readwrite("hold", &Synth::hold)
        .def_readwrite("fade", &Synth::fade).def_readwrite("undercut", &Synth::undercut).def_readwrite("mixed", &Synth::mixed);
    m.def("replay", &replay, py::arg("path"), py::arg("config"));
    m.def("write_tape", &write_tape, py::arg("path"), py::arg("synth"), py::arg("seconds"), py::arg("seed"));
    m.def("truth", &truth, py::arg("synth"), py::arg("seconds"), py::arg("seed"), py::arg("every"), py::arg("horizon"),
          py::arg("lots"), py::arg("visible"), py::arg("reps"), py::call_guard<py::gil_scoped_release>());
}
