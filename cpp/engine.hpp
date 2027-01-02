// Replays one symbol and records four things:
//   tob    best prices and sizes after every book event
//   lives  one row per displayed order, from arrival to exit
//   snaps  the best queues at regular times, one row per resting order
//   sims   simulated orders that take a real place in the queue
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
#include "book.hpp"
#include "itch.hpp"
#include "mbo.hpp"

namespace ql {

constexpr std::int64_t kSec = 1'000'000'000;

// What removes or joins the queue, seen from a simulated order's place in it.
enum Channel { kCancelAhead, kCancelBehind, kMarket, kLimit, kChannels };

// Rates estimated in a first pass. q_edges are shares. Cancel is per resting order per second;
// market and limit are per second for the whole queue.
struct Rates {
    std::vector<double> q_edges, cancel, market, limit;
    double place_slope = 0;  // cancel rate varies as exp(place_slope * place in queue)
    double spare = 0;          // average cancel rate per order, for the few cancels a thinned tape cannot supply
    std::vector<double> pace;  // multiplies the cancel rate, by recent-activity cell (see Activity); empty = 1
    // Share of the queue's cancels that come from its front fraction x.
    // Cancel rate at place u relative to the queue's average.
    double relative(double u) const {
        return std::abs(place_slope) < 1e-9 ? 1.0 : place_slope * std::exp(place_slope * u) / std::expm1(place_slope);
    }
    double front_share(double x) const {
        return std::abs(place_slope) < 1e-9 ? x : std::expm1(place_slope * x) / std::expm1(place_slope);
    }
    // Mean place of a canceller among the orders between places a and b.
    double mean_place(double a, double b) const {
        const double w = place_slope * (b - a);
        return std::abs(w) < 1e-6 ? (a + b) / 2 : a + (b - a) * (1 / -std::expm1(-w) - 1 / w);
    }
    int bin(double q) const {
        const auto it = std::upper_bound(q_edges.begin(), q_edges.end(), q);
        return std::clamp(static_cast<int>(it - q_edges.begin()) - 1, 0, static_cast<int>(cancel.size()) - 1);
    }
};

// How busy cancelling has been lately on one side, compared with the day so far. Cancels cluster in time, and a
// rate that ignores this is wrong exactly when fills are likely. For each memory length: recent cancels over the
// number expected at the day's average rate per order, cut into cells.
class Activity {
public:
    void setup(const std::vector<double>& memory, const std::vector<double>& edges) {
        memory_ = &memory; edges_ = &edges;
        seen_.assign(memory.size(), 0); expected_.assign(memory.size(), 0);
        sort();
    }
    static std::size_t cells(std::size_t memories, std::size_t edges) {
        std::size_t n = 1;
        while (memories--) n *= edges + 1;
        return n;
    }
    void pass(double dt, int orders) {
        if (dt <= 0) return;
        total_time_ += dt * orders;
        for (std::size_t k = 0; k < seen_.size(); ++k) {
            const double tau = (*memory_)[k], keep = std::exp(-dt / tau);
            seen_[k] *= keep;
            expected_[k] = expected_[k] * keep + orders * tau * (1 - keep);
        }
    }
    void cancel() { total_ += 1; for (double& x : seen_) x += 1; }
    void sort() {  // the cell is fixed after each event and holds until the next one
        cell = 0;
        const double mean = (total_ + 1) / (total_time_ + 1);
        for (std::size_t k = 0; k < seen_.size(); ++k) {
            const double ratio = (seen_[k] + 1) / (expected_[k] * mean + 1);
            cell = cell * (edges_->size() + 1) + static_cast<std::size_t>(std::upper_bound(edges_->begin(), edges_->end(), ratio) - edges_->begin());
        }
    }
    std::size_t cell = 0;

private:
    const std::vector<double>* memory_ = nullptr;
    const std::vector<double>* edges_ = nullptr;
    std::vector<double> seen_, expected_;
    double total_ = 0, total_time_ = 0;
};

// Cancel when table[ahead bin][signal bin] is set. The decision takes effect `delay` later.
struct Policy {
    std::vector<double> ahead_edges, signal_edges;  // interior edges
    std::vector<std::uint8_t> table;                // row major, 1 = cancel
    std::int64_t delay = 0;
    bool active() const { return !table.empty(); }
    bool cancel(double ahead, double z) const {
        auto b = [](const std::vector<double>& e, double v) { return std::upper_bound(e.begin(), e.end(), v) - e.begin(); };
        return table[static_cast<std::size_t>(b(ahead_edges, ahead)) * (signal_edges.size() + 1) +
                     static_cast<std::size_t>(b(signal_edges, z))] != 0;
    }
};

struct Config {
    std::string symbol;                        // ITCH files; a Databento file should hold one instrument
    std::int64_t midnight = 0;                 // Databento files: local midnight in UTC nanoseconds
    std::int64_t open = 34'200 * kSec, close = 57'600 * kSec;
    std::int64_t snap_every = 0;               // 0 = no snapshots
    std::vector<double> count_edges;           // queue size bins for the rate counts, in shares
    std::vector<double> memory, pace_edges;    // seconds and ratio cuts for Activity; empty = ignore recent activity
    std::int64_t sim_every = 0, horizon = 10 * kSec, sim_shares = 100;
    Rates rates;                               // empty = no scores
    double gamma[kChannels] = {0, 0, 0, 0};    // reaction exponents for the reweighting column
    bool thin = false;                         // play cancels forward as they would have been with our order there
    std::vector<double> fade_edges, fade;      // reaction exponent by seconds since we joined; empty = gamma throughout
    std::uint64_t seed = 1;                    // randomness for thinning
    double signal_decay = 1.0;                 // seconds, for the order flow signal
    Policy policy;
};

// Exposure and event counts at the best quotes, by queue size. Both sides pooled.
struct Counts { double time = 0, order_time = 0, share_time = 0, cancel = 0, market = 0, limit = 0; };

struct Life { std::uint64_t id; std::int64_t t0, t1, shares; std::int32_t px; char side, fate; bool front; };
struct Snap { std::int64_t t; int life; int rank, orders; std::int64_t ahead, queue; double signal; };
struct Trim { std::int64_t t; int life; };  // a cancel that leaves part of the order resting
struct Halt { std::int64_t t; char state; };  // trading state changes: T trading, H halted, P paused, Q quotes only
struct Tob { std::int64_t t; std::int32_t bid, ask; std::int64_t bsz, asz; };

struct Sim {
    std::int64_t t0, t1 = 0, seq, ahead, left, queue0, ahead0, last;
    std::int32_t px;
    char side, end = 0;  // f filled, h horizon, x cancelled
    int n_ahead;
    double score[kChannels] = {0, 0, 0, 0}, log_weight = 0, signal0 = 0, last_clock = 0;
    std::int64_t cancel_at = INT64_MAX;
    // How the queue with our order in it differs from the tape, [0] ahead of us and [1] behind (thinning only).
    std::vector<std::int64_t> kept[2];  // orders that left on the tape but stay here
    std::int64_t lost[2] = {0, 0};      // shares still on the tape but already gone here
    int stayed = 0, made_up = 0;        // orders ahead kept on, and those that then left without an event on the tape
    std::int64_t thin_at = 0;
    std::int64_t in_front() const { return std::max<std::int64_t>(0, ahead - lost[0]) + std::accumulate(kept[0].begin(), kept[0].end(), std::int64_t{0}); }
};

class Engine {
public:
    explicit Engine(Config c) : cfg(std::move(c)), rng_(cfg.seed) {
        for (Activity& a : activity_) a.setup(cfg.memory, cfg.pace_edges);
        cells_ = Activity::cells(cfg.memory.size(), cfg.pace_edges.size());
        if (cfg.count_edges.size() > 1) counts.resize((cfg.count_edges.size() - 1) * cells_);
        if (!cfg.rates.pace.empty() && cfg.rates.pace.size() != cells_) throw std::runtime_error("rates.pace does not match memory and pace_edges");
    }

    void run(const std::string& path) {
        if (is_dbn(path)) { if (cfg.midnight < 0) throw std::runtime_error("midnight must be positive"); MboReader in(path, cfg.midnight); run(in, 0); gaps = in.gaps; }
        else { Reader in(path); run(in, -1); }
    }

    template <class Source>
    void run(Source& in, int locate) {
        Msg m;
        cfg.symbol.resize(8, ' ');
        std::int64_t next_snap = cfg.open, next_sim = cfg.open;
        while (in.next(m)) {
            ++messages;
            if (m.type == 'R' && cfg.symbol.compare(0, 8, m.stock, 8) == 0) locate = m.locate;
            if (m.locate != locate || m.type == 'R') continue;
            if (m.type == 'H') { halts.push_back({m.ts, m.side}); continue; }
            while (cfg.snap_every && next_snap <= std::min(m.ts, cfg.close)) { snapshot(next_snap); next_snap += cfg.snap_every; }
            while (cfg.sim_every && next_sim <= std::min(m.ts, cfg.close - cfg.horizon)) { expire(next_sim); place(next_sim); next_sim += cfg.sim_every; }
            expire(m.ts);
            apply(m);
        }
        expire(INT64_MAX);
    }

    Config cfg;
    std::vector<Tob> tob;
    std::vector<Life> lives;
    std::vector<Trim> trims;
    std::vector<Halt> halts;
    std::vector<Snap> snaps;
    std::vector<Sim> sims;
    std::vector<Counts> counts;
    std::uint64_t messages = 0, gaps = 0;
    Book book;

private:
    void apply(const Msg& m) {
        const Top before = book.top();
        if (!counts.empty()) expose(before, m.ts);
        pass(before, m.ts);
        switch (m.type) {
            case 'A': case 'F': join(m.id, m.side, m.px, m.shares, m.ts); break;
            case 'E': case 'C': leave(book.find(m.id), m.shares, 'f', m.ts); break;
            case 'X': leave(book.find(m.id), m.shares, 'c', m.ts); break;
            case 'D': { const int i = book.find(m.id); leave(i, book.at(i).shares, 'c', m.ts); break; }
            case 'U': {
                const int i = book.find(m.id);
                const char side = book.at(i).side;
                leave(i, book.at(i).shares, 'r', m.ts);
                join(m.new_id, side, m.px, m.shares, m.ts);
                break;
            }
            default: return;
        }
        const Top now = book.top();
        update_signal(before, now, m.ts);
        for (Activity& a : activity_) a.sort();
        if (m.ts >= cfg.open && m.ts <= cfg.close) tob.push_back({m.ts, now.bid, now.ask, now.bsz, now.asz});
        if (cfg.policy.active()) for (Sim& s : sims_live()) decide(s, m.ts);
        compact();
    }

    void join(std::uint64_t id, char side, std::int32_t px, std::int64_t shares, std::int64_t ts) {
        for (Sim& s : sims_live()) {
            if (s.end) continue;
            if (side == s.side && px == s.px) {
                if (cfg.thin) catch_up(s, ts);
                event(s, kLimit, ts);
            } else if (side != s.side && (s.side == 'B' ? px <= s.px : px >= s.px)) {
                // The other side quoting at our price or better would have traded with us first, but only for its size.
                if (cfg.thin) { catch_up(s, ts); take(s, shares, ts); }
                else fill(s, shares, ts);
            }
        }
        count(side, px, 'l', ts);
        const int i = book.add(id, side, px, shares, ts);
        book.at(i).life = static_cast<int>(lives.size());
        lives.push_back({id, ts, 0, shares, px, side, 0, false});
    }

    void leave(int i, std::int64_t shares, char why, std::int64_t ts) {
        const Order o = book.at(i);  // copy: the pool slot may be reused
        const bool gone = shares == o.shares;
        count(o.side, o.px, why, ts);
        double place = 0.5;  // 0 front, 1 back; only needed when place matters
        if (cfg.thin && cfg.rates.place_slope != 0 && why != 'f') {
            const Level* L = book.get(o.side, o.px);
            int rank = 0;
            for (int j = L->head; j != i; j = book.at(j).next) ++rank;
            place = (rank + 0.5) / L->orders;
        }
        if (const Top b = book.top(); why != 'f' && o.px == (o.side == 'B' ? b.bid : b.ask)) activity_[o.side == 'S'].cancel();
        for (Sim& s : sims_live()) {
            if (s.end || o.side != s.side) continue;
            if (o.px == s.px) {
                const bool ahead = o.seq < s.seq;
                if (cfg.thin) { replay_thinned(s, shares, gone, ahead, why, place, ts); continue; }
                event(s, why == 'f' ? kMarket : ahead ? kCancelAhead : kCancelBehind, ts);
                if (ahead) { s.ahead -= shares; s.n_ahead -= gone; }
                else if (why == 'f') fill(s, shares, ts);   // we stood in front of the order that traded
            } else if (why == 'f' && (s.side == 'B' ? o.px < s.px : o.px > s.px)) {
                event(s, kMarket, ts);
                if (cfg.thin) { catch_up(s, ts); take(s, shares, ts); }
                else fill(s, shares, ts);                   // the trade went through our price
            }
        }
        Life& L = lives[static_cast<std::size_t>(o.life)];
        if (why == 'f' && ts >= cfg.open && ts <= cfg.close) { ++executions; front_hits += o.prev < 0; }
        if (gone) { L.t1 = ts; L.fate = why; L.front = o.prev < 0; }
        else if (why == 'c') trims.push_back({ts, o.life});
        book.reduce(i, shares);
    }

    // --- rate counts ---------------------------------------------------------------------------
    // Counting by cause as the order leaves keeps a cancel a cancel, even when it empties the queue.
    Counts* cell(char side, std::int32_t px) {
        const Level* L = book.get(side, px);
        const double q = L ? static_cast<double>(L->shares) : 0;
        if (counts.empty() || q < cfg.count_edges.front() || q >= cfg.count_edges.back()) return nullptr;
        const auto bin = std::upper_bound(cfg.count_edges.begin(), cfg.count_edges.end(), q) - cfg.count_edges.begin() - 1;
        return &counts[static_cast<std::size_t>(bin) * cells_ + activity_[side == 'S'].cell];
    }
    void expose(const Top& b, std::int64_t ts) {
        const double dt = static_cast<double>(std::min(ts, cfg.close) - std::max(exposed_, cfg.open)) / kSec;
        exposed_ = ts;
        if (dt <= 0) return;
        for (char side : {'B', 'S'}) {
            const std::int32_t px = side == 'B' ? b.bid : b.ask;
            if (Counts* c = cell(side, px)) {
                const Level* L = book.get(side, px);
                c->time += dt; c->order_time += dt * L->orders; c->share_time += dt * static_cast<double>(L->shares);
            }
        }
    }
    void count(char side, std::int32_t px, char what, std::int64_t ts) {
        const Top b = book.top();
        if (ts < cfg.open || ts > cfg.close || px != (side == 'B' ? b.bid : b.ask)) return;
        if (Counts* c = cell(side, px)) (what == 'l' ? c->limit : what == 'f' ? c->market : c->cancel) += 1;
    }

    // Cancels run on their own clock, which goes faster when cancelling has been busy.
    double pace(char side) const { return cfg.rates.pace.empty() ? 1.0 : cfg.rates.pace[activity_[side == 'S'].cell]; }
    double clock(char side, std::int64_t ts) const {
        return clock_[side == 'S'] + pace(side) * static_cast<double>(ts - clock_at_) / kSec;
    }
    void pass(const Top& b, std::int64_t ts) {
        for (char side : {'B', 'S'}) {
            clock_[side == 'S'] = clock(side, ts);
            const Level* L = book.get(side, side == 'B' ? b.bid : b.ask);
            if (clock_at_) activity_[side == 'S'].pass(static_cast<double>(ts - clock_at_) / kSec, L ? L->orders : 0);
        }
        clock_at_ = ts;
    }

    // --- snapshots -----------------------------------------------------------------------------
    void snapshot(std::int64_t t) {
        const Top b = book.top();
        for (char side : {'B', 'S'}) {
            const Level* L = book.get(side, side == 'B' ? b.bid : b.ask);
            if (!L) continue;
            std::int64_t ahead = 0;
            int rank = 0;
            for (int i = L->head; i >= 0; i = book.at(i).next) {
                snaps.push_back({t, book.at(i).life, rank++, L->orders, ahead, L->shares, side == 'B' ? signal : -signal});
                ahead += book.at(i).shares;
            }
        }
    }

    // --- simulated orders ----------------------------------------------------------------------
    std::vector<Sim>& sims_live() { return live_; }

    void place(std::int64_t t) {
        const Top b = book.top();
        for (char side : {'B', 'S'}) {
            const std::int32_t px = side == 'B' ? b.bid : b.ask;
            const Level* L = book.get(side, px);
            if (!L) continue;
            Sim s{};
            s.t0 = s.last = s.thin_at = t; s.seq = book.next_seq(); s.px = px; s.side = side;
            s.ahead = s.ahead0 = s.queue0 = L->shares; s.n_ahead = L->orders; s.left = cfg.sim_shares;
            s.last_clock = clock(side, t); s.cancel_at = INT64_MAX; s.signal0 = side == 'B' ? signal : -signal;
            live_.push_back(s);
            if (cfg.policy.active()) decide(live_.back(), t);
        }
    }

    // Advance the compensator to `ts`, then count the event. Called before the book changes.
    void event(Sim& s, int channel, std::int64_t ts) {
        if (cfg.rates.cancel.empty()) return;
        double q, v;
        accrue(s, ts, q, v);
        if (s.n_ahead == 0) return;  // at the front only trades matter, and they are not reweighted
        s.score[channel] += std::log1p(v / q);
        s.log_weight += cfg.gamma[channel] * std::log1p(v / q) + shift(s, channel);
    }
    // Log change in the cancel rate because our order moves everyone's place: forward if ahead of us, back if behind.
    double shift(const Sim& s, int channel) const {
        const Level* L = book.get(s.side, s.px);
        if (channel > kCancelBehind || cfg.rates.place_slope == 0 || cfg.gamma[channel] == 0 || !L) return 0;
        const double x = std::min(1.0, static_cast<double>(s.n_ahead) / L->orders);
        const double u = channel == kCancelAhead ? cfg.rates.mean_place(0, x) : cfg.rates.mean_place(x, 1) - 1;
        return -cfg.rates.place_slope * u / (L->orders + 1);
    }

    // --- thinning ------------------------------------------------------------------------------
    // With our order there, every other order would cancel at p times its rate on the tape. A cancel on the tape
    // comes from one of n orders alike, so it can stand for at most one cancel in the other world:
    //   with probability p      the order that left on the tape leaves here too;
    //   with probability p / n  each order we kept earlier leaves instead;
    //   otherwise               nobody does, and the order that left on the tape is kept.
    // One at a time matters. Letting several leave at once gives every order the right rate and still the wrong
    // distribution. When p (n + kept) / n > 1, or the tape's queue is empty, the tape has too few cancels; catch_up
    // supplies the rest at the right rate. That is the only place a baseline cancel rate is used.
    // If p > 1 (others cancel more), someone else leaves early at the same instant, which is an approximation.
    double exponent(const Sim& s, std::int64_t ts) const {
        if (cfg.fade.empty()) return cfg.gamma[kCancelAhead];
        const auto k = std::upper_bound(cfg.fade_edges.begin(), cfg.fade_edges.end(), static_cast<double>(ts - s.t0) / kSec) - cfg.fade_edges.begin();
        return cfg.fade[std::min(static_cast<std::size_t>(k), cfg.fade.size() - 1)];
    }
    // Change in the cancel rate because the queue is longer: orders we kept count at the lasting exponent, ours at
    // the exponent for its age. With one exponent throughout this is ((q' + v) / q)^gamma.
    double longer(const Sim& s, double q, std::int64_t ts) const {
        double here = q - static_cast<double>(s.lost[0] + s.lost[1]);
        for (const auto& kept : s.kept) for (auto x : kept) here += static_cast<double>(x);
        here = std::max(here, 100.0);
        const double lasting = cfg.fade.empty() ? cfg.gamma[kCancelAhead] : cfg.fade.back();
        return std::pow(here / q, lasting) * std::pow(1 + static_cast<double>(s.left) / here, exponent(s, ts));
    }
    double moved(double u, int behind, int orders) const { return std::exp(cfg.rates.place_slope * (behind - u) / (orders + 1)); }

    void replay_thinned(Sim& s, std::int64_t shares, bool gone, bool ahead, char why, double at, std::int64_t ts) {
        catch_up(s, ts);
        const Level* L = book.get(s.side, s.px);  // before the event
        const std::int64_t real[2] = {s.ahead, L->shares - s.ahead};
        const int orders[2] = {s.n_ahead, L->orders - s.n_ahead}, k = ahead ? 0 : 1;
        const std::int64_t front = s.in_front();
        const double size = longer(s, static_cast<double>(L->shares), ts), x = static_cast<double>(orders[0]) / L->orders;
        if (ahead) { s.ahead -= shares; s.n_ahead -= gone; }
        if (why == 'f') {
            if (!ahead) { s.kept[1].push_back(std::min(shares, front + s.left)); take(s, shares, ts); }  // it hit us, not them
            else if (s.lost[0]) { s.lost[0] = std::min(s.lost[0], s.ahead); if (shares > front) fill(s, shares - front, ts); }
            return;
        }
        if (s.lost[k] > 0 && uniform() * static_cast<double>(real[k]) < static_cast<double>(s.lost[k])) {
            s.lost[k] = std::max<std::int64_t>(0, s.lost[k] - shares);  // it had already left here
            return;
        }
        const double p = size * moved(at, k, L->orders);
        double u = uniform();
        if (u < p) {
            if (uniform() < p - 1) {
                const int j = uniform() < cfg.rates.front_share(x) ? 0 : 1;
                if (orders[j]) s.lost[j] = std::min(real[j], s.lost[j] + real[j] / orders[j]);
            }
        } else {
            u = (u - p) * L->orders;
            const double want[2] = {size * lean(x / 2, 0, L->orders), size * lean((1 + x) / 2, 1, L->orders)};
            const double all = want[0] * static_cast<double>(s.kept[0].size()) + want[1] * static_cast<double>(s.kept[1].size());
            const double scale = std::min(1.0, (1 - p) * L->orders / std::max(all, 1e-300));
            for (int j : {0, 1}) {
                const double each = want[j] * scale;
                if (u < each * static_cast<double>(s.kept[j].size())) { drop(s, j, static_cast<std::size_t>(u / each)); break; }
                u -= each * static_cast<double>(s.kept[j].size());
            }
            s.kept[k].push_back(shares);
            s.stayed += ahead;
        }
        s.lost[0] = std::min(s.lost[0], s.ahead);
    }
    double lean(double u, int behind, int orders) const { return moved(u, behind, orders) * cfg.rates.relative(u); }
    static void drop(Sim& s, int j, std::size_t i) { s.kept[j].erase(s.kept[j].begin() + static_cast<std::ptrdiff_t>(std::min(i, s.kept[j].size() - 1))); }

    // Kept orders leave at the part of their rate that the tape's own cancels could not carry.
    void catch_up(Sim& s, std::int64_t ts) {
        double wait = static_cast<double>(ts - s.thin_at) / kSec;
        s.thin_at = ts;
        const Level* L = book.get(s.side, s.px);
        while (wait > 0 && s.kept[0].size() + s.kept[1].size() > 0) {
            const double kept = static_cast<double>(s.kept[0].size() + s.kept[1].size());
            double rate;
            if (!L) rate = usual(s.side, held(s) + static_cast<double>(s.left));
            else {
                const double p = longer(s, static_cast<double>(L->shares), ts);
                rate = usual(s.side, static_cast<double>(L->shares)) * std::max(0.0, p - L->orders * std::max(0.0, 1 - p) / kept);
            }
            if (rate <= 0) return;
            wait -= std::exponential_distribution<double>(rate * kept)(rng_);
            if (wait <= 0) return;
            auto i = static_cast<std::size_t>(uniform() * kept);
            if (i < s.kept[0].size()) { drop(s, 0, i); ++s.made_up; }
            else drop(s, 1, i - s.kept[0].size());
        }
    }
    double usual(char side, double q) const { return cfg.rates.cancel.empty() ? cfg.rates.spare : cfg.rates.cancel[cfg.rates.bin(q)] * pace(side); }
    static double held(const Sim& s) {
        double x = 0;
        for (const auto& kept : s.kept) for (auto y : kept) x += static_cast<double>(y);
        return x;
    }
    void take(Sim& s, std::int64_t shares, std::int64_t ts) {  // a trade works through the orders kept ahead of us first
        while (shares > 0 && !s.kept[0].empty()) {
            const auto hit = std::min(shares, s.kept[0].front());
            shares -= hit;
            if ((s.kept[0].front() -= hit) == 0) s.kept[0].erase(s.kept[0].begin());
        }
        if (shares > 0) fill(s, shares, ts);
    }
    double uniform() { return std::uniform_real_distribution<double>(0, 1)(rng_); }

    void accrue(Sim& s, std::int64_t ts, double& q, double& v) {
        const Level* L = book.get(s.side, s.px);
        const double real = L ? static_cast<double>(L->shares) : 0.0;
        const int orders = L ? L->orders : 0;
        q = std::max(real, 100.0);  // floor of one lot when only our order is left
        v = static_cast<double>(s.left);
        const double dt = static_cast<double>(ts - s.last) / kSec;
        const int b = cfg.rates.bin(real);
        const double cancels = cfg.rates.cancel[b] * orders;
        const double now = clock(s.side, ts), busy = now - s.last_clock;
        s.last_clock = now;
        if (s.n_ahead == 0) { s.last = ts; return; }
        const double front = orders ? cfg.rates.front_share(static_cast<double>(s.n_ahead) / orders) : 0.0;
        const double expected[kChannels] = {cancels * front * busy, cancels * (1 - front) * busy, cfg.rates.market[b] * dt, cfg.rates.limit[b] * dt};
        for (int k = 0; k < kChannels; ++k) {
            s.score[k] -= std::log1p(v / q) * expected[k];
            s.log_weight -= (std::pow(1 + v / q, cfg.gamma[k]) * std::exp(shift(s, k)) - 1) * expected[k];
        }
        s.last = ts;
    }

    void fill(Sim& s, std::int64_t shares, std::int64_t ts) {
        s.left -= std::min(s.left, shares);
        if (s.left == 0) finish(s, 'f', ts);
    }
    void finish(Sim& s, char how, std::int64_t ts) { s.end = how; s.t1 = ts; }

    void decide(Sim& s, std::int64_t ts) {
        if (s.end || s.cancel_at != INT64_MAX) return;
        if (cfg.policy.cancel(static_cast<double>(s.in_front()), s.side == 'B' ? signal : -signal)) s.cancel_at = ts + cfg.policy.delay;
    }

    void expire(std::int64_t ts) {
        for (Sim& s : live_) {
            if (s.end) continue;
            const std::int64_t stop = std::min(s.t0 + cfg.horizon, s.cancel_at);
            if (ts < stop) continue;
            if (!cfg.rates.cancel.empty()) { double q, v; accrue(s, stop, q, v); }
            finish(s, s.cancel_at < s.t0 + cfg.horizon ? 'x' : 'h', stop);
        }
        compact();
    }
    void compact() {
        for (const Sim& s : live_) if (s.end) sims.push_back(s);
        std::erase_if(live_, [](const Sim& s) { return s.end != 0; });
    }

    // Order flow imbalance at the best quotes, decayed exponentially. Positive = buying pressure.
    void update_signal(const Top& a, const Top& b, std::int64_t ts) {
        signal *= std::exp(-static_cast<double>(ts - signal_t_) / kSec / cfg.signal_decay);
        signal_t_ = ts;
        signal += (b.bid >= a.bid ? b.bsz : 0) - (b.bid <= a.bid ? a.bsz : 0);
        signal -= (b.ask <= a.ask ? b.asz : 0) - (b.ask >= a.ask ? a.asz : 0);
    }

    std::mt19937_64 rng_;
    std::vector<Sim> live_;
    std::int64_t signal_t_ = 0, exposed_ = 0, clock_at_ = 0;
    Activity activity_[2];  // bid, ask
    double clock_[2] = {0, 0};
    std::size_t cells_ = 1;

public:
    double signal = 0;
    std::uint64_t executions = 0, front_hits = 0;
};

}  // namespace ql
