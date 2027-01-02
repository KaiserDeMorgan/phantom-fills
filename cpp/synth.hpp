// A market whose rules are known, written as an ITCH file. It exists to test the pipeline.
//
// Bid side: one live queue at $50.00 over a huge static order one tick lower.
// Ask side: one static order one tick above. Each resting bid cancels at rate
//     c0 * (visible lots / q0)^gamma * exp(slope * (u - 1/2)),   u = place in queue, 0 front, 1 back
// Market sells of one lot and new bids arrive at constant rates. gamma is how others react to size.
//
// The options below break the estimator's assumptions on purpose. All are off by default.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <deque>
#include <fstream>
#include <random>
#include <string>
#include <vector>

namespace ql {

struct Synth {
    double limit = 2.0, market = 0.6, c0 = 0.07, gamma = -0.7, slope = 0.0;
    int q0 = 20;
    double busy = 1.0, regime_seconds = 5.0;  // hidden regime: cancels and trades run `busy` times faster
    double excite = 0.0, decay = 20.0;        // each cancel raises the cancel rate by `excite`, fading at `decay`
    double lag = 0.0;                         // seconds before others can react to a change in size
    double news = 0.0;                        // rate of shocks: arrivals jump briefly, cancels go quiet for longer
    double tilt = 0.0;                        // chance that an order brought by news is a large one
    double hold = 0.0;                        // seconds from news until cancelling changes
    double fade = 0.0;                        // seconds: others react only to size that is new, and get used to it
    double undercut = 0.0;                    // rate at which others step in front while they can see our order
    bool mixed = false;                       // orders of 1, 1, 1, 2 or 5 lots instead of 1
};

class SynthQueue {
public:
    struct Resting { std::uint64_t id; int lots; double born; };
    SynthQueue(const Synth& p, std::uint64_t seed) : p_(p), rng_(seed) {
        for (int i = 0; i < p.q0; ++i) push();
    }
    enum Kind { kAdd, kTrade, kThrough, kCancel, kSilent };
    // `place` counts orders in front; `lots` is what joined or left.
    struct Step { double dt; Kind kind; std::uint64_t id; int place, lots; bool gone; };

    // `extra` lots are ours: one order, visible to others, with `ahead` real orders in front of it.
    // With none in front, a market sell trades with us and leaves the real queue alone.
    Step step(int extra = 0, int ahead = -1) {
        Step s{0, kSilent, 0, 0, 0, false};
        while (true) {
            const int n = static_cast<int>(q_.size());
            const double pace = busy_ ? p_.busy : 1.0;
            const int seen = std::max(1, lots_ + extra - unseen_);
            // With `fade` this is the rate once nothing in the queue is new: the most it can be when gamma < 0.
            const double h = n ? p_.c0 * pace * (p_.fade > 0 ? 1.0 : std::pow(static_cast<double>(seen) / p_.q0, p_.gamma)) : 0;
            double cancel = p_.slope == 0 ? n * h : 0;
            if (p_.slope != 0) {
                weights_.resize(q_.size());
                const bool us = extra > 0;  // our order counts in everyone's place, as any other would
                for (int i = 0; i < n; ++i)
                    cancel += weights_[i] = h * std::exp(p_.slope * ((i + (us && i >= ahead) + 0.5) / (n + us) - 0.5));
            }
            const double market = p_.market * pace, flip = p_.busy == 1.0 ? 0 : 1 / p_.regime_seconds;
            const double under = extra > 0 ? p_.undercut : 0;
            // Everything that varies between events only fades, so rates at the last event bound the rest.
            const double join = p_.limit * (1 + rush_);
            const double top = join + market + flip + under + p_.news + cancel * (1 + heat_);
            const double dt = std::exponential_distribution<double>(top)(rng_);
            if (!pending_.empty() && pending_.front().first <= now_ + dt) {  // others catch up with a size change
                const double wait = pending_.front().first - now_;
                fade(wait);
                see(pending_.front().second);
                pending_.pop_front();
                s.dt += wait;
                continue;
            }
            s.dt += dt;
            fade(dt);
            const double fresh = p_.fade > 0 ? std::pow(1 + (std::max(0.0, fresh_) + extra * ours_) / std::max(1, lots_ + extra), p_.gamma) : 1.0;
            const double heat = (1 + heat_) * (1 - 0.6 * quiet()) * fresh - 1;
            double u = std::uniform_real_distribution<double>(0, top)(rng_);
            if (u < join) {
                if (u >= p_.limit * (1 + rush_)) return s;
                push(); s.kind = kAdd; s.id = q_.back().id; s.place = n; s.lots = q_.back().lots; return s;
            }
            if ((u -= join) < market) {
                if (in_front_ > 0) { --in_front_; return s; }      // an order that stepped ahead of us took it
                s.lots = 1;
                if (n == 0 || ahead == 0) { s.kind = kThrough; return s; }
                s.kind = kTrade; s.id = q_.front().id; fresh_ -= newness(q_.front().born); resize(-1);
                if (--q_.front().lots == 0) { q_.erase(q_.begin()); s.gone = true; }
                return s;
            }
            if ((u -= market) < flip) { busy_ = !busy_; return s; }
            if ((u -= flip) < under) { ++in_front_; return s; }
            if ((u -= under) < p_.news) { rush_ += 8; news_at_ = now_; return s; }
            if ((u -= p_.news) < cancel * (1 + heat)) {
                u /= 1 + heat;
                int i = 0;
                if (p_.slope == 0) i = std::min(n - 1, static_cast<int>(u / h));
                else while (i < n - 1 && u >= weights_[i]) u -= weights_[i++];
                s.kind = kCancel; s.id = q_[i].id; s.place = i; s.lots = q_[i].lots; s.gone = true;
                fresh_ -= s.lots * newness(q_[i].born);
                resize(-s.lots); heat_ += p_.excite;
                q_.erase(q_.begin() + i);
                return s;
            }
        }
    }
    int orders() const { return static_cast<int>(q_.size()); }
    int lots() const { return lots_; }
    const std::vector<Resting>& resting() const { return q_; }
    void join() { ours_ = 1; }  // our order has just been placed
    // A copy that carries on from `elapsed` seconds after the last event, with fresh randomness.
    void branch(std::uint64_t seed, double elapsed) {
        rng_.seed(seed);
        fade(elapsed);
        for (; !pending_.empty() && pending_.front().first <= now_; pending_.pop_front()) see(pending_.front().second);
    }

private:
    void push() {
        static constexpr int kSizes[5] = {1, 1, 1, 2, 5};
        // rush / (1 + rush) is the chance that this arrival is one the news brought.
        const bool big = p_.tilt > 0 && std::uniform_real_distribution<double>(0, 1)(rng_) < p_.tilt * rush_ / (1 + rush_);
        const int lots = big ? 5 : p_.mixed ? kSizes[std::uniform_int_distribution<int>(0, 4)(rng_)] : 1;
        q_.push_back({next_id_++, lots, now_});
        if (p_.lag <= 0) fresh_ += lots;
        resize(lots);
    }
    void resize(int by) {
        lots_ += by;
        if (p_.lag > 0) { unseen_ += by; pending_.push_back({now_ + p_.lag, by}); }
    }
    void see(int by) {
        unseen_ -= by;
        if (by > 0 && p_.fade > 0) fresh_ += by * std::exp(-p_.lag / p_.fade);
    }
    double quiet() const { const double since = now_ - news_at_ - p_.hold; return since < 0 ? 0 : std::exp(-20 * since); }
    double newness(double born) const { return p_.fade > 0 && now_ - born >= p_.lag ? std::exp(-(now_ - born) / p_.fade) : 0; }
    void fade(double dt) {
        now_ += dt;
        if (p_.fade > 0) { const double k = std::exp(-dt / p_.fade); fresh_ *= k; ours_ *= k; }
        if (heat_ > 0) heat_ *= std::exp(-p_.decay * dt);
        if (rush_ > 0) rush_ *= std::exp(-300 * dt);
    }
    Synth p_;
    std::mt19937_64 rng_;
    std::vector<Resting> q_;
    std::vector<double> weights_;
    std::uint64_t next_id_ = 10;
    int lots_ = 0, in_front_ = 0;
    bool busy_ = false;
    double now_ = 0, heat_ = 0, rush_ = 0, news_at_ = -1e9, fresh_ = 0, ours_ = 0;
    std::deque<std::pair<double, int>> pending_;  // size changes others have not seen yet
    int unseen_ = 0;
};

class ItchWriter {
public:
    explicit ItchWriter(const std::string& path) : out_(path, std::ios::binary) {}
    void system(std::int64_t ts, char code) { begin('S', 0, ts); put(code, 1); end(); }
    void directory(std::int64_t ts, const std::string& sym) {
        begin('R', 1, ts); text(sym); put('Q', 1); put(' ', 1); put(100, 4); pad(14); end();
    }
    void trading(std::int64_t ts, const std::string& sym) { begin('H', 1, ts); text(sym); put('T', 1); put(' ', 1); pad(4); end(); }
    void add(std::int64_t ts, std::uint64_t id, char side, std::uint32_t sh, const std::string& sym, std::uint32_t px) {
        begin('A', 1, ts); put(id, 8); put(side, 1); put(sh, 4); text(sym); put(px, 4); end();
    }
    void exec(std::int64_t ts, std::uint64_t id, std::uint32_t sh) { begin('E', 1, ts); put(id, 8); put(sh, 4); put(++match_, 8); end(); }
    void del(std::int64_t ts, std::uint64_t id) { begin('D', 1, ts); put(id, 8); end(); }

private:
    void put(std::uint64_t v, int n) { for (int i = n - 1; i >= 0; --i) m_.push_back(static_cast<char>(v >> (8 * i) & 0xff)); }
    void pad(int n) { m_.append(static_cast<std::size_t>(n), ' '); }
    void text(std::string s) { s.resize(8, ' '); m_ += s; }
    void begin(char type, int locate, std::int64_t ts) { m_.clear(); put(type, 1); put(locate, 2); put(0, 2); put(static_cast<std::uint64_t>(ts), 6); }
    void end() {
        const char len[2] = {static_cast<char>(m_.size() >> 8), static_cast<char>(m_.size() & 0xff)};
        out_.write(len, 2); out_.write(m_.data(), static_cast<std::streamsize>(m_.size()));
    }
    std::ofstream out_;
    std::string m_;
    std::uint64_t match_ = 0;
};

inline void write_tape(const std::string& path, const Synth& p, double seconds, std::uint64_t seed) {
    constexpr std::int64_t sec = 1'000'000'000, open = 34'200 * sec, pre = open - sec;
    constexpr std::uint32_t px = 500'000, tick = 100;
    const std::string sym = "SYNT";
    ItchWriter w(path);
    w.system(pre - 5, 'O'); w.directory(pre - 4, sym); w.trading(pre - 3, sym); w.system(pre - 2, 'S');
    w.add(pre, 1, 'B', 500'000'000, sym, px - tick);
    w.add(pre, 2, 'S', 500'000'000, sym, px + tick);
    SynthQueue q(p, seed);
    for (auto& o : q.resting()) w.add(pre + 1, o.id, 'B', static_cast<std::uint32_t>(100 * o.lots), sym, px);
    w.system(open, 'Q');
    double t = 0;
    std::vector<SynthQueue::Resting> left;
    while (true) {
        left = q.resting();  // the step below may fall after the close, and then never happened
        const auto s = q.step();
        t += s.dt;
        if (t >= seconds) break;
        const std::int64_t ts = open + static_cast<std::int64_t>(t * 1e9);
        if (s.kind == SynthQueue::kAdd) w.add(ts, s.id, 'B', static_cast<std::uint32_t>(100 * s.lots), sym, px);
        else if (s.kind == SynthQueue::kTrade) w.exec(ts, s.id, 100);
        else if (s.kind == SynthQueue::kThrough) w.exec(ts, 1, 100);
        else if (s.kind == SynthQueue::kCancel) w.del(ts, s.id);
    }
    const std::int64_t end = open + static_cast<std::int64_t>(seconds * 1e9);
    w.system(end, 'M');
    left.push_back({1, 0, 0});  // clear the book, as a real session does
    left.push_back({2, 0, 0});
    for (auto& o : left) w.del(end + 1, o.id);
    w.system(end + 2, 'E'); w.system(end + 3, 'C');
}

// The counterfactual that a tape can never show. Rebuild the same path as write_tape, and at every
// placement time branch off `reps` futures in which our order of `lots` really is in the queue.
// Returns the average fill rate per placement. With visible=false others ignore us, which is replay's world.
inline std::vector<double> truth(const Synth& p, double seconds, std::uint64_t seed, double every,
                                 double horizon, int lots, bool visible, int reps) {
    std::vector<double> out;
    SynthQueue q(p, seed);
    double t = 0, next = 0;
    std::uint64_t branch = seed * 1'000'003 + 17;
    while (true) {
        const SynthQueue before = q;
        const double start = t;
        t += q.step().dt;
        while (next <= std::min(t, seconds - horizon)) {
            if (before.orders() == 0) { next += every; continue; }  // no queue to join, so no question to answer
            int filled = 0;
            for (int r = 0; r < reps; ++r) {
                SynthQueue f = before;
                f.branch(++branch, next - start);
                f.join();
                int ahead = f.orders(), left = lots;
                for (double u = 0; left > 0;) {
                    const auto s = f.step(visible ? left : 0, ahead);
                    if ((u += s.dt) > horizon) break;
                    if (s.kind == SynthQueue::kThrough) { if (ahead == 0) --left; }
                    else if (s.gone && s.place < ahead) --ahead;
                }
                filled += left == 0;
            }
            out.push_back(static_cast<double>(filled) / reps);
            next += every;
        }
        if (next > seconds - horizon || t >= seconds) break;
    }
    return out;
}

}  // namespace ql
