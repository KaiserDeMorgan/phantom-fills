// One symbol's displayed book with price-time priority kept explicitly.
#pragma once
#include <cstdint>
#include <functional>
#include <map>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace ql {

struct Order {
    std::uint64_t id;
    std::int64_t seq;    // arrival number: smaller means earlier in the queue
    std::int64_t t0;
    std::int64_t shares;
    std::int32_t px;
    char side;
    int prev = -1, next = -1;
    int life = -1;       // row in the order-life table
};

struct Level {
    int head = -1, tail = -1;
    std::int64_t shares = 0;
    int orders = 0;
};

struct Top { std::int32_t bid = 0, ask = 0; std::int64_t bsz = 0, asz = 0; };

class Book {
public:
    int add(std::uint64_t id, char side, std::int32_t px, std::int64_t shares, std::int64_t ts) {
        int i;
        if (free_.empty()) { i = static_cast<int>(pool_.size()); pool_.emplace_back(); }
        else { i = free_.back(); free_.pop_back(); }
        Level& L = level(side, px);
        pool_[i] = Order{id, seq_++, ts, shares, px, side, L.tail, -1, -1};
        if (L.tail >= 0) pool_[L.tail].next = i; else L.head = i;
        L.tail = i;
        L.shares += shares;
        ++L.orders;
        if (!index_.emplace(id, i).second) throw std::runtime_error("duplicate order id");
        return i;
    }

    // Take shares from an order. It leaves the queue when nothing is left; otherwise it keeps its place.
    // Returns true if the order is gone.
    bool reduce(int i, std::int64_t shares) {
        Order& o = pool_[i];
        if (shares <= 0 || shares > o.shares) throw std::runtime_error("bad reduction");
        Level& L = level(o.side, o.px);
        o.shares -= shares;
        L.shares -= shares;
        if (o.shares > 0) return false;
        if (o.prev >= 0) pool_[o.prev].next = o.next; else L.head = o.next;
        if (o.next >= 0) pool_[o.next].prev = o.prev; else L.tail = o.prev;
        if (--L.orders == 0) (o.side == 'B' ? erase(bids_, o.px) : erase(asks_, o.px));
        index_.erase(o.id);
        free_.push_back(i);
        return true;
    }

    int find(std::uint64_t id) const {
        auto it = index_.find(id);
        if (it == index_.end()) throw std::runtime_error("unknown order id");
        return it->second;
    }
    Order& at(int i) { return pool_[i]; }
    const Order& at(int i) const { return pool_[i]; }
    const Level* get(char side, std::int32_t px) const { return side == 'B' ? look(bids_, px) : look(asks_, px); }
    Top top() const {
        Top t;
        if (!bids_.empty()) { t.bid = bids_.begin()->first; t.bsz = bids_.begin()->second.shares; }
        if (!asks_.empty()) { t.ask = asks_.begin()->first; t.asz = asks_.begin()->second.shares; }
        return t;
    }
    std::int64_t next_seq() const { return seq_; }
    std::size_t live() const { return index_.size(); }

private:
    Level& level(char side, std::int32_t px) { return side == 'B' ? bids_[px] : asks_[px]; }
    template <class M> static void erase(M& m, std::int32_t px) { m.erase(px); }
    template <class M> static const Level* look(const M& m, std::int32_t px) {
        auto it = m.find(px);
        return it == m.end() ? nullptr : &it->second;
    }

    std::vector<Order> pool_;
    std::vector<int> free_;
    std::unordered_map<std::uint64_t, int> index_;
    std::map<std::int32_t, Level, std::greater<>> bids_;
    std::map<std::int32_t, Level> asks_;
    std::int64_t seq_ = 0;
};

}  // namespace ql
