// Databento order-by-order files (DBN, uncompressed), turned into the same messages as an ITCH file.
//
// One ITCH message becomes several records with the same sequence number:
//   executed   Trade, Fill, Cancel     the Cancel is what reduces the book; Trade and Fill must be ignored there
//   replaced   Cancel(old), Add(new)
//   cancelled  Cancel(shares removed)
//   deleted    Cancel(all shares)
// Counting the Fill and the Cancel would take the shares out twice.
//
// A file covers one UTC day, so it opens the evening before in New York, with a snapshot of the orders still
// resting. Those records come out with negative times, which the engine ignores for everything but the book.
#pragma once
#include <cstdio>
#include <cstring>
#include <memory>
#include "itch.hpp"

namespace ql {

inline bool is_dbn(const std::string& path) {
    std::unique_ptr<std::FILE, int (*)(std::FILE*)> f(std::fopen(path.c_str(), "rb"), std::fclose);
    char head[4] = {};
    if (!f || std::fread(head, 1, 4, f.get()) != 4) return false;
    if (std::memcmp(head, "\x28\xb5\x2f\xfd", 4) == 0) throw std::runtime_error("decompress first: zstd -d " + path);
    return std::memcmp(head, "DBN", 3) == 0;
}

class MboReader {
public:
    MboReader(const std::string& path, std::int64_t midnight) : f_(std::fopen(path.c_str(), "rb"), std::fclose), midnight_(midnight) {
        unsigned char head[8];
        if (!f_ || std::fread(head, 1, 8, f_.get()) != 8) throw std::runtime_error("cannot open " + path);
        if (std::fseek(f_.get(), static_cast<long>(le(head + 4, 4)), SEEK_CUR)) throw std::runtime_error("truncated header");
        more_ = read(now_);
    }

    bool next(Msg& m) {
        while (more_) {
            const Rec r = now_;
            more_ = read(now_);
            m = Msg{};
            m.ts = r.ts - midnight_; m.id = r.id; m.side = r.side == 'A' ? 'S' : r.side;
            m.shares = r.size; m.px = static_cast<std::int32_t>(r.price / 100'000);  // 1e-9 dollars to 1e-4
            switch (r.action) {
                case 'A': m.type = 'A'; return true;
                case 'F': filled_ = r; continue;
                case 'C':
                    if (filled_.id == r.id && filled_.sequence == r.sequence) { m.type = 'E'; filled_ = Rec{}; }
                    else if (more_ && now_.action == 'A' && now_.sequence == r.sequence) {
                        m.type = 'U'; m.new_id = now_.id; m.shares = now_.size;
                        m.px = static_cast<std::int32_t>(now_.price / 100'000);
                        more_ = read(now_);
                    } else m.type = 'X';
                    return true;
                case 'T': case 'N': continue;
                case 'R': m.type = 'S'; return true;  // start of day: the book is empty anyway
                default: throw std::runtime_error("unexpected record action");  // Nasdaq has no Modify
            }
        }
        return false;
    }

    std::uint64_t gaps = 0;  // records flagged by Databento as following an unrecoverable gap (MAYBE_BAD_BOOK)

private:
    struct Rec { std::int64_t ts = 0, price = 0; std::uint64_t id = 0; std::uint32_t size = 0, sequence = 0; char action = 0, side = 0; };
    static std::uint64_t le(const unsigned char* p, int n) {
        std::uint64_t v = 0;
        while (n--) v = v << 8 | p[n];
        return v;
    }
    bool read(Rec& r) {
        unsigned char b[56];
        while (true) {
            const std::size_t got = std::fread(b, 1, 1, f_.get());
            if (got == 0) return false;
            const std::size_t len = 4u * b[0];
            if (len < 16 || std::fread(b + 1, 1, std::min<std::size_t>(len, 56) - 1, f_.get()) != std::min<std::size_t>(len, 56) - 1)
                throw std::runtime_error("truncated record");
            if (len > 56 && std::fseek(f_.get(), static_cast<long>(len - 56), SEEK_CUR)) throw std::runtime_error("truncated record");
            if (b[1] != 0xA0) continue;  // not an order record
            if (len != 56) throw std::runtime_error("unexpected record size");
            r.ts = static_cast<std::int64_t>(le(b + 8, 8)); r.id = le(b + 16, 8); r.price = static_cast<std::int64_t>(le(b + 24, 8));
            r.size = static_cast<std::uint32_t>(le(b + 32, 4)); r.action = static_cast<char>(b[38]); r.side = static_cast<char>(b[39]);
            r.sequence = static_cast<std::uint32_t>(le(b + 52, 4));
            if (r.ts < 0) throw std::runtime_error("missing timestamp");  // stored as the largest 64-bit number
            gaps += b[36] >> 2 & 1;
            return true;
        }
    }
    std::unique_ptr<std::FILE, int (*)(std::FILE*)> f_;
    std::int64_t midnight_;
    Rec now_, filled_;
    bool more_ = false;
};

}  // namespace ql
