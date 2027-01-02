// Nasdaq TotalView-ITCH 5.0: read length-prefixed messages (plain or gzip) and
// decode only the types that change the visible book.
#pragma once
#include <zlib.h>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace ql {

struct Msg {
    char type = 0;
    std::uint16_t locate = 0;
    std::int64_t ts = 0;      // nanoseconds since midnight
    std::uint64_t id = 0;     // order reference
    std::uint64_t new_id = 0; // U only
    char side = 0;            // 'B' or 'S', A and F only; trading state for H
    std::int64_t shares = 0;
    std::int32_t px = 0;      // units of $0.0001
    char stock[9] = {};
};

inline std::uint64_t be(const unsigned char* p, int n) {
    std::uint64_t v = 0;
    for (int i = 0; i < n; ++i) v = v << 8 | p[i];
    return v;
}

class Reader {
public:
    explicit Reader(const std::string& path) : f_(gzopen(path.c_str(), "rb")), buf_(1 << 20) {
        if (!f_) throw std::runtime_error("cannot open " + path);
        gzbuffer(f_, 1 << 20);
    }
    ~Reader() { gzclose(f_); }
    Reader(const Reader&) = delete;
    Reader& operator=(const Reader&) = delete;

    // Returns false at a clean end of file. A torn message is an error, never a silent stop.
    bool next(Msg& m) {
        if (!fill(2)) return false;
        const auto len = static_cast<std::size_t>(be(&buf_[pos_], 2));
        if (len == 0) return false;
        if (!fill(2 + len)) throw std::runtime_error("truncated message");
        decode(&buf_[pos_ + 2], len, m);
        pos_ += 2 + len;
        return true;
    }

private:
    bool fill(std::size_t need) {
        if (end_ - pos_ >= need) return true;
        std::memmove(buf_.data(), &buf_[pos_], end_ - pos_);
        end_ -= pos_;
        pos_ = 0;
        while (end_ < need) {
            const int n = gzread(f_, &buf_[end_], static_cast<unsigned>(buf_.size() - end_));
            if (n < 0) throw std::runtime_error("read error");
            if (n == 0) {
                if (end_ != 0) throw std::runtime_error("truncated file");
                return false;
            }
            end_ += static_cast<std::size_t>(n);
        }
        return true;
    }

    static void decode(const unsigned char* p, std::size_t len, Msg& m) {
        auto need = [&](std::size_t n) {
            if (len != n) throw std::runtime_error(std::string("bad length for type ") + m.type);
        };
        m = Msg{};
        m.type = static_cast<char>(p[0]);
        if (len < 11) throw std::runtime_error("message too short");
        m.locate = static_cast<std::uint16_t>(be(p + 1, 2));
        m.ts = static_cast<std::int64_t>(be(p + 5, 6));
        switch (m.type) {
            case 'H': need(25); std::memcpy(m.stock, p + 11, 8); m.side = static_cast<char>(p[19]); break;  // trading state, kept in `side`
            case 'R': need(39); std::memcpy(m.stock, p + 11, 8); break;
            case 'F': need(40); [[fallthrough]];
            case 'A':
                if (m.type == 'A') need(36);
                m.id = be(p + 11, 8); m.side = static_cast<char>(p[19]);
                m.shares = static_cast<std::int64_t>(be(p + 20, 4));
                m.px = static_cast<std::int32_t>(be(p + 32, 4));
                break;
            case 'E': need(31); goto exec;
            case 'C': need(36); exec: m.id = be(p + 11, 8); m.shares = static_cast<std::int64_t>(be(p + 19, 4)); break;
            case 'X': need(23); m.id = be(p + 11, 8); m.shares = static_cast<std::int64_t>(be(p + 19, 4)); break;
            case 'D': need(19); m.id = be(p + 11, 8); break;
            case 'U':
                need(35); m.id = be(p + 11, 8); m.new_id = be(p + 19, 8);
                m.shares = static_cast<std::int64_t>(be(p + 27, 4));
                m.px = static_cast<std::int32_t>(be(p + 31, 4));
                break;
            case 'S': case 'Y': case 'L': case 'V': case 'W': case 'K': case 'J':
            case 'P': case 'Q': case 'B': case 'I': case 'N': case 'O': break;  // no effect on displayed orders
            default: throw std::runtime_error("unknown message type");
        }
    }

    gzFile f_;
    std::vector<unsigned char> buf_;
    std::size_t pos_ = 0, end_ = 0;
};

}  // namespace ql
