// Damages a valid file at random, replays it, and expects an answer or a clean error. Never a crash.
//
//     cmake -S . -B fuzzing -DSANITIZE=ON && cmake --build fuzzing --target fuzz
//     fuzzing/fuzz FILE TRIES [MIDNIGHT]        # MIDNIGHT in UTC nanoseconds, for Databento files
#include <cstdio>
#include <fstream>
#include <iostream>
#include <iterator>
#include "engine.hpp"

int main(int argc, char** argv) {
    if (argc < 3) return 2;
    std::ifstream in(argv[1], std::ios::binary);
    std::string good((std::istreambuf_iterator<char>(in)), {});
    good.resize(std::min<std::size_t>(good.size(), 100'000));
    if (good.size() < 100) return 2;
    const std::string path = std::string(argv[1]) + ".damaged";
    std::mt19937_64 rng(1);
    int fine = 0, refused = 0;
    for (int k = 0; k < std::atoi(argv[2]); ++k) {
        std::string s = good;
        for (auto edits = 1 + rng() % 6; edits--;) {
            const std::size_t at = 8 + rng() % (s.size() - 8);
            switch (rng() % 4) {
                case 0: s[at] = static_cast<char>(rng()); break;
                case 1: s.erase(at, 1 + rng() % 40); break;
                case 2: s.insert(at, std::string(1 + rng() % 40, static_cast<char>(rng()))); break;
                case 3: s.resize(at + 1); break;
            }
            if (s.size() < 60) break;
        }
        std::ofstream(path, std::ios::binary) << s;
        ql::Config c;
        c.symbol = "SYNT";
        c.midnight = argc > 3 ? std::atoll(argv[3]) : 0;
        c.sim_every = c.snap_every = ql::kSec;
        c.horizon = 2 * ql::kSec;
        c.count_edges = {50, 1000, 20000};
        c.thin = true;
        c.gamma[0] = c.gamma[1] = -0.7;
        try { ql::Engine e(c); e.run(path); ++fine; }
        catch (const std::runtime_error&) { ++refused; }
    }
    std::remove(path.c_str());
    std::cout << fine << " replayed, " << refused << " refused\n";
}
