# Phantom Fills

**How wrong could a backtest's fills be?**

Many trading strategies wait in line. They post a buy or sell order at a price and hope someone trades with it. To test one, you replay a recorded day, drop in a pretend order, and see whether it would have been filled.

That replay assumes nobody would have noticed your order. If other traders would have acted differently with it there, the replay can report fills you would never have got. Those are phantom fills. This project measures one way they can happen, and says how much of the answer no recording can show.

> **Status: in progress.** The code works on generated markets. However, it has not been run on real market data yet, so there are no findings here.

## The question

When an order joins a queue at the best price, do the traders already waiting become slower to cancel?

It matters because you move up the queue when people ahead of you trade or cancel. If they would have waited longer because of your order, you would have moved up more slowly than the replay says.

## How it works

1. **Measure.** Compare how often waiting orders cancel just before and just after a real order joins them. Do it by size of order, and check whether the change lasts.
2. **Bound.** If your order only makes others more patient, and changes nothing else, the true fill rate sits between two replays: one where no cancel ever helps you, and the ordinary one.
3. **Say what you have to believe.** A change in cancelling could be a reaction to the order, or news that caused both. So the result is a table: how wrong replay would be for each share of the change that is a real reaction.

## Why there is no single corrected number

Here are two generated markets. In both, cancelling falls after orders arrive, and falls further after larger ones. In the first, all of that is a reaction. In the second, none of it is: news brings large orders and calms cancelling at the same time.

| Share of the change that is a reaction | Replay error, market 1 | Replay error, market 2 |
| --- | --- | --- |
| 100% | 3.0 points | 4.9 points |
| 50% | 1.4 | 2.4 |
| 0% | 0.0 | 0.0 |
| **True error** | **3.2** | **−0.1** |

Market 2 passes both timing checks, yet correcting it would turn a right answer into a wrong one. Finding a limit on how much could be news is the open problem.

These numbers test the method. They say nothing about real markets.

## What is here

| Folder | Contents | State |
| --- | --- | --- |
| `queuelab/` | C++20 order book that tracks every order's place in the queue, with a Python package for the statistics | 71 tests pass |
| `src/` | My own rewrite of the C++, built as I learn the language | Not started |
| `note/` | Two-page write-up of the real-data result | Not started |

## Run it

You need a C++20 compiler, CMake 3.20 or later, zlib headers and Python 3.10 or later.

```bash
cd queuelab
pip install pybind11 numpy pandas scipy statsmodels pytest duckdb pyarrow
cmake -S . -B build && cmake --build build
python3 -m pytest              # about two minutes
python3 scripts/belief.py      # about two minutes: makes the table above
```

`queuelab/README.md` covers the other experiments and the known limits.

## Data

The first stage uses Nasdaq's free [ITCH sample files](https://emi.nasdaq.com/ITCH/), for Intel (INTC) and Cisco (CSCO). The files are large and are not included here.

## What it cannot tell you

- **Whether a change in cancelling is a reaction or news.** The checks narrow it down. They do not settle it.
- **What a real order would have done.** Only placing one shows that.
- **Anything about trades or new orders changing too.** Both are left exactly as recorded.
- **How larger orders, other exchanges or other stocks behave.**

## Closest earlier work

This list is not a full review yet.

- [Dahlström, Hagströmer and Nordén (2024)](https://econpapers.repec.org/RePEc:bla:finrev:v:59:y:2024:i:1:p:181-201) study why traders cancel. Their [2017 draft](https://efmaefm.org/0EFMAMEETINGS/EFMA%20ANNUAL%20MEETINGS/2017-Athens/papers/EFMA2017_0169_fullpaper.pdf) reports that orders with more volume behind them cancel less.
- [Cheung and co-authors (2026)](https://arxiv.org/abs/2612.12087) simulate fills on Nasdaq data, assuming no market impact.
- [Danait, Zamora and Boier (2026)](https://arxiv.org/abs/2609.13597) ask how fills depend on which waiting orders cancelled, when the data show only totals.
- [microstructure](https://github.com/Chiarandini/microstructure), by Nathanael Chwojko-Srawley (MIT licence), rebuilds Nasdaq order books in Rust. It declines to simulate fills because a made-up profit curve is worse than none, and that is where this project starts. On generated data, the C++ book here matches it on every row. None of its code is included.
