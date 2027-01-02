"""Check the C++ book, row by row, against microstructure: a separate Rust project by Nathanael Chwojko-Srawley (MIT licence).

    https://github.com/Chiarandini/microstructure

    cargo run --release -- FILE --symbols INTC --session-only --out-dir out     (in that project)
    python3 scripts/compare_with_rust.py FILE INTC out/<file stem>_INTC.csv.gz
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import queuelab as ql

itch, symbol, csv = sys.argv[1:4]
c = ql.Config()
c.symbol = symbol
mine = pd.DataFrame(ql.replay(itch, c)["tob"])
rust = pd.read_csv(csv)
rust = rust[rust["event"].isin(["add", "cancel", "trade", "replace"])]
cols = {"t": "ts_ns", "bid": "bid_px_after", "ask": "ask_px_after", "bsz": "bid_sz_after", "asz": "ask_sz_after"}
if len(mine) != len(rust):
    sys.exit(f"row counts differ: C++ {len(mine):,}, Rust {len(rust):,}")
for a, b in cols.items():
    bad = np.flatnonzero(mine[a].to_numpy() != rust[b].fillna(0).to_numpy())
    if len(bad):
        sys.exit(f"{a}: {len(bad):,} rows differ, first at {bad[0]:,}")
print(f"{symbol}: all {len(mine):,} rows match")
