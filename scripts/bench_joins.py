"""Time one as-of join four ways: the price a fixed time after each fill. Run it alone on the machine.

    python3 scripts/bench_joins.py [million quotes]
"""
import os
import sys
import tempfile
import time

import duckdb
import numpy as np
import pandas as pd
import polars as pl

N = int(float(sys.argv[1] if len(sys.argv) > 1 else 20) * 1e6)
M = N // 20
rng = np.random.default_rng(0)
t = np.cumsum(rng.integers(1, 2_000_000, N))          # distinct, sorted
mid = 500_000 + np.cumsum(rng.integers(-1, 2, N)).astype(float)
mark = np.sort(rng.integers(t[0], t[-1], M))
quotes, marks = pl.DataFrame({"t": t, "mid": mid}), pl.DataFrame({"t": mark})
qp, mp = pd.DataFrame({"t": t, "mid": mid}), pd.DataFrame({"t": mark})
folder = tempfile.mkdtemp()
quotes.write_parquet(f"{folder}/q.parquet"); marks.write_parquet(f"{folder}/m.parquet")
SQL = "select avg(q.mid) from {m} m asof join {q} q on m.t >= q.t"
con = duckdb.connect()
con.register("q", quotes.to_arrow()); con.register("m", marks.to_arrow())
ways = {
    "numpy searchsorted": lambda: mid[np.searchsorted(t, mark, side="right") - 1].mean(),
    "polars join_asof": lambda: marks.join_asof(quotes, on="t")["mid"].mean(),
    "pandas merge_asof": lambda: pd.merge_asof(mp, qp, on="t")["mid"].mean(),
    "duckdb, in memory": lambda: con.execute(SQL.format(m="m", q="q")).fetchone()[0],
    "duckdb, from parquet": lambda: con.execute(SQL.format(m=f"'{folder}/m.parquet'", q=f"'{folder}/q.parquet'")).fetchone()[0],
}
print(f"{N:,} quotes, {M:,} marks, {os.cpu_count()} cores, best of 5")
want = None
for name, f in ways.items():
    best = np.inf
    for _ in range(5):
        s = time.perf_counter(); got = f(); best = min(best, time.perf_counter() - s)
    want = got if want is None else want
    assert abs(got - want) < 1e-6 * abs(want), name
    print(f"  {name:<22}{best * 1e3:9.0f} ms")
print(f"  parquet file: {os.path.getsize(folder + '/q.parquet') / 1e6:.0f} MB")
