"""Keep each day's replay as Parquet, and query all days at once with DuckDB."""
from pathlib import Path

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq


def save(rep, root, date, symbol, tables=("tob", "sims")):
    """One file per table, day and symbol. Saving a day again replaces it."""
    for name in tables:
        folder = Path(root) / name / f"date={date}" / f"symbol={symbol}"
        folder.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.table(dict(rep[name])), folder / "part.parquet", compression="zstd")


PROFIT = """
with mark as (
    select date, symbol, buy, px, "end" = ascii('f') as filled, t1 + $wait as t from {sims}
), quote as (
    select date, symbol, t, (bid + ask) / 2 as mid from {tob}
)
select date, symbol, count(*) as orders, avg(filled::int) as fill_rate,
       avg(case when filled then (case when buy then 1 else -1 end) * (mid - px) else 0 end) as profit
from mark asof join quote using (date, symbol, t)
group by all order by all
"""


def profit_by_day(root, wait):
    """Average profit per order `wait` ns after its fill, one row per day and symbol: the unit used for intervals.

    The as-of join takes the last quote at or before the mark. When several quotes share a timestamp either may be
    picked, so use markout.profit_after where the order of ties matters.
    """
    table = lambda name: f"read_parquet('{Path(root) / name}/*/*/*.parquet', hive_partitioning = true)"
    return duckdb.execute(PROFIT.format(sims=table("sims"), tob=table("tob")), {"wait": wait}).df()
