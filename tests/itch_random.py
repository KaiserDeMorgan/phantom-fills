"""Random but legal ITCH streams, plus a slow and obvious order book to check the engine against."""
import random
import struct

OPEN = 34_200 * 10**9


def frame(kind, ts, body, locate=1):
    m = kind.encode() + struct.pack(">HH", locate, 0) + ts.to_bytes(6, "big") + body
    return struct.pack(">H", len(m)) + m


def stream(path, n, seed):
    """Write `n` random book messages. Executions always hit the oldest order at the best price."""
    rng, ts, next_id = random.Random(seed), OPEN, 1
    book = {}  # id -> [side, px, shares], in arrival order
    tops = []
    best = lambda s: (max if s == "B" else min)((o[1] for o in book.values() if o[0] == s), default=0)
    size = lambda s, px: sum(o[2] for o in book.values() if o[0] == s and o[1] == px)
    price = lambda s: 500_000 + (-100 if s == "B" else 100) * rng.randint(1, 5)
    with open(path, "wb") as f:
        f.write(frame("S", ts - 9, b"O", 0) + frame("R", ts - 8, b"TEST    " + b"Q " + struct.pack(">I", 100) + b" " * 14)
                + frame("H", ts - 7, b"TEST    T" + b" " * 5) + frame("S", ts - 1, b"Q", 0))
        for _ in range(n):
            ts += rng.randint(0, 1000)
            kind = rng.choice("AAAFXDUEEC") if len(book) > 6 else "A"
            if kind in "AF":
                side, px, sh = rng.choice("BS"), 0, rng.choice([1, 50, 100, 300])
                px = price(side)
                body = struct.pack(">QcI8sI", next_id, side.encode(), sh, b"TEST    ", px)
                f.write(frame(kind, ts, body + (b"MPID" if kind == "F" else b"")))
                book[next_id] = [side, px, sh]
                next_id += 1
            elif kind in "EC":
                side = rng.choice("BS")
                px = best(side)
                hit = next((i for i, o in book.items() if o[0] == side and o[1] == px), None)
                if hit is None:
                    continue
                sh = rng.randint(1, book[hit][2])
                f.write(frame(kind, ts, struct.pack(">QIQ", hit, sh, 1) + (b"Y" + struct.pack(">I", px) if kind == "C" else b"")))
                book[hit][2] -= sh
                if book[hit][2] == 0:
                    del book[hit]
            else:
                i = rng.choice(list(book))
                if kind == "X" and book[i][2] > 1:
                    sh = rng.randint(1, book[i][2] - 1)
                    f.write(frame("X", ts, struct.pack(">QI", i, sh)))
                    book[i][2] -= sh
                elif kind == "U":
                    side, sh = book.pop(i)[0], rng.choice([50, 100])
                    px = price(side)
                    f.write(frame("U", ts, struct.pack(">QQII", i, next_id, sh, px)))
                    book[next_id] = [side, px, sh]
                    next_id += 1
                else:
                    f.write(frame("D", ts, struct.pack(">Q", i)))
                    del book[i]
            b, a = best("B"), best("S")
            tops.append((ts, b, a, size("B", b), size("S", a)))
        for i in list(book):
            f.write(frame("D", 57_601 * 10**9, struct.pack(">Q", i)))
        f.write(frame("S", 57_602 * 10**9, b"C", 0))
    return tops
