"""Rewrite an ITCH file as a Databento file, following Databento's published rules for Nasdaq.

databento.com/docs/datasets/xnas-itch: an execution becomes Trade, Fill, Cancel; a replace becomes Cancel then Add;
records from one message share a sequence number.
"""
import struct

DAY = 1_760_000_000 * 10**9  # an arbitrary "midnight" in UTC nanoseconds


def record(ts, order, price, size, action, side, sequence):
    return struct.pack("<BBHIQQqIBBccQiI", 14, 0xA0, 2, 1, DAY + ts, order, price * 100_000, size, 0, 0,
                       action.encode(), side.encode(), DAY + ts, 0, sequence)


def records(itch):
    """(ts, order id, price, size, action, side, sequence) for every order record."""
    data, i, seq, live = open(itch, "rb").read(), 0, 0, {}
    while i < len(data):
        n = struct.unpack_from(">H", data, i)[0]
        m, i, seq = data[i + 2:i + 2 + n], i + 2 + n, seq + 1
        kind, ts = chr(m[0]), int.from_bytes(m[5:11], "big")
        if kind in "AF":
            oid, side, sh = struct.unpack_from(">QcI", m, 11)
            px = struct.unpack_from(">I", m, 32)[0]
            side = "B" if side == b"B" else "A"
            live[oid] = [side, px, sh]
            yield ts, oid, px, sh, "A", side, seq
        elif kind in "ECXD":
            oid = struct.unpack_from(">Q", m, 11)[0]
            o = live[oid]
            sh = o[2] if kind == "D" else struct.unpack_from(">I", m, 19)[0]
            if kind in "EC":
                yield ts, 0, o[1], sh, "T", "A" if o[0] == "B" else "B", seq
                yield ts, oid, o[1], sh, "F", o[0], seq
            yield ts, oid, o[1], sh, "C", o[0], seq
            o[2] -= sh
            if not o[2]:
                del live[oid]
        elif kind == "U":
            old, new, sh, px = struct.unpack_from(">QQII", m, 11)
            side, was, size = live.pop(old)
            live[new] = [side, px, sh]
            yield ts, old, was, size, "C", side, seq
            yield ts, new, px, sh, "A", side, seq


def convert(itch, dbn):
    with open(dbn, "wb") as f:
        f.write(b"DBN\x03" + struct.pack("<I", 100) + bytes(100))
        for r in records(itch):
            f.write(record(*r))
