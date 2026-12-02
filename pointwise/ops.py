"""Concrete operators for the verification graphs.

All arithmetic is deterministic integer math so an independent plain-Python
reference in ``scenarios.py`` can check result values exactly.
"""
from __future__ import annotations

import threading
from typing import Callable, Optional

from .model import Op, Shard, ShardData


def source_values(seq: int, width: int = 16, base: int = 10) -> list[int]:
    """Deterministic source vector for shard ``seq``."""
    return [seq * 1000 + j * base for j in range(width)]


class SourceOp(Op):
    """Builds the payload of a source shard (used by the controller)."""

    name = "source"

    def __init__(self, width: int = 16, base: int = 10):
        self.width = width
        self.base = base

    def make(self, seq: int) -> ShardData:
        return ShardData(source_values(seq, self.width, self.base))

    def apply(self, shard: Shard) -> ShardData:  # pragma: no cover
        return self.make(shard.seq)


class InflateOp(Op):
    """Splittable 'explode/tiling' operator whose cardinality is under-estimated.

    The static cost model assumes 1:1 bytes (``estimated_output_bytes`` returns
    the input size); the real operator emits ``factor`` copies per value, so
    actual output bytes are ~``factor`` x the estimate.  This is the
    underestimation adversary for G1.
    """

    name = "inflate"

    def __init__(self, factor: int = 8):
        self.factor = factor

    def apply(self, shard: Shard) -> ShardData:
        src = shard.data.to_list()
        out: list[int] = []
        f = self.factor
        for x in src:
            for k in range(f):
                out.append(x * f + k)
        return ShardData(out)

    def estimated_output_bytes(self, input_bytes: int, shard_count: int = 1) -> int:
        # Deliberately wrong: the planner's a priori model thinks inflation is
        # a cheap same-size map.
        return input_bytes


class TransformOp(Op):
    """Splittable pointwise transform ``y = fn(x)``; byte size unchanged."""

    name = "transform"

    def __init__(self, fn: Callable[[int, int], int]):
        # fn receives (value, shard_seq) so per-shard identity can be mixed in.
        self.fn = fn

    def apply(self, shard: Shard) -> ShardData:
        seq = shard.seq
        return ShardData(self.fn(x, seq) for x in shard.data.to_list())

    def estimated_output_bytes(self, input_bytes: int, shard_count: int = 1) -> int:
        return input_bytes


class BlockedMapOp(Op):
    """Splittable downstream operator with a temporary blocking gate.

    Every shard processed by this node first waits on ``gate``.  The gate is
    closed by the scenario to simulate a downstream that is temporarily
    blocked (slow startup / lock / external stall); the harness opens it after
    a controlled delay.  With a single serial worker the node holds one
    shard in its working set while upstream shards pile into the bounded
    mailbox -- the concurrency/backpressure adversary for G2.
    """

    name = "blocked_map"

    def __init__(self, gate: "threading.Event", fn: Callable[[int, int], int],
                 block_log: Optional[list] = None):
        self.gate = gate
        self.fn = fn
        self.block_log = block_log  # optional list to record block waits

    def apply(self, shard: Shard) -> ShardData:
        if not self.gate.is_set():
            # Real blocking wait on a real threading event.
            self.gate.wait(timeout=30.0)
        seq = shard.seq
        return ShardData(self.fn(x, seq) for x in shard.data.to_list())

    def estimated_output_bytes(self, input_bytes: int, shard_count: int = 1) -> int:
        return input_bytes


class ReduceSumAllOp(Op):
    """NON-splittable atomic global reduction: sum every value of every shard.

    The node runs as one indivisible task in one segment -- no cut may split
    its gather.  It consumes shards through the atomic context one at a time
    (reload-from-disk + release) so its resident footprint stays O(1) shard,
    but scheduling-wise it is a single atomic operator.
    """

    name = "reduce_sum_all"
    atomic = True

    def apply_all(self, shards: list[Shard], ctx=None) -> ShardData:
        total = 0
        for sh in shards:
            if ctx is not None:
                data = ctx.load(sh)
                total += sum(data.to_list())
                ctx.consume(sh)
            else:  # pragma: no cover - direct call convenience
                data = sh.data
                if not isinstance(data, ShardData):
                    raise RuntimeError("reduce expects loaded shards")
                total += sum(data.to_list())
        return ShardData([total])

    def estimated_output_bytes(self, input_bytes: int, shard_count: int = 1) -> int:
        return 64 + 48  # one scalar shard


class SinkOp(Op):
    """Terminal splittable sink: records each shard's values in arrival order."""

    name = "sink"

    def __init__(self, records: Optional[list[tuple[int, list[int]]]] = None):
        self.records: list[tuple[int, list[int]]] = records if records is not None else []
        self._lock = threading.Lock()

    def apply(self, shard: Shard) -> ShardData:
        values = shard.data.to_list()
        with self._lock:
            self.records.append((shard.seq, values))
        return shard.data  # pass through; runtime collects the result shard
