"""Verification graphs and independent ground-truth references.

G1 ``underestimate``
--------------------
    SRC(6 shards x 16 i64) -> Inflate(x8, cost model lies: estimates 1:1)
        -> Transform(3x+1) -> ReduceSumAll  [NON-splittable atomic] -> Sink

The static estimate thinks each inflated shard is ~192 B; reality is ~1088 B.
A tight 4096 B budget therefore kills the fixed static wave allocation mid-way,
while the adaptive executor probes, recalibrates, shrinks batches, spills
intermediates and cold-moves the unstarted reducer's staged inputs.

G2 ``blocked_concurrency``
--------------------------
    SRC(8 shards x 8 i64) -> PROD(2x+1) -> DOWN(blocked gate, x+seq) -> Sink
                                       ^ bounded mailbox capacity 3
The downstream operator blocks on a real event for a short window; the serial
producer keeps running and blocks on the full bounded mailbox (back-pressure).
Used to verify completion order, exact values, single-owner accounting under
real concurrency, and peak-memory advantage of pointwise delivery vs static
whole-stage waves.
"""
from __future__ import annotations

import threading
from dataclasses import dataclass

from .model import Graph, Node
from .ops import (
    BlockedMapOp,
    InflateOp,
    ReduceSumAllOp,
    SinkOp,
    SourceOp,
    TransformOp,
    source_values,
)

# ---- G1 sizing -------------------------------------------------------------
N_G1 = 6
SRC_WIDTH_G1 = 16
INFLATE_FACTOR = 8
LIMIT_G1 = 5000
PROBE_WIDTH_G1 = 2

# ---- G2 sizing -------------------------------------------------------------
N_G2 = 8
SRC_WIDTH_G2 = 8
MAILBOX_CAP_G2 = 3
BLOCK_SECONDS_G2 = 0.25


@dataclass
class G1:
    graph: Graph
    sink: SinkOp
    truth_total: int
    estimated_per_shard: int
    actual_per_shard: int


def build_g1() -> G1:
    g = Graph("G1_underestimate")
    src = SourceOp(width=SRC_WIDTH_G1, base=10)
    inflate = InflateOp(factor=INFLATE_FACTOR)
    transform = TransformOp(lambda x, s: 3 * x + 1)
    reduce = ReduceSumAllOp()
    sink = SinkOp()

    g.add_node(Node("SRC", src, splittable=True))
    g.add_node(Node("Inflate", inflate, splittable=True))
    g.add_node(Node("Map", transform, splittable=True))
    g.add_node(Node("Reduce", reduce, splittable=False))  # atomic
    g.add_node(Node("Sink", sink, splittable=True))

    g.add_edge("SRC", "Inflate", capacity=N_G1)
    g.add_edge("Inflate", "Map", capacity=0)      # cut candidate (unbounded)
    g.add_edge("Map", "Reduce", capacity=0)      # accumulates all checkpoints
    g.add_edge("Reduce", "Sink", capacity=8)

    # Independent ground truth, computed with plain Python over the same math.
    total = 0
    for s in range(N_G1):
        v0 = source_values(s, SRC_WIDTH_G1, base=10)
        inflated = [x * INFLATE_FACTOR + k for x in v0
                    for k in range(INFLATE_FACTOR)]
        mapped = [3 * z + 1 for z in inflated]
        total += sum(mapped)

    est_per = src.make(0).nbytes  # static model assumes inflate is 1:1
    actual_per = inflate.apply(_FakeShard(0, src.make(0))).nbytes
    return G1(graph=g, sink=sink, truth_total=total,
               estimated_per_shard=est_per, actual_per_shard=actual_per)


@dataclass
class G2:
    graph: Graph
    sink: SinkOp
    gate: threading.Event
    truth: dict[int, list[int]]
    block_gate: threading.Event


def _prod_fn(x: int, seq: int) -> int:
    return x * 2 + 1


def _down_fn(x: int, seq: int) -> int:
    return x + seq


def g2_truth(seq: int) -> list[int]:
    return [_down_fn(_prod_fn(x, seq), seq)
            for x in source_values(seq, SRC_WIDTH_G2, base=100)]


def build_g2(mailbox_capacity: int = MAILBOX_CAP_G2,
             gate: threading.Event | None = None,
             source_capacity: int = N_G2) -> G2:
    g = Graph("G2_blocked_concurrency")
    src = SourceOp(width=SRC_WIDTH_G2, base=100)
    block_gate = gate or threading.Event()  # closed by default
    down = BlockedMapOp(block_gate, _down_fn)
    sink = SinkOp()

    g.add_node(Node("SRC", src, splittable=True))
    g.add_node(Node("PROD", TransformOp(_prod_fn), splittable=True))
    g.add_node(Node("DOWN", down, splittable=True))
    g.add_node(Node("SINK", sink, splittable=True))

    # Small source mailbox paces injection through the pipeline; the
    # PROD->DOWN mailbox is the explicit bounded back-pressure buffer.
    g.add_edge("SRC", "PROD", capacity=source_capacity)
    g.add_edge("PROD", "DOWN", capacity=mailbox_capacity)
    g.add_edge("DOWN", "SINK", capacity=N_G2)

    truth = {s: g2_truth(s) for s in range(N_G2)}
    return G2(graph=g, sink=sink, gate=block_gate, truth=truth,
              block_gate=block_gate)


class _FakeShard:
    """Minimal shard stand-in for cost probing outside the runtime."""

    def __init__(self, seq: int, data):
        self.seq = seq
        self.data = data
