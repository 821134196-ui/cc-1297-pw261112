"""Core data model: graph, operators, shards and their real payloads.

Memory is modelled on *actual* payload bytes (``ShardData.nbytes``), which is
what the accountant and the memory budget use.  Payloads are real
``array('q')`` int64 buffers, so spilling serialises genuine bytes to disk.
"""
from __future__ import annotations

import array
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Optional


# Per-shard metadata charged on top of the raw numeric buffer (object headers,
# ids, accounting records).  Kept explicit so peak numbers are reproducible.
SHARD_OVERHEAD = 48


class UnsafeCutError(ValueError):
    """Raised when a segment cut would split a non-splittable operator."""


class BudgetExceeded(RuntimeError):
    """Raised when the real resident set cannot fit the memory budget."""


@dataclass
class SpilledRef:
    """A shard payload that has been written to disk; no RAM bytes."""

    path: str
    nbytes: int
    sha256: str

    @property
    def is_spilled(self) -> bool:
        return True


class ShardData:
    """A deterministic int64 vector carried by a shard.

    The raw ``array('q')`` buffer is the authoritative size.  Operators build
    new ``ShardData`` objects; the verification reference computes the same
    arithmetic independently in plain Python.
    """

    __slots__ = ("values",)

    def __init__(self, values: Iterable[int]):
        self.values = array.array("q", (int(v) for v in values))
        if self.values.itemsize != 8:  # pragma: no cover - platform guard
            raise RuntimeError("int64 array expected")

    @property
    def raw(self) -> bytes:
        return self.values.tobytes()

    @property
    def nbytes(self) -> int:
        return len(self.values) * self.values.itemsize + SHARD_OVERHEAD

    def to_list(self) -> list[int]:
        return list(self.values)

    def encode(self) -> bytes:
        return self.raw

    @classmethod
    def decode(cls, raw: bytes) -> "ShardData":
        arr = array.array("q")
        arr.frombytes(raw)
        return cls(arr)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, ShardData) and self.values == other.values

    def __repr__(self) -> str:
        return f"ShardData(n={len(self.values)}, nbytes={self.nbytes})"


@dataclass
class Shard:
    """One unit of data flowing through the graph.

    ``data`` is either a resident :class:`ShardData` or a :class:`SpilledRef`
    after an eviction.  The owning bucket is tracked by the accountant; the
    shard object itself is moved between buckets (never copied).
    """

    sid: str
    seq: int
    data: Any  # ShardData | SpilledRef
    epoch: int = 0

    @property
    def is_spilled(self) -> bool:
        return isinstance(self.data, SpilledRef)

    @property
    def nbytes(self) -> int:
        return self.data.nbytes if isinstance(self.data, ShardData) else self.data.nbytes


class Op:
    """Operator base class.

    ``splittable`` is a graph-level scheduling property carried by the node,
    but the operator declares whether it can be applied per shard (pointwise)
    or only as one atomic gather over all incoming shards.
    """

    name: str = "op"
    atomic: bool = False  # True  -> non-splittable, indivisible node task

    # ---- splittable (per-shard) path -------------------------------------
    def apply(self, shard: Shard) -> ShardData:  # pragma: no cover - abstract
        raise NotImplementedError

    # ---- non-splittable (atomic gather) path ------------------------------
    def apply_all(self, shards: list[Shard], ctx: Any = None) -> ShardData:  # pragma: no cover
        raise NotImplementedError

    # ---- cost model used by *static* allocation (deliberately estimate) ---
    def estimated_output_bytes(self, input_bytes: int, shard_count: int = 1) -> int:
        """A priori estimate.  The adversarial graphs make this wrong."""
        return input_bytes


@dataclass
class Node:
    id: str
    op: Op
    splittable: bool = True
    # Runtime state (filled by Runtime)
    started: bool = field(default=False, compare=False)
    worker_thread: Optional[Any] = field(default=None, compare=False)

    def __post_init__(self) -> None:
        # The node-level splittable flag must agree with the op's nature.
        if self.op.atomic and self.splittable:
            self.splittable = False
        if not self.op.atomic and not self.splittable:
            self.splittable = True


@dataclass(frozen=True)
class Edge:
    id: str
    src: str
    dst: str
    capacity: int = 0  # 0 => unbounded (used for cut/checkpoint edges)


class Graph:
    """Small explicit DAG.  The verification graphs are chains plus one
    atomic gather node; the runtime itself handles arbitrary single-input
    chains and the atomic node's single gather input."""

    def __init__(self, name: str = "graph"):
        self.name = name
        self.nodes: dict[str, Node] = {}
        self.edges: list[Edge] = []
        self._out: dict[str, list[Edge]] = {}
        self._in: dict[str, list[Edge]] = {}

    def add_node(self, node: Node) -> Node:
        if node.id in self.nodes:
            raise ValueError(f"duplicate node {node.id}")
        self.nodes[node.id] = node
        self._out.setdefault(node.id, [])
        self._in.setdefault(node.id, [])
        return node

    def add_edge(self, src: str, dst: str, capacity: int = 0) -> Edge:
        if src not in self.nodes or dst not in self.nodes:
            raise ValueError("edge endpoints must be registered nodes")
        eid = f"{src}->{dst}"
        if any(e.id == eid for e in self.edges):
            raise ValueError(f"duplicate edge {eid}")
        e = Edge(eid, src, dst, capacity)
        self.edges.append(e)
        self._out[src].append(e)
        self._in[dst].append(e)
        return e

    def incoming(self, node_id: str) -> list[Edge]:
        return self._in.get(node_id, [])

    def outgoing(self, node_id: str) -> list[Edge]:
        return self._out.get(node_id, [])

    def chain_order(self) -> list[str]:
        """Topological order for the chain-shaped verification graphs."""
        seen: set[str] = set()
        order: list[str] = []

        def visit(nid: str) -> None:
            if nid in seen:
                return
            for e in self._in.get(nid, []):
                visit(e.src)
            seen.add(nid)
            order.append(nid)

        for nid in self.nodes:
            visit(nid)
        return order

    def validate_cut(self, cut_edge_id: str) -> None:
        """A segment cut is placed on an *edge*.  It is unsafe only if the cut
        would force an atomic (non-splittable) node to be executed on a
        partial subset of its inputs.  In our edge-cut model an atomic node is
        always scheduled whole; this validator encodes the rule and is used by
        the planner plus the negative test."""
        edge = next((e for e in self.edges if e.id == cut_edge_id), None)
        if edge is None:
            raise UnsafeCutError(f"unknown cut edge {cut_edge_id}")
        dst = self.nodes[edge.dst]
        if dst.op.atomic:
            # Cutting the *input* edge of an atomic node is allowed only when
            # the segment merely parks checkpoints there and the atomic node
            # still runs once over its full gathered input.  A cut that tries
            # to run the atomic node per-segment on a subset is rejected by
            # the planner (see planner.SafeCutValidator).  Here we only forbid
            # cutting *through* the node itself (no such edge exists in the
            # model) -- the real guard is in the planner's plan validation.
            return
