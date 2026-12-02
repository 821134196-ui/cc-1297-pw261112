"""Threaded local runtime for the shard graph.

Concurrency model
-----------------
* One daemon worker thread per graph node (a node is processed serially;
  independent nodes in a chain overlap as a pipeline).
* Edges are bounded ``queue.Queue`` mailboxes.  A full mailbox blocks the
  producer via real back-pressure; shards sitting in a mailbox are owned by
  that edge bucket and counted exactly once.
* An edge ``Gate`` can be closed to arm a segment cut: the downstream worker
  waits at the gate while shards park in the (unbounded) cut mailbox as
  checkpoints.  Opening the gate resumes the next segment.
* A :class:`~pointwise.ops.BlockedMapOp` blocks inside its operator on a real
  ``threading.Event`` to emulate a temporarily blocked downstream.

Memory pressure actions are executed by :meth:`Runtime.pressure_relieve`:
spill queued intermediate shards to disk and cold-move the staged inputs of
nodes that have not started yet.
"""
from __future__ import annotations

import os
import queue
import threading
import time
import traceback
from dataclasses import dataclass, field
from typing import Any, Optional

from .accounting import Accountant
from .model import BudgetExceeded, Graph, Shard, ShardData, SpilledRef
from .spill import SpillStore


@dataclass
class Event:
    seq: int
    t: float
    kind: str
    node: Optional[str] = None
    shard: Optional[str] = None
    nbytes: Optional[int] = None
    detail: dict[str, Any] = field(default_factory=dict)


class EventLog:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._events: list[Event] = []
        self._seq = 0
        self.t0 = time.monotonic()

    def add(self, kind: str, node: str | None = None, shard: str | None = None,
            nbytes: int | None = None, **detail: Any) -> Event:
        with self._lock:
            self._seq += 1
            ev = Event(self._seq, time.monotonic() - self.t0, kind, node, shard,
                       nbytes, detail)
            self._events.append(ev)
            return ev

    def all(self) -> list[Event]:
        with self._lock:
            return list(self._events)

    def kinds(self, kind: str) -> list[Event]:
        return [e for e in self.all() if e.kind == kind]

    def reset_clock(self) -> None:
        with self._lock:
            self.t0 = time.monotonic()


class Gate:
    """A simple open/closed barrier backed by a threading.Event."""

    def __init__(self, open_: bool = True):
        self._ev = threading.Event()
        if open_:
            self._ev.set()

    def wait(self, timeout: Optional[float] = None) -> bool:
        return self._ev.wait(timeout)

    def open(self) -> None:
        self._ev.set()

    def close(self) -> None:
        self._ev.clear()

    @property
    def is_open(self) -> bool:
        return self._ev.is_set()


@dataclass
class Completion:
    seq: int
    t: float
    shard_seq: int
    sid: str
    node: str


class Runtime:
    def __init__(self, graph: Graph, accountant: Accountant, store: SpillStore,
                 atomic_counts: Optional[dict[str, int]] = None,
                 log: Optional[EventLog] = None,
                 adaptive_memory: bool = True):
        self.graph = graph
        self.acc = accountant
        self.store = store
        self.log = log or EventLog()
        self.atomic_counts = atomic_counts or {}
        # Dynamic executor reacts to allocation pressure by evicting; the
        # static baseline runs with False so a wrong estimate + real cap
        # produces a genuine BudgetExceeded instead of self-healing.
        self.adaptive_memory = adaptive_memory

        self.stop_event = threading.Event()
        self.fatal = threading.Event()
        self.error: Optional[BaseException] = None

        self._reg_lock = threading.Lock()
        self.shards: dict[str, Shard] = {}

        self._cond = threading.Condition()
        self.put_counts: dict[str, int] = {e.id: 0 for e in graph.edges}
        self.gate: dict[str, Gate] = {e.id: Gate(open_=True) for e in graph.edges}
        self.mailbox: dict[str, queue.Queue] = {
            e.id: queue.Queue(maxsize=e.capacity) for e in graph.edges
        }

        self._comp_lock = threading.Lock()
        self._comp_cond = threading.Condition(self._comp_lock)
        self.completions: list[Completion] = []

        self._threads: list[threading.Thread] = []
        self._started_nodes: set[str] = set()
        self._started_lock = threading.Lock()

        # counters for the verification report
        self.spill_count = 0
        self.move_node_count = 0
        self.reload_count = 0

    # ------------------------------------------------------------------ life
    def start(self) -> None:
        for nid, node in self.graph.nodes.items():
            # Source nodes have no input edge: the controller injects their
            # payloads directly (the source Op is a pure payload factory).
            if not self.graph.incoming(nid):
                node.started = True  # factory node is "ready" by construction
                self.log.add("SOURCE_NODE_READY", node=nid)
                continue
            t = threading.Thread(
                target=self._node_loop, args=(node.id,),
                name=f"node-{nid}", daemon=True,
            )
            node.worker_thread = t
            self._threads.append(t)
            t.start()
        self.log.add("RUNTIME_START", nodes=list(self.graph.nodes))

    def shutdown(self, join_timeout: float = 2.0) -> None:
        self.stop_event.set()
        # open all gates so gated workers can unwind
        for g in self.gate.values():
            g.open()
        for t in self._threads:
            t.join(timeout=join_timeout)
        self.log.add("RUNTIME_STOP", error=repr(self.error) if self.error else None)

    def fail(self, exc: BaseException, where: str = "") -> None:
        if self.fatal.is_set():
            return
        self.error = exc
        self.fatal.set()
        self.log.add("RUNTIME_FATAL", detail=where, error=repr(exc),
                     traceback=traceback.format_exc(limit=3))

    def _check_fatal(self) -> None:
        if self.fatal.is_set():
            raise RuntimeError(f"runtime failed earlier: {self.error!r}")

    # --------------------------------------------------------------- inject
    def inject(self, seq: int, data: ShardData, edge_id: Optional[str] = None,
                sid: Optional[str] = None) -> Shard:
        self._check_fatal()
        eid = edge_id or self.graph.edges[0].id
        edge = next(e for e in self.graph.edges if e.id == eid)
        shard = Shard(sid=sid or f"s{seq}", seq=seq, data=data)
        # Accountant commit and registry publication happen under one lock
        # hold (acc -> registry order), so the invariant watcher can never
        # observe a counted-but-unregistered shard.
        self.admit_shard(shard, f"mb:{edge.id}")
        self._put_edge(edge, shard)
        self.log.add("SOURCE_INJECT", node=None, shard=shard.sid,
                     nbytes=data.nbytes, edge=edge.id, seq=seq)
        return shard

    def _put_edge(self, edge, shard: Shard) -> None:
        q = self.mailbox[edge.id]
        while not self.stop_event.is_set() and not self.fatal.is_set():
            try:
                q.put(shard, timeout=0.1)
                break
            except queue.Full:
                continue
        else:
            raise RuntimeError("stop while putting to mailbox")
        with self._cond:
            self.put_counts[edge.id] += 1
            self._cond.notify_all()

    def _get_edge(self, edge, timeout: float = 0.2) -> Optional[Shard]:
        q = self.mailbox[edge.id]
        try:
            return q.get(timeout=timeout)
        except queue.Empty:
            return None

    # ----------------------------------------------------------- cut gates
    def arm_cut(self, edge_id: str) -> None:
        """Close the gate on ``edge_id``: the downstream node pauses and all
        shards dispatched to this edge accumulate as cut checkpoints."""
        self.gate[edge_id].close()
        self.log.add("CUT_ARMED", edge=edge_id)

    def open_cut(self, edge_id: str) -> None:
        self.gate[edge_id].open()
        self.log.add("CUT_OPENED", edge=edge_id)

    def wait_edge_count(self, edge_id: str, n: int, timeout: float = 10.0) -> bool:
        deadline = time.monotonic() + timeout
        with self._cond:
            while self.put_counts.get(edge_id, 0) < n:
                if self.fatal.is_set():
                    return False
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False
                self._cond.wait(timeout=min(0.1, remaining))
        return True

    def wait_completions(self, n: int, timeout: float = 10.0) -> bool:
        deadline = time.monotonic() + timeout
        with self._comp_cond:
            while len(self.completions) < n:
                if self.fatal.is_set():
                    return False
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False
                self._comp_cond.wait(timeout=min(0.1, remaining))
        return len(self.completions) >= n

    def completion_order(self) -> list[int]:
        with self._comp_lock:
            return [c.shard_seq for c in self.completions]

    def check_invariants(self) -> list[str]:
        """Atomic single-owner invariant check over the live registry.

        Holds the accountant lock and the registry lock together so the scan
        cannot observe a half-applied release/discard transition.
        """
        acc = self.acc
        with acc._lock:
            with self._reg_lock:
                return acc._check_locked(self.shards)

    # ------------------------------------------------------- memory pressure
    def _safe_spill_mb_shard(self, shard: Shard) -> bool:
        """Spill only if the shard is still resident in an edge bucket.

        Re-checks ownership under the accountant lock so a shard concurrently
        dequeued by a worker is never spilled out from under it.
        """
        acc = self.acc
        with acc._lock:
            owner = acc.shard_owner.get(shard.sid)
            if not owner or not owner.startswith("mb:"):
                return False
            if not isinstance(shard.data, ShardData):
                return False
            acc.spill(shard, self.store)  # RLock re-entrant
        self.spill_count += 1
        self.log.add("SPILL_INTERMEDIATE", shard=shard.sid, nbytes=shard.nbytes,
                     owner=owner, path=getattr(shard.data, "path", None))
        return True

    def spill_queued(self, reason: str = "pressure") -> list[tuple[str, int]]:
        """Write every resident shard currently sitting in an edge mailbox."""
        moved: list[tuple[str, int]] = []
        with self._reg_lock:
            candidates = list(self.shards.values())
        for sh in candidates:
            try:
                if self._safe_spill_mb_shard(sh):
                    moved.append((sh.sid, sh.nbytes))
            except Exception as exc:  # pragma: no cover - defensive
                self.log.add("SPILL_ERROR", shard=sh.sid, error=repr(exc))
        if moved:
            self.log.add("SPILL_BATCH", reason=reason, count=len(moved),
                         bytes=sum(b for _, b in moved))
        return moved

    def move_unstarted_nodes(self) -> list[dict[str, Any]]:
        """Cold-move staged inputs of nodes that have not started yet.

        For each node whose worker has never pulled a shard, spill the shards
        already queued on its input edges.  The node stays PENDING; its inputs
        are reloaded from disk when the segment finally schedules it.
        """
        actions: list[dict[str, Any]] = []
        for node in self.graph.nodes.values():
            with self._started_lock:
                started = node.id in self._started_nodes
            if started:
                continue
            for e in self.graph.incoming(node.id):
                q = self.mailbox[e.id]
                with q.mutex:
                    queued = list(q.queue)
                for sh in queued:
                    if sh.is_spilled:
                        continue
                    n = sh.nbytes
                    if self._safe_spill_mb_shard(sh):
                        self.move_node_count += 1
                        actions.append({"node": node.id, "shard": sh.sid, "bytes": n,
                                        "edge": e.id})
                        self.log.add("MOVE_PENDING_NODE", node=node.id,
                                     shard=sh.sid, nbytes=n, edge=e.id,
                                     action="spill_staged_input")
        if actions:
            self.log.add("MOVE_NODE_BATCH", count=len(actions),
                         nodes=sorted({a["node"] for a in actions}))
        return actions

    def pressure_relieve(self, extra_reserve: int = 0) -> list[dict[str, Any]]:
        """Try to make ``resident + extra_reserve`` fit the budget.

        Order: move unstarted nodes' staged data -> spill all queued
        intermediates -> repeat a few times.  Raises BudgetExceeded if even
        after eviction the hard budget cannot be met.
        """
        actions: list[dict[str, Any]] = []
        limit = self.acc.limit
        for _ in range(6):
            if limit is None or self.acc.resident_ram + extra_reserve <= limit:
                return actions
            actions.extend(self.move_unstarted_nodes())
            spilled = self.spill_queued(reason="memory_pressure")
            if not spilled and not actions:
                break
        if limit is not None and self.acc.resident_ram + extra_reserve > limit:
            raise BudgetExceeded(
                f"cannot fit after eviction: resident={self.acc.resident_ram} "
                f"reserve={extra_reserve} limit={limit}"
            )
        return actions

    def evict_segment_checkpoints(self, reason: str = "segment_boundary") -> dict:
        """Policy-driven end-of-segment eviction.

        After a small segment the planner has observed real outputs and
        decides to write partial intermediate results to disk: first cold-move
        the staged inputs of still-unstarted nodes, then spill every other
        shard sitting in an edge mailbox (cut checkpoints / in-flight queues).
        """
        move_actions = self.move_unstarted_nodes()
        spilled = self.spill_queued(reason=reason)
        self.log.add("SEGMENT_EVICT", reason=reason,
                     moved_nodes=len(move_actions), spilled_shards=len(spilled),
                     freed_bytes=sum(b for _, b in spilled))
        return {"move_actions": move_actions, "spilled": spilled}

    def load_if_spilled(self, shard: Shard) -> ShardData:
        if not isinstance(shard.data, SpilledRef):
            return shard.data
        acc = self.acc
        # Reload admission is atomic with the budget check and any eviction
        # retry: hold the accountant lock across the whole sequence so a
        # concurrent admit cannot steal the headroom the relief just made.
        with acc._lock:
            try:
                data = acc.load(shard, self.store)
            except BudgetExceeded:
                if not self.adaptive_memory:
                    raise
                self.log.add("ALLOC_PRESSURE", shard=shard.sid,
                             nbytes=shard.data.nbytes,
                             resident=acc.resident_ram, limit=acc.limit,
                             action="reload")
                # pressure_relieve re-enters acc._lock on this same thread.
                self.pressure_relieve(extra_reserve=shard.data.nbytes)
                data = acc.load(shard, self.store)
            self.reload_count += 1
            self.log.add("RELOAD_FROM_DISK", shard=shard.sid, nbytes=data.nbytes)
            return data

    def consume(self, shard: Shard) -> None:
        """Atomically drop accountant ownership and registry publication.

        Same lock order as :meth:`check_invariants` (accountant -> registry),
        so a checker never sees a ledger removal without the registry removal.
        """
        with self.acc._lock:
            self.acc.release(shard)
            with self._reg_lock:
                self.shards.pop(shard.sid, None)

    def admit_shard(self, shard: Shard, owner: str) -> None:
        """Publish a freshly materialised shard atomically to ledger+registry.

        The hard-budget register is attempted first; in adaptive mode a
        BudgetExceeded triggers the pressure director (cold-move unstarted
        nodes + spill queued intermediates) and the register is retried.
        In static mode the exception propagates -- the fixed allocation has
        no eviction/re-cut path.  The registry insert happens while still
        holding the accountant lock, closing the admission race window.
        """
        acc = self.acc
        with acc._lock:
            try:
                acc.register(shard, owner)
            except BudgetExceeded:
                if not self.adaptive_memory:
                    raise
                self.log.add("ALLOC_PRESSURE", shard=shard.sid, nbytes=shard.nbytes,
                             resident=acc.resident_ram, limit=acc.limit)
                self.pressure_relieve(extra_reserve=shard.nbytes)
                acc.register(shard, owner)
                self.log.add("ALLOC_RETRY_OK", shard=shard.sid,
                             resident=acc.resident_ram)
            with self._reg_lock:
                self.shards[shard.sid] = shard

    # ------------------------------------------------------------- workers
    def _mark_started(self, node_id: str) -> bool:
        with self._started_lock:
            first = node_id not in self._started_nodes
            self._started_nodes.add(node_id)
        self.graph.nodes[node_id].started = True
        if first:
            self.log.add("NODE_START", node=node_id)
        return first

    def _wait_input_gates(self, node, stop_poll: float = 0.1) -> bool:
        for e in self.graph.incoming(node.id):
            g = self.gate[e.id]
            while not g.is_open:
                if self.stop_event.is_set() or self.fatal.is_set():
                    return False
                g.wait(timeout=stop_poll)
        return True

    def _node_loop(self, node_id: str) -> None:
        node = self.graph.nodes[node_id]
        try:
            if node.op.atomic:
                self._atomic_loop(node)
            else:
                self._pointwise_loop(node)
        except BudgetExceeded as exc:
            self.fail(exc, where=f"node {node_id}")
        except Exception as exc:  # noqa: BLE001 - report any worker failure
            self.fail(exc, where=f"node {node_id}")

    def _primary_input(self, node):
        ins = self.graph.incoming(node.id)
        if not ins:
            raise RuntimeError(f"node {node.id} has no input edge")
        return ins[0]

    def _pointwise_loop(self, node) -> None:
        edge = self._primary_input(node)
        while not self.stop_event.is_set() and not self.fatal.is_set():
            if not self._wait_input_gates(node):
                return
            shard = self._get_edge(edge)
            if shard is None:
                continue
            self._mark_started(node.id)
            self.acc.transfer(shard, f"node:{node.id}")
            self.log.add("TASK_START", node=node.id, shard=shard.sid,
                         seq=shard.seq, nbytes=shard.nbytes)
            data = self.load_if_spilled(shard)
            out_data = node.op.apply(shard)  # real operator execution
            out = Shard(sid=f"{node.id}.s{shard.seq}", seq=shard.seq,
                        data=out_data, epoch=shard.epoch)
            # The operator has finished with the input payload: retire the
            # input ownership/registry entry BEFORE charging the output.  A
            # worker therefore never holds two full shard charges at once
            # (the sink's passthrough output aliases the same buffer, which
            # stays alive through ``out.data`` and is charged under the new
            # sid exactly once).
            self.consume(shard)
            # Budget check on the *actual* output size (the static run dies
            # here when its estimate was wrong and the cap is real).
            self.admit_shard(out, f"node:{node.id}")
            self.log.add("TASK_DONE", node=node.id, shard=out.sid,
                         seq=out.seq, nbytes=out.nbytes)
            self._dispatch_or_collect(node, out)

    def _atomic_loop(self, node) -> None:
        edge = self._primary_input(node)
        needed = self.atomic_counts.get(node.id)
        if needed is None:
            raise RuntimeError(f"atomic node {node.id} needs atomic_counts")
        while not self.stop_event.is_set() and not self.fatal.is_set():
            if not self._wait_input_gates(node):
                return
            gathered: list[Shard] = []
            for _ in range(needed):
                shard = None
                while shard is None:
                    if self.stop_event.is_set() or self.fatal.is_set():
                        return
                    shard = self._get_edge(edge)
                self._mark_started(node.id)
                self.acc.transfer(shard, f"node:{node.id}")
                gathered.append(shard)
            self.log.add("ATOMIC_START", node=node.id, count=len(gathered),
                         bytes=sum(s.nbytes for s in gathered))

            ctx = _AtomicCtx(self)
            out_data = node.op.apply_all(gathered, ctx)
            # Any shards the op did not consume via ctx are released here.
            for sh in gathered:
                if sh.sid in self.shards:
                    self.consume(sh)
            out = Shard(sid=f"{node.id}.final", seq=-1, data=out_data)
            self.admit_shard(out, f"node:{node.id}")
            self.log.add("ATOMIC_DONE", node=node.id, shard=out.sid,
                         nbytes=out.nbytes)
            self._dispatch_or_collect(node, out)
            return  # atomic node runs exactly once over its full input

    def _dispatch_or_collect(self, node, out: Shard) -> None:
        outs = self.graph.outgoing(node.id)
        if not outs:
            # Terminal sink: the operator already recorded the values; the
            # result shard is handed to the result bucket only for the
            # completion event and then released, so retained final outputs
            # do not inflate the executor's *working* peak memory.
            self.acc.transfer(out, "results")
            ev = self.log.add("RESULT_READY", node=node.id, shard=out.sid,
                              seq=out.seq, nbytes=out.nbytes)
            with self._comp_cond:
                self.completions.append(
                    Completion(ev.seq, ev.t, out.seq, out.sid, node.id)
                )
                self._comp_cond.notify_all()
            self.consume(out)
            return
        for e in outs:
            self.acc.transfer(out, f"mb:{e.id}")
            self._put_edge(e, out)
            self.log.add("DISPATCH", node=node.id, shard=out.sid, edge=e.id,
                         nbytes=out.nbytes)


class _AtomicCtx:
    """Context handed to atomic operators for lazy load/consume."""

    def __init__(self, rt: Runtime):
        self.rt = rt

    def load(self, shard: Shard) -> ShardData:
        return self.rt.load_if_spilled(shard)

    def consume(self, shard: Shard) -> None:
        self.rt.consume(shard)
