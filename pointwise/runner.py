"""High-level scenario drivers: dynamic adaptive executor vs static allocation.

Each driver builds a fresh runtime on a fresh spill store, drives the segment
loop (or the fixed static wave plan), collects the event trace, metrics,
completion order and result values, and returns a :class:`RunReport`.
"""
from __future__ import annotations

import resource
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Optional

from .accounting import Accountant
from .model import BudgetExceeded, ShardData
from .planner import AdaptivePlanner, SafeCutValidator, StaticWavePlanner
from .runtime import EventLog, Runtime
from .scenarios import (
    BLOCK_SECONDS_G2,
    MAILBOX_CAP_G2,
    N_G1,
    N_G2,
    LIMIT_G1,
    build_g1,
    build_g2,
)
from .spill import SpillStore


@dataclass
class RunReport:
    key: str
    title: str
    strategy: str               # dynamic | static-estimate | static-oracle
    status: str                 # ok | failed_budget | timeout | error
    peak_ram: Optional[int] = None
    limit: Optional[int] = None
    peak_disk_bytes: int = 0
    spill_writes: int = 0
    move_node_events: int = 0
    reloads: int = 0
    completion_order: list[int] = field(default_factory=list)
    values: Any = None
    truth_match: Optional[bool] = None
    accounting_violations: list[str] = field(default_factory=list)
    trace: list[dict[str, Any]] = field(default_factory=list)
    timings: dict[str, float] = field(default_factory=dict)
    planner_decisions: list[dict] = field(default_factory=list)
    estimate_table: list[dict] = field(default_factory=list)
    error: Optional[str] = None
    rss_max_kb: Optional[int] = None
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _trace_dicts(rt: Runtime) -> list[dict[str, Any]]:
    trace: list[dict[str, Any]] = []
    for e in rt.log.all():
        # Detail fields first...
        d: dict[str, Any] = {
            k: v for k, v in e.detail.items()
            if isinstance(v, (int, float, str, bool, type(None)))
        }
        # ...then canonical event fields, so a task log's ``seq=shard.seq``
        # detail cannot overwrite the monotonic event sequence number.
        d.update({"seq": e.seq, "t": round(e.t, 4), "kind": e.kind,
                  "node": e.node, "shard": e.shard, "nbytes": e.nbytes})
        if "seq" in e.detail:
            d["shard_seq"] = e.detail["seq"]
        trace.append(d)
    return trace


def _start_invariant_watch(rt: Runtime, violations: list[str],
                           stop: threading.Event) -> threading.Thread:
    def watch() -> None:
        while not stop.is_set():
            try:
                vs = rt.check_invariants()
                if vs:
                    violations.extend(vs)
            except Exception as exc:  # pragma: no cover
                violations.append(f"watch check error: {exc!r}")
            stop.wait(0.01)

    t = threading.Thread(target=watch, name="invariant-watch", daemon=True)
    t.start()
    return t


def _wait_queue_empty(rt: Runtime, edge_id: str, timeout: float = 5.0) -> bool:
    q = rt.mailbox[edge_id]
    deadline = time.monotonic() + timeout
    while q.qsize() > 0:
        if rt.fatal.is_set() or time.monotonic() > deadline:
            return False
        time.sleep(0.005)
    return True


def _schedule_gate(gate: threading.Event, delay: float, log: EventLog) -> threading.Thread:
    def _open() -> None:
        time.sleep(delay)
        gate.set()
        log.add("BLOCK_GATE_OPEN", delay=delay)

    t = threading.Thread(target=_open, name="block-gate-timer", daemon=True)
    t.start()
    return t


def _finalize(rep: RunReport, rt: Runtime, watch_stop: threading.Event,
              watch_thread: threading.Thread, store: SpillStore,
              t_start: float, watch_violations: list[str] | None = None) -> RunReport:
    watch_stop.set()
    watch_thread.join(timeout=1.0)
    # One authoritative final invariant check, merged with watcher samples.
    final_violations = rt.check_invariants()
    rep.accounting_violations = list(watch_violations or []) + final_violations
    rep.peak_ram = rt.acc.peak_ram
    rep.peak_disk_bytes = store.peak_disk
    rep.spill_writes = store.files_written
    rep.move_node_events = rt.move_node_count
    rep.reloads = rt.reload_count
    rep.trace = _trace_dicts(rt)
    rep.timings["total_wall_s"] = round(time.monotonic() - t_start, 4)
    rep.rss_max_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if rt.error is not None and rep.status == "ok":
        if isinstance(rt.error, BudgetExceeded):
            rep.status = "failed_budget"
        else:
            rep.status = "error"
        rep.error = repr(rt.error)
    return rep


# ---------------------------------------------------------------------------
# G1: underestimation -- dynamic adaptive vs static fixed waves
# ---------------------------------------------------------------------------
E0_G1 = "SRC->Inflate"
E1_G1 = "Inflate->Map"
E2_G1 = "Map->Reduce"
E3_G1 = "Reduce->Sink"


def run_dynamic_g1(limit: int = LIMIT_G1, n: int = N_G1,
                   spill_dir: Optional[str] = None,
                   keep_spill: bool = False) -> RunReport:
    g1 = build_g1()
    rep = RunReport(key="g1_dynamic", title="G1 低估场景 · 自适应分段执行",
                    strategy="dynamic", status="ok", limit=limit)
    acc = Accountant(limit=limit)
    store = SpillStore(spill_dir, keep=keep_spill)
    log = EventLog()
    rt = Runtime(g1.graph, acc, store, atomic_counts={"Reduce": n}, log=log)
    violations: list[str] = []
    watch_stop = threading.Event()
    watch = _start_invariant_watch(rt, violations, watch_stop)
    validator = SafeCutValidator(g1.graph)
    planner = AdaptivePlanner(limit, initial_width=2, target_fraction=0.9)

    # Both cut gates start closed BEFORE any worker thread starts, so the
    # segment barriers are race-free: Map parks at E1 for the probe, Reduce
    # stays unstarted at E2 while checkpoints accumulate.
    rt.arm_cut(E1_G1)
    rt.arm_cut(E2_G1)

    t0 = time.monotonic()
    rt.start()
    try:
        src = g1.graph.nodes["SRC"].op
        # ---- Segment 1: conservative probe, cut right after Inflate --------
        plan = planner.make_plan([0, 1], arm_edge=E1_G1, open_edge=None,
                                reason="probe_measure_actual_output")
        validator.validate_plan(plan)
        for s in (0, 1):
            rt.inject(s, src.make(s), edge_id=E0_G1)
        if not rt.wait_edge_count(E1_G1, 2, timeout=10):
            raise RuntimeError("probe segment did not park at E1")
        with rt.mailbox[E1_G1].mutex:
            parked = list(rt.mailbox[E1_G1].queue)
        actual_per = max(sh.nbytes for sh in parked)
        planner.calibrate(actual_per, g1.estimated_per_shard)
        rep.extra["measured_actual_per_shard"] = actual_per
        rep.extra["estimated_per_shard"] = g1.estimated_per_shard
        rep.extra["underestimate_factor"] = round(actual_per / g1.estimated_per_shard, 3)
        # End of small segment: real output known -> write partial results out
        # and cold-move the not-yet-started Map node's staged inputs.
        rt.evict_segment_checkpoints("probe_segment")

        # ---- Segment 2: release probe through Map -> accumulate at E2 ----
        plan = planner.make_plan([], arm_edge=E2_G1, open_edge=E1_G1,
                                reason="advance_probe_through_map")
        validator.validate_plan(plan)
        rt.open_cut(E1_G1)
        if not rt.wait_edge_count(E2_G1, 2, timeout=10):
            raise RuntimeError("probe did not reach E2")
        _wait_queue_empty(rt, E1_G1)
        # Move the unstarted Reduce's staged E2 inputs to disk + spill rest.
        rt.evict_segment_checkpoints("advance_probe_to_reduce_input")

        # ---- Adaptive batches for the remaining shards --------------------
        next_seq = 2
        cumulative = 2
        while next_seq < n:
            w = planner.choose_width(n - next_seq)
            batch = list(range(next_seq, min(next_seq + w, n)))
            plan = planner.make_plan(batch, arm_edge=E2_G1, open_edge=None,
                                    reason="adaptive_batch_after_calibration")
            validator.validate_plan(plan)
            for s in batch:
                rt.inject(s, src.make(s), edge_id=E0_G1)
            cumulative += len(batch)
            if not rt.wait_edge_count(E2_G1, cumulative, timeout=10):
                if rt.fatal.is_set():
                    raise rt.error or RuntimeError("batch failed in runtime")
                raise RuntimeError(f"batch {batch} did not reach E2")
            _wait_queue_empty(rt, E1_G1)
            # After each small segment: spill the new partial intermediates
            # (and re-attribute/move the still-unstarted Reduce inputs).
            rt.evict_segment_checkpoints("adaptive_batch")
            next_seq += len(batch)

        # ---- Final atomic segment: the non-splittable Reduce runs once ----
        rt.pressure_relieve(extra_reserve=128)
        plan = planner.make_plan([], arm_edge=None, open_edge=E2_G1,
                                reason="atomic_final")
        validator.validate_plan(plan)
        rt.open_cut(E2_G1)
        if not rt.wait_completions(1, timeout=20):
            if rt.fatal.is_set():
                raise rt.error or RuntimeError("G1 reduce failed in runtime")
            raise RuntimeError("G1 reduce/sink did not complete")
        rep.timings["first_result_t"] = rt.completions[0].t if rt.completions else None
        records = g1.sink.records
        rep.values = records[0][1][0] if records else None
        rep.truth_match = (rep.values == g1.truth_total)
        rep.estimate_table = _static_estimate_table(g1.graph, n, g1.estimated_per_shard)
    except BudgetExceeded as exc:
        rep.status = "failed_budget"
        rep.error = repr(exc)
    except Exception as exc:  # noqa: BLE001
        if isinstance(rt.error, BudgetExceeded):
            rep.status = "failed_budget"
            rep.error = repr(rt.error)
        else:
            rep.status = "error"
            rep.error = repr(exc)
    finally:
        rep.planner_decisions = planner.decisions
        rt.shutdown()
        rep = _finalize(rep, rt, watch_stop, watch, store, t0, violations)
        if not keep_spill:
            store.cleanup()
    return rep


def run_static_g1(limit: Optional[int] = LIMIT_G1, n: int = N_G1,
                  spill_dir: Optional[str] = None,
                  keep_spill: bool = False,
                  label: str = "static-estimate") -> RunReport:
    g1 = build_g1()
    strategy = "static-estimate" if limit is not None else "static-oracle"
    rep = RunReport(key=f"g1_{label}", title=f"G1 静态分配（{label}）",
                    strategy=strategy, status="ok", limit=limit)
    acc = Accountant(limit=limit)
    store = SpillStore(spill_dir, keep=keep_spill)
    log = EventLog()
    rt = Runtime(g1.graph, acc, store, atomic_counts={"Reduce": n}, log=log,
                 adaptive_memory=False)  # static allocation never self-heals
    violations: list[str] = []
    watch_stop = threading.Event()
    watch = _start_invariant_watch(rt, violations, watch_stop)
    planner = StaticWavePlanner(g1.graph, n, g1.estimated_per_shard)
    rep.estimate_table = planner.build_waves(g1.graph.chain_order())

    # Fixed wave plan: both wave-boundary cuts are armed before workers start.
    rt.arm_cut(E1_G1)
    rt.arm_cut(E2_G1)

    t0 = time.monotonic()
    rt.start()
    try:
        src = g1.graph.nodes["SRC"].op
        # Wave W1: ALL shards through Inflate, fixed cut after Inflate.
        for s in range(n):
            rt.inject(s, src.make(s), edge_id=E0_G1)
        if not rt.wait_edge_count(E1_G1, n, timeout=15):
            if rt.fatal.is_set() and isinstance(rt.error, BudgetExceeded):
                raise rt.error
            raise RuntimeError("static W1 did not park all shards at E1")
        # Wave W2: release all Inflate outputs through Map -> fixed cut E2.
        rt.open_cut(E1_G1)
        if not rt.wait_edge_count(E2_G1, n, timeout=15):
            if rt.fatal.is_set():
                raise rt.error or RuntimeError("static W2 failed")
            raise RuntimeError("static W2 did not park at E2")
        _wait_queue_empty(rt, E1_G1)
        # Wave W3: atomic Reduce over the full gathered input -> Sink.
        rt.open_cut(E2_G1)
        if not rt.wait_completions(1, timeout=20):
            if rt.fatal.is_set():
                raise rt.error or RuntimeError("static W3 failed")
            raise RuntimeError("static G1 did not complete")
        records = g1.sink.records
        rep.values = records[0][1][0] if records else None
        rep.truth_match = (rep.values == g1.truth_total)
        rep.timings["first_result_t"] = rt.completions[0].t if rt.completions else None
    except BudgetExceeded as exc:
        rep.status = "failed_budget"
        rep.error = repr(exc)
    except Exception as exc:  # noqa: BLE001
        if isinstance(rt.error, BudgetExceeded):
            rep.status = "failed_budget"
            rep.error = repr(rt.error)
        else:
            rep.status = "error"
            rep.error = repr(exc)
    finally:
        rt.shutdown()
        rep = _finalize(rep, rt, watch_stop, watch, store, t0, violations)
        if not keep_spill:
            store.cleanup()
    return rep


def _static_estimate_table(graph, n: int, est_src: int) -> list[dict]:
    p = StaticWavePlanner(graph, n, est_src)
    return p.build_waves(graph.chain_order())


# ---------------------------------------------------------------------------
# G2: blocked downstream concurrency -- dynamic pointwise vs static waves
# ---------------------------------------------------------------------------
E_PD = "PROD->DOWN"
E_DS = "DOWN->SINK"
E_SP = "SRC->PROD"


def run_dynamic_g2(block_seconds: float = BLOCK_SECONDS_G2,
                   cap: int = MAILBOX_CAP_G2, n: int = N_G2,
                   source_cap: int = 2,
                   memory_limit: Optional[int] = None,
                   spill_dir: Optional[str] = None) -> RunReport:
    g2 = build_g2(mailbox_capacity=cap, source_capacity=source_cap)
    rep = RunReport(key="g2_dynamic",
                    title="G2 下游阻塞并发 · 点到点流式交付",
                    strategy="dynamic", status="ok", limit=memory_limit)
    acc = Accountant(limit=memory_limit)  # cap forces spill during block pile-up
    store = SpillStore(spill_dir)
    log = EventLog()
    rt = Runtime(g2.graph, acc, store, log=log)
    violations: list[str] = []
    watch_stop = threading.Event()
    watch = _start_invariant_watch(rt, violations, watch_stop)

    t0 = time.monotonic()
    rt.start()
    timer = _schedule_gate(g2.gate, block_seconds, log)
    try:
        src = g2.graph.nodes["SRC"].op
        for s in range(n):
            rt.inject(s, src.make(s), edge_id=E_SP)
        if not rt.wait_completions(n, timeout=20):
            if rt.fatal.is_set():
                raise rt.error or RuntimeError("dynamic G2 failed")
            raise TimeoutError("dynamic G2 completions timeout")
        rep.completion_order = rt.completion_order()
        rep.values = {seq: vals for seq, vals in g2.sink.records}
        rep.truth_match = rep.values == g2.truth
        opens = log.kinds("BLOCK_GATE_OPEN")
        rep.timings["gate_open_t"] = opens[0].t if opens else None
        rep.timings["first_result_t"] = rt.completions[0].t if rt.completions else None
        rep.timings["last_result_t"] = rt.completions[-1].t if rt.completions else None
        rep.extra["block_seconds"] = block_seconds
        rep.extra["mailbox_capacity"] = cap
        rep.extra["source_capacity"] = source_cap
        rep.extra["timer_alive"] = timer.is_alive()
    except BudgetExceeded as exc:
        rep.status = "failed_budget"
        rep.error = repr(exc)
    except Exception as exc:  # noqa: BLE001
        # A worker may have recorded the BudgetExceeded via rt.fail while the
        # controller was blocked; normalize that to failed_budget.
        if isinstance(rt.error, BudgetExceeded):
            rep.status = "failed_budget"
            rep.error = repr(rt.error)
        elif isinstance(exc, TimeoutError):
            rep.status = "timeout"
            rep.error = repr(exc)
        else:
            rep.status = "error" if not isinstance(exc, TimeoutError) else "timeout"
            rep.error = repr(exc)
    finally:
        g2.gate.set()  # never leave the blocked worker hanging
        rt.shutdown()
        rep = _finalize(rep, rt, watch_stop, watch, store, t0, violations)
        store.cleanup()
    return rep


def run_static_g2(block_seconds: float = BLOCK_SECONDS_G2,
                  n: int = N_G2, spill_dir: Optional[str] = None,
                  memory_limit: Optional[int] = None) -> RunReport:
    # Static wave mode uses unbounded park mailboxes (whole-stage buffers).
    g2 = build_g2(mailbox_capacity=0)
    rep = RunReport(key="g2_static",
                    title="G2 下游阻塞并发 · 静态整波分配",
                    strategy="static-oracle" if memory_limit is None
                    else "static-estimate",
                    status="ok", limit=memory_limit)
    acc = Accountant(limit=memory_limit)
    store = SpillStore(spill_dir)
    log = EventLog()
    rt = Runtime(g2.graph, acc, store, log=log, adaptive_memory=False)
    violations: list[str] = []
    watch_stop = threading.Event()
    watch = _start_invariant_watch(rt, violations, watch_stop)

    # Fixed wave boundaries armed before workers start (unbounded park queues).
    rt.arm_cut(E_PD)
    rt.arm_cut(E_DS)

    t0 = time.monotonic()
    rt.start()
    timer = _schedule_gate(g2.gate, block_seconds, log)
    try:
        src = g2.graph.nodes["SRC"].op
        # W1: all PROD shards, fixed cut at PROD->DOWN (DOWN edge gate closed).
        for s in range(n):
            rt.inject(s, src.make(s), edge_id=E_SP)
        if not rt.wait_edge_count(E_PD, n, timeout=20):
            raise RuntimeError("static G2 W1 did not park all PROD outputs")
        prod_wave_done_t = log.kinds("DISPATCH")[-1].t if log.kinds("DISPATCH") else None
        rep.timings["prod_wave_done_t"] = prod_wave_done_t
        # W2: release PROD->DOWN; blocked DOWN processes all and parks at E_DS.
        rt.open_cut(E_PD)
        if not rt.wait_edge_count(E_DS, n, timeout=20):
            if rt.fatal.is_set():
                raise rt.error or RuntimeError("static G2 W2 failed")
            raise TimeoutError("static G2 W2 timeout")
        # W3: release DOWN->SINK.
        rt.open_cut(E_DS)
        if not rt.wait_completions(n, timeout=20):
            if rt.fatal.is_set():
                raise rt.error or RuntimeError("static G2 W3 failed")
            raise TimeoutError("static G2 W3 timeout")
        rep.completion_order = rt.completion_order()
        rep.values = {seq: vals for seq, vals in g2.sink.records}
        rep.truth_match = rep.values == g2.truth
        opens = log.kinds("BLOCK_GATE_OPEN")
        rep.timings["gate_open_t"] = opens[0].t if opens else None
        rep.timings["first_result_t"] = rt.completions[0].t if rt.completions else None
        rep.timings["last_result_t"] = rt.completions[-1].t if rt.completions else None
        rep.extra["block_seconds"] = block_seconds
    except BudgetExceeded as exc:
        rep.status = "failed_budget"
        rep.error = repr(exc)
    except Exception as exc:  # noqa: BLE001
        if isinstance(rt.error, BudgetExceeded):
            rep.status = "failed_budget"
            rep.error = repr(rt.error)
        elif isinstance(exc, TimeoutError):
            rep.status = "timeout"
            rep.error = repr(exc)
        else:
            rep.status = "error"
            rep.error = repr(exc)
    finally:
        g2.gate.set()
        rt.shutdown()
        rep = _finalize(rep, rt, watch_stop, watch, store, t0, violations)
        store.cleanup()
    return rep
