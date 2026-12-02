"""Cut planning: safe-cut validation, adaptive policy, static baseline.

A *segment cut* is a frontier edge: shards dispatched to a cut edge park as
checkpoints while the downstream gate is closed; opening the gate resumes the
next segment.  The hard rule is that cuts must never split a non-splittable
(atomic) operator: an atomic node is scheduled exactly once as one indivisible
task over its full gathered input.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from .model import Graph, Node, UnsafeCutError


@dataclass
class SegmentPlan:
    segment_id: int
    inject_seqs: list[int]          # fresh source shards admitted this segment
    arm_edge: Optional[str]         # frontier cut to close after this segment
    open_edge: Optional[str]        # previous cut to release at segment start
    width: int
    reason: str
    deferred_nodes: list[str] = field(default_factory=list)


class SafeCutValidator:
    """Validates that a sequence of segment plans never cuts an atomic op."""

    def __init__(self, graph: Graph):
        self.graph = graph

    def validate_plan(self, plan: SegmentPlan) -> None:
        g = self.graph
        # 1) The arm edge must exist.
        if plan.arm_edge is not None:
            edge = next((e for e in g.edges if e.id == plan.arm_edge), None)
            if edge is None:
                raise UnsafeCutError(f"unknown cut edge {plan.arm_edge}")
            # Arming the *input* edge of an atomic node is the legal
            # "accumulate checkpoints while the atomic node stays gated"
            # pattern; the atomic node is only released by the dedicated final
            # segment enforced by rule 2 below.  The cut lies on an edge and
            # never splits the atomic operator's single task.
        # 2) Opening a cut that releases into an atomic node must be the final,
        #    whole-gather segment: no fresh injections in the same segment and
        #    an explicit ``atomic_final`` reason.  This is the rule that keeps
        #    the split away from the non-splittable operator.
        if plan.open_edge is not None:
            edge = next((e for e in g.edges if e.id == plan.open_edge), None)
            if edge is not None and g.nodes[edge.dst].op.atomic:
                if plan.inject_seqs or plan.reason != "atomic_final":
                    raise UnsafeCutError(
                        "opening an atomic input cut must be the dedicated "
                        "atomic_final segment over the full gathered input"
                    )

    def assert_no_cut_through_atomic(self, cut_edges: list[str]) -> None:
        """Negative-test helper: a cut list that places a boundary 'inside' an
        atomic node (represented as cutting between its gather and apply) is
        rejected."""
        for cid in cut_edges:
            for node in self.graph.nodes.values():
                if node.op.atomic and cid.startswith(node.id + "."):
                    raise UnsafeCutError(
                        f"cut {cid} passes through atomic operator {node.id}"
                    )


class AdaptivePlanner:
    """Observe real segment outputs and re-decide the next cut/width.

    The initial width is conservative because the a priori cost model under
    -estimates.  After the probe segment we calibrate ``actual_per_shard`` from
    measured bytes and choose the largest batch whose resident footprint stays
    under ``target_fraction`` of the budget, leaving headroom for one working
    shard and operator workspace.
    """

    def __init__(self, memory_limit: int, initial_width: int = 2,
                 target_fraction: float = 0.9, work_headroom: int = 0):
        self.limit = memory_limit
        self.initial_width = initial_width
        self.target_fraction = target_fraction
        # Extra absolute headroom reserved for operator workspace (bytes).
        self.work_headroom = work_headroom
        self.actual_per_shard: Optional[int] = None
        self.estimate_per_shard: Optional[int] = None
        self.calibration_factor: Optional[float] = None
        self.decisions: list[dict] = []
        self._seg = 0

    def calibrate(self, measured_bytes_per_shard: int,
                  estimated_bytes_per_shard: int) -> None:
        self.actual_per_shard = measured_bytes_per_shard
        self.estimate_per_shard = estimated_bytes_per_shard
        self.calibration_factor = (
            measured_bytes_per_shard / max(1, estimated_bytes_per_shard)
        )
        self.decisions.append({
            "action": "calibrate",
            "estimated_per_shard": estimated_bytes_per_shard,
            "actual_per_shard": measured_bytes_per_shard,
            "underestimate_factor": round(self.calibration_factor, 3),
        })

    def choose_width(self, remaining: int) -> int:
        if self.actual_per_shard is None:
            return min(self.initial_width, remaining)
        # A batch of w shards parks ~w * actual bytes at the cut while the
        # pipeline transiently holds input+output (~2 * actual per in-flight
        # shard) plus fixed workspace headroom.
        usable = int(self.limit * self.target_fraction) - self.work_headroom
        w = (usable - 2 * self.actual_per_shard) // max(1, self.actual_per_shard)
        w = max(1, w)
        return max(1, min(remaining, w))

    def make_plan(self, inject_seqs: list[int], arm_edge: Optional[str],
                  open_edge: Optional[str], reason: str,
                  deferred: Optional[list[str]] = None) -> SegmentPlan:
        self._seg += 1
        plan = SegmentPlan(
            segment_id=self._seg, inject_seqs=list(inject_seqs),
            arm_edge=arm_edge, open_edge=open_edge,
            width=len(inject_seqs), reason=reason,
            deferred_nodes=list(deferred or []),
        )
        self.decisions.append({
            "action": "plan", "segment": self._seg, "reason": reason,
            "inject": inject_seqs, "arm": arm_edge, "open": open_edge,
            "width": plan.width, "deferred": deferred or [],
        })
        return plan


class StaticWavePlanner:
    """Fixed static allocation plan: whole-node waves, all N shards per wave,
    cuts after every node, memory reservations from the *estimate* model.

    It never re-cuts, never spills and never moves pending nodes -- the
    baseline the adaptive executor is compared against.
    """

    def __init__(self, graph: Graph, n_shards: int,
                 estimated_source_bytes: int,
                 estimate_outputs: Optional[dict[str, int]] = None):
        self.graph = graph
        self.n = n_shards
        self.estimated_source_bytes = estimated_source_bytes
        # node id -> estimated output bytes per shard (defaults to input size)
        self.estimate_outputs = estimate_outputs or {}
        self.waves: list[dict] = []

    def build_waves(self, chain: list[str]) -> list[dict]:
        """One wave per chain node boundary.  Wave k moves all N shards from
        the previous cut through node ``chain[k]`` and parks at the edge after
        it (or completes at the terminal sink)."""
        waves: list[dict] = []
        prev_cut: Optional[str] = None  # edge released at wave start
        for idx, nid in enumerate(chain):
            node = self.graph.nodes[nid]
            in_edges = self.graph.incoming(nid)
            out_edges = self.graph.outgoing(nid)
            # The edge feeding this node is the previous boundary cut.
            release_edge = in_edges[0].id if in_edges else None
            park_edge = out_edges[0].id if out_edges else None
            est_out_per = self.estimate_outputs.get(
                nid,
                # estimate: same size as the (estimated) input per shard
                self.estimated_source_bytes if idx == 0 else
                self._prev_est_per_shard(chain, idx),
            )
            est_in_per = (self.estimated_source_bytes if idx == 0
                          else self._prev_est_per_shard(chain, idx - 1))
            reserved_peak = self.n * (est_in_per + est_out_per) + 256
            waves.append({
                "wave": idx,
                "node": nid,
                "release_edge": release_edge if idx > 0 else None,
                "park_edge": park_edge,
                "all_shards": list(range(self.n)),
                "estimated_in_per_shard": est_in_per,
                "estimated_out_per_shard": est_out_per,
                "reserved_peak_bytes": reserved_peak,
                "atomic": node.op.atomic,
            })
            prev_cut = park_edge
        self.waves = waves
        return waves

    def _prev_est_per_shard(self, chain: list[str], idx: int) -> int:
        nid = chain[idx]
        return self.estimate_outputs.get(nid, self.estimated_source_bytes)
