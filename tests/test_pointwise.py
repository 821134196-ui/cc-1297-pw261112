"""Unit + end-to-end tests for the pointwise segmented local executor.

Run from /workspace (stdlib only; no pytest/numpy needed)::

    python3 -m unittest discover -s tests -v

The test file also inserts /workspace on sys.path so ``python3 tests/test_pointwise.py``
works too.
"""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pointwise.accounting import Accountant
from pointwise.model import (
    BudgetExceeded,
    Shard,
    ShardData,
    UnsafeCutError,
)
from pointwise.planner import AdaptivePlanner, SafeCutValidator, SegmentPlan
from pointwise.runner import (
    run_dynamic_g1,
    run_dynamic_g2,
    run_static_g1,
    run_static_g2,
)
from pointwise.scenarios import build_g1, build_g2, g2_truth
from pointwise.spill import SpillStore


class TestSpillStore(unittest.TestCase):
    def test_roundtrip_int64_values(self):
        with tempfile.TemporaryDirectory() as d:
            store = SpillStore(d)
            data = ShardData([0, 1, -1, 2**63 - 1, -(2**63), 42])
            ref = store.write("shard.a", data)
            self.assertTrue(Path(ref.path).exists())
            back = store.read(ref.path)
            self.assertEqual(back, data)
            self.assertEqual(store.files_written, 1)
            store.delete(ref.path)
            self.assertFalse(Path(ref.path).exists())
            store.cleanup()

    def test_checksum_detects_tampering(self):
        with tempfile.TemporaryDirectory() as d:
            store = SpillStore(d)
            ref = store.write("shard.b", ShardData([1, 2, 3]))
            p = Path(ref.path)
            blob = p.read_bytes()
            p.write_bytes(blob[:-1] + bytes([blob[-1] ^ 0xFF]))
            with self.assertRaises(ValueError):
                store.read(str(p))
            store.cleanup()

    def test_unknown_magic_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "evil.pwsp"
            p.write_bytes(b"NOPE" + b"\x01" + b"\x00" * 40)
            store = SpillStore(d)
            with self.assertRaises(ValueError):
                store.read(str(p))
            store.cleanup()


class TestAccountantSingleOwner(unittest.TestCase):
    def test_register_transfer_release(self):
        acc = Accountant(limit=10_000)
        sh = Shard("s0", 0, ShardData([1, 2, 3]))
        acc.register(sh, "source")
        self.assertEqual(acc.owner_bytes("source"), sh.nbytes)
        acc.transfer(sh, "mb:E1")
        self.assertEqual(acc.owner_bytes("source"), 0)
        self.assertEqual(acc.owner_bytes("mb:E1"), sh.nbytes)
        self.assertEqual(acc.check({"s0": sh}), [])
        acc.release(sh)
        self.assertEqual(acc.resident_ram, 0)
        self.assertEqual(acc.check({}), [])

    def test_double_register_rejected(self):
        acc = Accountant()
        sh = Shard("s1", 1, ShardData([1]))
        acc.register(sh, "a")
        with self.assertRaises(AssertionError):
            acc.register(sh, "b")

    def test_hard_budget_raises_before_mutation(self):
        acc = Accountant(limit=100)
        # 10 int64 values -> 80 raw + 48 overhead = 128 B > 100 B cap.
        sh = Shard("s2", 2, ShardData(list(range(10))))
        self.assertGreater(sh.nbytes, 100)
        with self.assertRaises(BudgetExceeded):
            acc.register(sh, "a")
        self.assertEqual(acc.resident_ram, 0)
        self.assertNotIn("s2", acc.shard_owner)
        self.assertEqual(acc.budget_violations, 1)

    def test_spill_load_cycle_and_invariant(self):
        acc = Accountant(limit=10_000)
        store = SpillStore()
        try:
            sh = Shard("s3", 3, ShardData(list(range(20))))
            acc.register(sh, "mb:E")
            n = sh.nbytes
            acc.spill(sh, store)
            self.assertFalse(acc.shard_resident["s3"])
            self.assertEqual(acc.resident_ram, 0)
            self.assertEqual(acc.disk_bytes, n)
            self.assertEqual(acc.check({"s3": sh}), [])
            acc.load(sh, store)
            self.assertTrue(acc.shard_resident["s3"])
            self.assertEqual(acc.owner_bytes("mb:E"), n)
            self.assertEqual(acc.check({"s3": sh}), [])
            acc.transfer(sh, "node:N")
            self.assertEqual(acc.check({"s3": sh}), [])
            acc.release(sh)
            self.assertEqual(acc.check({}), [])
        finally:
            store.cleanup()

    def test_transfer_spilled_ownership_moves_without_bytes(self):
        acc = Accountant()
        store = SpillStore()
        try:
            sh = Shard("s4", 4, ShardData([7]))
            acc.register(sh, "mb:E1")
            acc.spill(sh, store)
            acc.transfer(sh, "node:N")  # spilled handoff
            self.assertEqual(acc.shard_owner["s4"], "node:N")
            self.assertEqual(acc.resident_ram, 0)
            acc.load(sh, store)
            self.assertEqual(acc.owner_bytes("node:N"), sh.nbytes)
            self.assertEqual(acc.check({"s4": sh}), [])
        finally:
            store.cleanup()


class TestModelAndTruth(unittest.TestCase):
    def test_atomic_node_forced_non_splittable(self):
        g1 = build_g1()
        self.assertFalse(g1.graph.nodes["Reduce"].splittable)
        self.assertTrue(g1.graph.nodes["Reduce"].op.atomic)
        self.assertTrue(g1.graph.nodes["Inflate"].splittable)

    def test_g1_ground_truth_constant(self):
        g1 = build_g1()
        self.assertEqual(g1.truth_total, 47471232)
        self.assertEqual(g1.estimated_per_shard, 176)
        self.assertEqual(g1.actual_per_shard, 1072)
        self.assertAlmostEqual(g1.actual_per_shard / g1.estimated_per_shard,
                               6.091, places=2)

    def test_g2_independent_truth_values(self):
        self.assertEqual(g2_truth(0), [1, 201, 401, 601, 801, 1001, 1201, 1401])
        self.assertEqual(g2_truth(1), [2002, 2202, 2402, 2602, 2802, 3002, 3202, 3402])
        g2 = build_g2()
        self.assertEqual(set(g2.truth.keys()), set(range(8)))
        for s in range(8):
            self.assertEqual(g2.truth[s], g2_truth(s))


class TestSafeCutValidator(unittest.TestCase):
    def setUp(self):
        self.graph = build_g1().graph
        self.v = SafeCutValidator(self.graph)

    def test_legal_plans_pass(self):
        plans = [
            SegmentPlan(1, [0, 1], arm_edge="Inflate->Map", open_edge=None,
                        width=2, reason="probe"),
            SegmentPlan(2, [], arm_edge="Map->Reduce", open_edge=None,
                        width=0, reason="accumulate"),
            SegmentPlan(3, [], arm_edge=None, open_edge="Map->Reduce",
                        width=0, reason="atomic_final"),
        ]
        for p in plans:
            with self.subTest(plan=p.reason):
                self.v.validate_plan(p)  # must not raise

    def test_open_atomic_input_with_injection_rejected(self):
        p = SegmentPlan(1, [2], arm_edge=None, open_edge="Map->Reduce",
                        width=1, reason="adaptive_batch")
        with self.assertRaises(UnsafeCutError):
            self.v.validate_plan(p)

    def test_open_atomic_input_wrong_reason_rejected(self):
        p = SegmentPlan(1, [], arm_edge=None, open_edge="Map->Reduce",
                        width=0, reason="oops")
        with self.assertRaises(UnsafeCutError):
            self.v.validate_plan(p)

    def test_cut_through_atomic_rejected(self):
        with self.assertRaises(UnsafeCutError):
            self.v.assert_no_cut_through_atomic(["Reduce.gather_split"])

    def test_unknown_arm_edge_rejected(self):
        p = SegmentPlan(1, [], arm_edge="NoSuch->Edge", open_edge=None,
                        width=0, reason="x")
        with self.assertRaises(UnsafeCutError):
            self.v.validate_plan(p)

    def test_adaptive_planner_width_shrinks_after_calibration(self):
        p = AdaptivePlanner(memory_limit=5000, initial_width=2)
        self.assertEqual(p.choose_width(6), 2)  # uncalibrated -> initial
        p.calibrate(measured_bytes_per_shard=1072, estimated_bytes_per_shard=176)
        # usable=4500; (4500 - 2*1072)//1072 = 2
        self.assertEqual(p.choose_width(6), 2)
        # A much tighter budget forces width 1.
        p2 = AdaptivePlanner(memory_limit=1500, initial_width=2)
        p2.calibrate(1072, 176)
        self.assertEqual(p2.choose_width(6), 1)


class TestG1EndToEnd(unittest.TestCase):
    def test_dynamic_g1_beats_budget_and_matches_truth(self):
        rep = run_dynamic_g1(limit=5000)
        self.assertEqual(rep.status, "ok", msg=rep.error)
        self.assertTrue(rep.truth_match)
        self.assertEqual(rep.values, 47471232)
        self.assertLessEqual(rep.peak_ram, 5000)
        self.assertEqual(rep.accounting_violations, [])
        self.assertGreater(rep.spill_writes, 0)
        self.assertEqual(rep.spill_writes, rep.reloads)  # every spill reloaded
        self.assertGreater(rep.move_node_events, 0)
        move_nodes = {e["node"] for e in rep.trace if e["kind"] == "MOVE_PENDING_NODE"}
        self.assertIn("Map", move_nodes)
        self.assertIn("Reduce", move_nodes)
        self.assertEqual(sum(1 for e in rep.trace
                             if e["kind"] == "ATOMIC_START" and e["node"] == "Reduce"), 1)
        self.assertEqual(sum(1 for e in rep.trace
                             if e["kind"] == "ATOMIC_DONE" and e["node"] == "Reduce"), 1)
        self.assertGreater(rep.extra["underestimate_factor"], 5)

    def test_static_tight_g1_fails_budget(self):
        rep = run_static_g1(limit=5000, label="tight")
        self.assertEqual(rep.status, "failed_budget")
        self.assertIsNotNone(rep.error)
        self.assertIn("Inflate", rep.error)
        self.assertEqual(rep.accounting_violations, [])

    def test_static_oracle_g1_correct_but_heavier(self):
        dyn = run_dynamic_g1(limit=5000)
        ora = run_static_g1(limit=None, label="oracle")
        self.assertEqual(ora.status, "ok", msg=ora.error)
        self.assertTrue(ora.truth_match)
        self.assertEqual(ora.values, 47471232)
        self.assertEqual(ora.accounting_violations, [])
        self.assertGreater(ora.peak_ram, dyn.peak_ram)


class TestG2EndToEnd(unittest.TestCase):
    def test_uncapped_dynamic_order_values_and_overlap(self):
        rep = run_dynamic_g2(block_seconds=0.15, memory_limit=None)
        self.assertEqual(rep.status, "ok", msg=rep.error)
        self.assertEqual(rep.completion_order, list(range(8)))
        self.assertTrue(rep.truth_match)
        self.assertEqual(rep.accounting_violations, [])
        # Structural overlap: DOWN.s0 starts before PROD finishes its last shard.
        down0_start = next(e["seq"] for e in rep.trace
                           if e["kind"] == "TASK_START" and e.get("shard") == "DOWN.s0")
        prod_last_done = max(e["seq"] for e in rep.trace
                             if e["kind"] == "TASK_DONE" and e.get("node") == "PROD")
        self.assertLess(down0_start, prod_last_done)

    def test_capped_dynamic_spills_and_succeeds(self):
        rep = run_dynamic_g2(block_seconds=0.12, memory_limit=640)
        self.assertEqual(rep.status, "ok", msg=rep.error)
        self.assertLessEqual(rep.peak_ram, 640)
        self.assertEqual(rep.completion_order, list(range(8)))
        self.assertTrue(rep.truth_match)
        self.assertEqual(rep.accounting_violations, [])
        self.assertGreater(rep.spill_writes, 0)
        self.assertEqual(rep.spill_writes, rep.reloads)
        self.assertGreater(rep.peak_disk_bytes, 0)

    def test_capped_static_fails(self):
        rep = run_static_g2(block_seconds=0.12, memory_limit=640)
        self.assertEqual(rep.status, "failed_budget")
        self.assertIn("672", rep.error or "")
        self.assertEqual(rep.accounting_violations, [])

    def test_static_oracle_wave_separated(self):
        rep = run_static_g2(block_seconds=0.12, memory_limit=None)
        self.assertEqual(rep.status, "ok", msg=rep.error)
        self.assertEqual(rep.completion_order, list(range(8)))
        self.assertTrue(rep.truth_match)
        self.assertEqual(rep.accounting_violations, [])
        # Wave separation: every DOWN task start is after the last PROD done.
        down_first = min(e["seq"] for e in rep.trace
                         if e["kind"] == "TASK_START" and e.get("node") == "DOWN")
        prod_last = max(e["seq"] for e in rep.trace
                        if e["kind"] == "TASK_DONE" and e.get("node") == "PROD")
        self.assertGreater(down_first, prod_last)

    def test_capped_dynamic_repeated_stability(self):
        for i in range(3):
            rep = run_dynamic_g2(block_seconds=0.1 + 0.03 * i, memory_limit=640)
            self.assertEqual(rep.status, "ok", msg=f"iter{i}: {rep.error}")
            self.assertLessEqual(rep.peak_ram, 640)
            self.assertEqual(rep.completion_order, list(range(8)))
            self.assertTrue(rep.truth_match)
            self.assertEqual(rep.accounting_violations, [],
                             msg=f"iter{i}: {rep.accounting_violations[:3]}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
