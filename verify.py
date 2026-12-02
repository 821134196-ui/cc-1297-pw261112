#!/usr/bin/env python3
"""pointwise 本地执行器 · 对照验证入口（stdlib only）。

用法：
    python3 /workspace/verify.py            # 全量对照验证，写 verify_report.json
    python3 /workspace/verify.py --no-json  # 只打印，不写 JSON

验证内容（对应用户需求的每一条）：
  1. G1「低估」小图：真实产出远大于静态估计（factor≈6.09），动态执行器先跑
     保守探针段、实测校准、按实测选批宽、段后落盘/冷移；静态分配用错误估计
     预留整波内存，在同一真实预算下必然 BudgetExceeded；无预算静态先知给出
     正确结果与峰值参照。
  2. G2「下游暂时阻塞并发」小图：下游算子在真实 Event 上阻塞 0.25s，动态
     点到点流式 + 有界邮箱 + 预算压力落盘，在 640B 预算下成功（峰值 560），
     同预算静态整波在 s5 确定性失败；无预算动态/静态均给出正确顺序与值，
     并从事件轨迹量化「流水线重叠 vs 整波串行」。
  3. 全程 invariant watcher（10ms 采样）+ 终态原子校验：单 owner 记账零违例，
     证明已派给下游的分片没有被再次累计。
  4. 切分安全：SafeCutValidator 接受合法段计划，拒绝切开原子 Reduce 的计划；
     原子 Reduce 全图只执行一次（ATOMIC_START/ATOMIC_DONE 各 1 条）。
  5. 直连单元级冒烟：spill 容器编解码 + 校验和篡改检出；记账 transfer/spill/
     load/release 全流转后 cross-check 为空。

退出码：0 = 全部断言通过；1 = 有断言失败；2 =  harness 自身异常。
"""
from __future__ import annotations

import json
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from pointwise.accounting import Accountant
from pointwise.model import Shard, ShardData, UnsafeCutError
from pointwise.planner import SafeCutValidator, SegmentPlan
from pointwise.runner import (
    RunReport,
    run_dynamic_g1,
    run_dynamic_g2,
    run_static_g1,
    run_static_g2,
)
from pointwise.scenarios import N_G1, build_g1
from pointwise.spill import SpillStore

G1_LIMIT = 5000
G2_CAP = 640
G2_BLOCK = 0.25
STABILITY_REPEATS = 5
STABILITY_BLOCKS = [0.12, 0.16, 0.20, 0.25, 0.25]

CHECKS: list[dict] = []


def check(name: str, ok: bool, detail: str = "") -> bool:
    CHECKS.append({"name": name, "passed": bool(ok), "detail": detail})
    mark = "PASS" if ok else "FAIL"
    print(f"  [{mark}] {name}" + (f" — {detail}" if detail else ""))
    return bool(ok)


# ---------------------------------------------------------------------------
# trace helpers
# ---------------------------------------------------------------------------
def trace_times(rep: RunReport, kind: str, node: str | None = None) -> list[float]:
    return [e["t"] for e in rep.trace
            if e.get("kind") == kind and (node is None or e.get("node") == node)]


def event_nodes(rep: RunReport, kind: str) -> set[str]:
    return {e.get("node") for e in rep.trace if e.get("kind") == kind and e.get("node")}


def count_kind(rep: RunReport, kind: str, node: str | None = None) -> int:
    return sum(1 for e in rep.trace
                if e.get("kind") == kind and (node is None or e.get("node") == node))


def g2_overlap_evidence(rep: RunReport) -> dict:
    """Quantify pipeline overlap from the event trace.

    overlap_seconds = last PROD TASK_DONE - first DOWN TASK_START.
    >0 means the downstream started before the upstream wave finished
    (streaming overlap); <=0 means strict whole-wave separation.
    """
    down_start = min(trace_times(rep, "TASK_START", "DOWN"), default=None)
    prod_done = max(trace_times(rep, "TASK_DONE", "PROD"), default=None)
    cut_open_edges = [e for e in rep.trace if e.get("kind") == "CUT_OPENED"]
    return {
        "down_first_start_t": round(down_start, 4) if down_start is not None else None,
        "prod_last_done_t": round(prod_done, 4) if prod_done is not None else None,
        "overlap_seconds": (round(prod_done - down_start, 4)
                            if down_start is not None and prod_done is not None else None),
        "cut_opened_events": [{"t": e["t"], "edge": e.get("edge")}
                              for e in cut_open_edges],
        "gate_open_t": rep.timings.get("gate_open_t"),
        "first_result_t": rep.timings.get("first_result_t"),
        "last_result_t": rep.timings.get("last_result_t"),
    }


# ---------------------------------------------------------------------------
# fast direct smoke checks (no threads)
# ---------------------------------------------------------------------------
def direct_smoke_checks() -> None:
    print("\n== 0. 组件级冒烟：spill 容器 / 单 owner 记账 / 切分校验 ==")
    # spill round-trip + checksum
    store = SpillStore()
    data = ShardData([1, 2, 3, 4, -5, 9_000_000_000])
    ref = store.write("smoke.s0", data)
    loaded = store.read(ref.path)
    check("spill 二进制容器往返值一致（int64）", loaded == data,
          f"nbytes={data.nbytes}, peak_disk={store.peak_disk}")
    blob = Path(ref.path).read_bytes()
    Path(ref.path).write_bytes(blob[:-1] + bytes([blob[-1] ^ 0xFF]))
    tampered = False
    try:
        store.read(ref.path)
    except ValueError:
        tampered = True
    check("spill 校验和检出篡改", tampered)
    store.cleanup()

    # accountant single-owner lifecycle with spill/reload
    acc = Accountant(limit=10_000)
    st = SpillStore()
    sh = Shard("acct.s0", 0, ShardData(list(range(10))))
    acc.register(sh, "mb:E")
    acc.transfer(sh, "node:N")
    acc.spill(sh, st)
    ok_after_spill = acc.check({"acct.s0": sh}) == [] and acc.disk_bytes == sh.nbytes \
        and acc.owner_bytes("node:N") == 0
    check("transfer→spill 后记账与注册表一致且 RAM 归零", ok_after_spill,
          f"resident={acc.resident_ram} disk={acc.disk_bytes}")
    acc.load(sh, st)
    ok_after_load = acc.check({"acct.s0": sh}) == [] and acc.owner_bytes("node:N") == sh.nbytes
    check("reload 后回到当前 owner 且 cross-check 为空", ok_after_load)
    acc.release(sh)
    check("release 后账本清空", acc.check({}) == [] and acc.resident_ram == 0)
    st.cleanup()

    # cut validator
    g1 = build_g1().graph
    v = SafeCutValidator(g1)
    legal_probe = SegmentPlan(1, [0, 1], arm_edge="Inflate->Map", open_edge=None,
                              width=2, reason="probe")
    legal_final = SegmentPlan(2, [], arm_edge=None, open_edge="Map->Reduce",
                              width=0, reason="atomic_final")
    legal_accum = SegmentPlan(3, [2, 3], arm_edge="Map->Reduce", open_edge=None,
                             width=2, reason="accumulate_atomic_input")
    for p, label in [(legal_probe, "探针段臂 E1"), (legal_final, "atomic_final 开 E2"),
                     (legal_accum, "向原子节点输入边累积切分")]:
        try:
            v.validate_plan(p)
            check(f"合法切分被接受：{label}", True)
        except UnsafeCutError as exc:
            check(f"合法切分被接受：{label}", False, repr(exc))

    bad_open_inject = SegmentPlan(9, [4], arm_edge=None, open_edge="Map->Reduce",
                                  width=1, reason="adaptive_batch")
    bad_open_reason = SegmentPlan(10, [], arm_edge=None, open_edge="Map->Reduce",
                                 width=0, reason="something_else")
    bad_through = ["Reduce.gather_split"]
    for p, label in [(bad_open_inject, "开原子输入边且同段注入新分片"),
                     (bad_open_reason, "开原子输入边但非 atomic_final"),
                     (None, "切分点穿过原子算子内部")]:
        try:
            if p is not None:
                v.validate_plan(p)
            else:
                v.assert_no_cut_through_atomic(bad_through)
            check(f"非法切分被拒绝：{label}", False, "未抛出 UnsafeCutError")
        except UnsafeCutError:
            check(f"非法切分被拒绝：{label}", True)
    check("原子算子节点被强制 splittable=False",
          g1.nodes["Reduce"].splittable is False and g1.nodes["Reduce"].op.atomic is True)


# ---------------------------------------------------------------------------
# scenario runs
# ---------------------------------------------------------------------------
def run_all(reports: dict) -> None:
    print("\n== 1. G1 低估场景：动态自适应 vs 静态分配 ==")
    g1d = run_dynamic_g1(limit=G1_LIMIT, n=N_G1)
    reports["g1_dynamic"] = g1d
    fac = g1d.extra.get("underestimate_factor")
    move_nodes = event_nodes(g1d, "MOVE_PENDING_NODE")
    atom_starts = count_kind(g1d, "ATOMIC_START", "Reduce")
    atom_dones = count_kind(g1d, "ATOMIC_DONE", "Reduce")
    check("G1 动态执行成功且结果等于独立真值 47471232",
          g1d.status == "ok" and g1d.truth_match is True and g1d.values == 47471232,
          f"status={g1d.status} value={g1d.values}")
    check("G1 动态峰值 RAM ≤ 预算 5000", g1d.peak_ram is not None and g1d.peak_ram <= G1_LIMIT,
          f"peak={g1d.peak_ram}")
    check("G1 实测/估计低估倍数 > 5（静态成本模型确实失真）",
          fac is not None and fac > 5, f"estimated={g1d.extra.get('estimated_per_shard')} "
          f"actual={g1d.extra.get('measured_actual_per_shard')} factor={fac}")
    check("G1 段后真实落盘发生（spill 写 > 0，磁盘峰值 > 0）",
          g1d.spill_writes > 0 and g1d.peak_disk_bytes > 0,
          f"writes={g1d.spill_writes} disk_peak={g1d.peak_disk_bytes}")
    check("G1 冷移未启动节点的暂存输入（MOVE_PENDING_NODE 命中 Map 与 Reduce）",
          {"Map", "Reduce"} <= move_nodes and g1d.move_node_events > 0,
          f"move_nodes={sorted(move_nodes)} move_events={g1d.move_node_events}")
    check("G1 每个落盘分片都被回载且计数闭合（writes==reloads）",
          g1d.reloads == g1d.spill_writes and g1d.reloads > 0,
          f"writes={g1d.spill_writes} reloads={g1d.reloads}")
    check("G1 全程单 owner 记账零违例（watcher+终态）",
          g1d.accounting_violations == [], f"{len(g1d.accounting_violations)} 条")
    check("G1 原子 Reduce 全程只执行一次（不可拆算子未被切开）",
          atom_starts == 1 and atom_dones == 1, f"ATOMIC_START={atom_starts} DONE={atom_dones}")
    check("G1 规划器留下校准+选宽决策轨迹",
          any(d.get("action") == "calibrate" for d in g1d.planner_decisions)
          and any(d.get("action") == "plan" for d in g1d.planner_decisions),
          f"decisions={len(g1d.planner_decisions)}")

    g1t = run_static_g1(limit=G1_LIMIT, label="tight")
    reports["g1_static_tight"] = g1t
    check("G1 静态-估计 + 同一真实预算：确定性 BudgetExceeded",
          g1t.status == "failed_budget" and g1t.error is not None and "budget" in g1t.error.lower(),
          f"status={g1t.status} err={g1t.error}")
    check("G1 静态失败发生在 Inflate 放大后的真实分片上（低估后果）",
          g1t.error is not None and "Inflate" in g1t.error,
          g1t.error or "")
    check("G1 静态失败运行同样无记账违例（失败路径也干净）",
          g1t.accounting_violations == [], f"{g1t.accounting_violations[:2]}")

    g1o = run_static_g1(limit=None, label="oracle")
    reports["g1_static_oracle"] = g1o
    check("G1 静态先知（无预算）正确完成且值一致",
          g1o.status == "ok" and g1o.truth_match is True and g1o.values == 47471232,
          f"status={g1o.status} value={g1o.values} peak={g1o.peak_ram}")
    check("G1 动态峰值显著低于静态整波先知（< 60%）",
          g1o.peak_ram and g1d.peak_ram and g1d.peak_ram < 0.6 * g1o.peak_ram,
          f"dynamic={g1d.peak_ram} static_oracle={g1o.peak_ram} "
          f"ratio={g1d.peak_ram / g1o.peak_ram:.2f}")
    check("G1 静态先知记账零违例", g1o.accounting_violations == [],
          f"{len(g1o.accounting_violations)} 条")

    print("\n== 2. G2 阻塞并发场景：流式动态（含预算落盘）vs 静态整波 ==")
    stab: list[dict] = []
    g2d_head = None
    for i, block in enumerate(STABILITY_BLOCKS):
        d = run_dynamic_g2(block_seconds=block, memory_limit=G2_CAP)
        reports[f"g2_dynamic_capped_rep{i}"] = d
        ev = g2_overlap_evidence(d)
        row = {"rep": i, "block_s": block, "status": d.status,
               "peak_ram": d.peak_ram, "spill_writes": d.spill_writes,
               "move_events": d.move_node_events, "reloads": d.reloads,
               "order": d.completion_order, "truth_match": d.truth_match,
               "violations": len(d.accounting_violations),
               "overlap_seconds": ev["overlap_seconds"],
               "first_result_t": ev["first_result_t"]}
        stab.append(row)
        if i == len(STABILITY_BLOCKS) - 1:
            g2d_head = d
        check(f"G2 动态预算640 重复#{i}（block={block}s）成功/不超预算/顺序值正确/零违例/有落盘",
              d.status == "ok" and (d.peak_ram or 0) <= G2_CAP
              and d.completion_order == list(range(8)) and d.truth_match is True
              and d.accounting_violations == [] and d.spill_writes > 0
              and d.reloads == d.spill_writes,
              f"peak={d.peak_ram} spill={d.spill_writes} reload={d.reloads} "
              f"overlap={row['overlap_seconds']}s")
    reports["g2_dynamic_capped"] = g2d_head
    check("G2 动态流式存在真实流水线重叠（DOWN 首任务早于 PROD 末任务）",
          g2_overlap_evidence(g2d_head)["overlap_seconds"] is not None
          and g2_overlap_evidence(g2d_head)["overlap_seconds"] > 0,
          f"overlap={g2_overlap_evidence(g2d_head)['overlap_seconds']}s")
    check("G2 阻塞窗口主导首结果时间（first≈gate_open+调度余量）",
          (g2d_head.timings.get("first_result_t") or 0) >= G2_BLOCK - 0.05,
          f"gate_open={g2d_head.timings.get('gate_open_t'):.3f} "
          f"first={g2d_head.timings.get('first_result_t'):.3f}")

    g2t = run_static_g2(block_seconds=G2_BLOCK, memory_limit=G2_CAP)
    reports["g2_static_capped"] = g2t
    check("G2 静态整波 + 同预算 640：确定性失败（全量分片同时驻留）",
          g2t.status == "failed_budget" and g2t.error is not None and "672" in (g2t.error or ""),
          f"status={g2t.status} err={g2t.error}")
    check("G2 静态预算失败路径记账零违例", g2t.accounting_violations == [],
          f"{g2t.accounting_violations[:2]}")

    g2u = run_dynamic_g2(block_seconds=G2_BLOCK, memory_limit=None)
    reports["g2_dynamic_uncapped"] = g2u
    check("G2 动态无预算：8 分片完成顺序 [0..7] 且值与独立真值完全一致",
          g2u.status == "ok" and g2u.completion_order == list(range(8))
          and g2u.truth_match is True and g2u.accounting_violations == [],
          f"order={g2u.completion_order} peak={g2u.peak_ram}")

    g2o = run_static_g2(block_seconds=G2_BLOCK, memory_limit=None)
    reports["g2_static_oracle"] = g2o
    ev_o = g2_overlap_evidence(g2o)
    check("G2 静态先知：顺序 [0..7]、值一致、零违例",
          g2o.status == "ok" and g2o.completion_order == list(range(8))
          and g2o.truth_match is True and g2o.accounting_violations == [],
          f"order={g2o.completion_order} peak={g2o.peak_ram}")
    check("G2 静态轨迹呈整波分离（DOWN 首任务不早于 PROD 末任务）",
          ev_o["overlap_seconds"] is not None and ev_o["overlap_seconds"] <= 0.02,
          f"overlap={ev_o['overlap_seconds']}s "
          f"(down_first={ev_o['down_first_start_t']}, prod_last={ev_o['prod_last_done_t']})")

    return stab


# ---------------------------------------------------------------------------
# comparison table
# ---------------------------------------------------------------------------
def _row(rep: RunReport, budget: str, strategy_label: str, key: str | None = None) -> dict:
    order = rep.completion_order if rep.completion_order else "—"
    value = rep.values
    if isinstance(value, int):
        value_txt = str(value)
    elif isinstance(value, dict):
        value_txt = "全部一致" if rep.truth_match else "不一致"
    else:
        value_txt = "—"
    return {
        "报告键": key or rep.key,
        "场景": rep.title,
        "策略": strategy_label,
        "状态": rep.status,
        "预算_B": rep.limit if rep.limit is not None else budget,
        "峰值RAM_B": rep.peak_ram,
        "磁盘峰值_B": rep.peak_disk_bytes,
        "溢出写次数": rep.spill_writes,
        "冷移事件": rep.move_node_events,
        "回载次数": rep.reloads,
        "完成顺序": order,
        "结果值": value_txt,
        "真值一致": rep.truth_match,
        "记账违例": len(rep.accounting_violations),
        "错误": rep.error,
    }


def print_table(rows: list[dict]) -> None:
    cols = ["场景", "策略", "状态", "预算_B", "峰值RAM_B", "溢出", "冷移", "回载",
            "顺序", "值", "违例"]
    print("\n== 3. 对照结果表 ==")
    header = " | ".join(f"{c:^10}" if c not in ("场景", "策略", "顺序", "值") else f"{c:<22}"
                        for c in cols)
    print(header)
    print("-" * len(header) + "--------------------------------------------------------------------------------")
    for r in rows:
        order = r["完成顺序"]
        order_txt = str(order) if isinstance(order, list) else str(order)
        if len(order_txt) > 12:
            order_txt = order_txt[:11] + "…"
        vals = {
            "场景": r["场景"][:20], "策略": r["策略"][:20], "状态": r["状态"],
            "预算_B": str(r["预算_B"]), "峰值RAM_B": str(r["峰值RAM_B"]),
            "溢出": str(r["溢出写次数"]), "冷移": str(r["冷移事件"]),
            "回载": str(r["回载次数"]), "顺序": order_txt,
            "值": str(r["结果值"]), "违例": str(r["记账违例"]),
        }
        print(" | ".join(f"{vals[c]:<22}" if c in ("场景", "策略", "顺序", "值")
                         else f"{vals[c]:>10}" for c in cols))
    print("\n关键读数：")
    g1d = next(r for r in rows if r["报告键"] == "g1_dynamic")
    g1o = next(r for r in rows if r["报告键"] == "g1_static_oracle")
    g2d = next(r for r in rows if r["报告键"] == "g2_dynamic_capped")
    g2o = next(r for r in rows if r["报告键"] == "g2_static_oracle")
    print(f"  · G1 低估：动态峰值 {g1d['峰值RAM_B']} B（预算 {g1d['预算_B']}），"
          f"静态估计同预算失败；静态先知峰值 {g1o['峰值RAM_B']} B "
          f"→ 动态省 {(1 - g1d['峰值RAM_B'] / g1o['峰值RAM_B']) * 100:.1f}% RAM。")
    print(f"  · G2 阻塞：动态+640B 预算峰值 {g2d['峰值RAM_B']} B 且全部成功（"
          f"溢出 {g2d['溢出写次数']} 次真实落盘/回载）；静态整波同预算确定性失败；"
          f"静态先知无预算峰值 {g2o['峰值RAM_B']} B。")


def main() -> int:
    t_start = time.monotonic()
    write_json = "--no-json" not in sys.argv
    print("=" * 96)
    print("pointwise 分段本地执行器 · 动态自适应 vs 静态分配 对照验证")
    print(f"Python {sys.version.split()[0]} | 工作目录 {Path(__file__).resolve().parent}")
    print("=" * 96)

    reports: dict[str, RunReport] = {}
    stability: list[dict] = []
    payload: dict = {}
    try:
        direct_smoke_checks()
        stability = run_all(reports)
        rows = [
            _row(reports["g1_dynamic"], "无", "动态自适应(探针校准+分段落盘)", "g1_dynamic"),
            _row(reports["g1_static_tight"], "无", "静态固定整波(错误估计+硬预算)", "g1_static_tight"),
            _row(reports["g1_static_oracle"], "无", "静态固定整波(先知无预算)", "g1_static_oracle"),
            _row(reports["g2_dynamic_capped"], "无", "动态流式+有界邮箱+压力落盘(640B)", "g2_dynamic_capped"),
            _row(reports["g2_static_capped"], "无", "静态整波+硬预算640B", "g2_static_capped"),
            _row(reports["g2_dynamic_uncapped"], "无", "动态流式(无预算参照)", "g2_dynamic_uncapped"),
            _row(reports["g2_static_oracle"], "无", "静态整波(无预算参照)", "g2_static_oracle"),
        ]
        print_table(rows)

        passed = sum(1 for c in CHECKS if c["passed"])
        total = len(CHECKS)
        print("\n" + "=" * 96)
        print(f"断言汇总：{passed}/{total} 通过；总耗时 {time.monotonic() - t_start:.1f}s")
        if all(c["passed"] for c in CHECKS):
            print("结论：全部验证通过 —— 低估与下游阻塞两类对抗下，动态执行器在峰值内存、")
            print("      完成顺序与结果值三个轴上均符合预期，单 owner 记账全程零违例，")
            print("      切分未触及不可拆算子。")
        else:
            print("结论：存在失败断言，见上方 [FAIL] 行。")
    except Exception:
        traceback.print_exc()
        payload["harness_error"] = traceback.format_exc()
        return 2
    finally:
        payload = {
            "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "python": sys.version.split()[0],
            "elapsed_s": round(time.monotonic() - t_start, 2),
            "checks": CHECKS,
            "stability_g2_capped": stability,
            "reports": {k: v.to_dict() for k, v in reports.items()},
        }
        if reports:
            try:
                payload["comparison"] = [
                    _row(reports["g1_dynamic"], "无", "dynamic-adaptive", "g1_dynamic"),
                    _row(reports["g1_static_tight"], "无", "static-estimate-tight", "g1_static_tight"),
                    _row(reports["g1_static_oracle"], "无", "static-oracle", "g1_static_oracle"),
                    _row(reports["g2_dynamic_capped"], "无", "dynamic-capped-640", "g2_dynamic_capped"),
                    _row(reports["g2_static_capped"], "无", "static-capped-640", "g2_static_capped"),
                    _row(reports["g2_dynamic_uncapped"], "无", "dynamic-uncapped", "g2_dynamic_uncapped"),
                    _row(reports["g2_static_oracle"], "无", "static-oracle", "g2_static_oracle"),
                ]
            except KeyError:
                pass
        if write_json:
            out = Path(__file__).resolve().parent / "verify_report.json"
            out.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str))
            print(f"\n证据 JSON 已写入：{out}")
    return 0 if all(c["passed"] for c in CHECKS) else 1


if __name__ == "__main__":
    raise SystemExit(main())
