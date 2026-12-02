# pointwise — 分段自适应的本地计算图执行器

一个**零第三方依赖**（Python 3.11 标准库即可）的本地计算图执行器与对照验证 harness。
核心思想：计算图每跑完一个**小段（segment）**，控制器都能拿到该段的**真实产出字节数
与事件轨迹**，再据此校准成本模型、决定下一段的切分边界与批宽；内存紧张时把**尚未启动
节点的暂存输入冷移到磁盘**、把**部分中间结果写成带校验的真实 spill 文件**并在需要时
回载；所有分片在任意时刻只有**一个记账 owner**，下游已派分片只做所有权转移、绝不重复
累计；切分校验器保证任何切点都不会把**不可拆（atomic）算子**劈开。

验证用两张刻意设计的小图，对照「动态自适应 + 落盘/冷移」与「静态固定整波分配」，
在两类对抗场景下检查三个轴：**峰值内存、完成顺序、结果值**。

- 一键验证：`python3 /workspace/verify.py`（约 4 秒，39 条断言，退出码 0/1）
- 单元/端到端测试：`python3 -m unittest discover -s /workspace/tests -v`（25 个用例）
- 机器可读证据：运行后生成 `/workspace/verify_report.json`（含全部事件轨迹与指标）

---

## 1. 需求 → 机制 → 证据 对照

| 需求（原话要点） | 实现机制 | 验证证据 |
| --- | --- | --- |
| 每跑完一小段，拿到实际产出再决定后面从哪里切 | 预武装的边级 `Gate` 切障；控制器按段注入、等 `put_counts` 累计；探针段实测停放分片的真实 `nbytes`，`AdaptivePlanner.calibrate()` 校准（低估因子 6.091），`choose_width()` 按实测选后续批宽；每个段计划经 `SafeCutValidator` 校验 | G1 轨迹含 `calibrate` 决策（est=176 B → actual=1072 B）与 4 个 `plan` 决策，批宽 2→2；`verify.py` 断言决策轨迹存在 |
| 内存不够时支持**移动未启动的节点** | `Runtime.move_unstarted_nodes()`：遍历 `_started_nodes` 之外的节点，把其输入邮箱中已排队的分片逐个 spill（`MOVE_PENDING_NODE` 事件），节点保持 PENDING，输入在该段真正调度时从盘回载 | G1 中 `MOVE_PENDING_NODE` 同时命中 **Map（2 片，探针段后）** 与 **Reduce（6 片，后续段）**，`move_node_events=8`；G2 压力下命中 SINK 暂存输入 |
| 写出**部分中间结果** | `SpillStore` 真实二进制容器（`PWSP` magic + 版本 + 长度 + sha256 + 原始 int64 字节），tmp+fsync+`os.replace` 原子落盘；`Accountant.spill/load` 联动记账；回载后删除文件 | G1 8 次写 / 8 次回载（计数闭合），磁盘峰值 6414 B；G2 各重复 9–16 次写/回载；测试含往返、篡改检出、坏 magic 拒绝 |
| 已派给下游的分片**不能再次累计** | 单 owner 记账桶 `source / mb:<edge> / node:<id> / results / disk`；交接是 `transfer()` 计数器平移（move，不是 copy）；`admit_shard()`/`consume()` 在**同一把 accountant 锁 + registry 锁**下原子提交账本与注册表；10 ms 采样 invariant watcher + 终态原子 `check()` 交叉核对 | 全部 11 个 verify 运行 + 25 个测试 + 累计 40+ 次独立重复循环，`accounting_violations=0`；专门的记账单测覆盖 transfer/spill/load/双注册/超预算不改账 |
| 切分必须避开**不可拆算子** | `ReduceSumAllOp.atomic=True`，`Node.__post_init__` 强制 `splittable=False`；原子节点由 `_atomic_loop` 一次性 gather 全部 N 片，经流式 `_AtomicCtx`（载一片→求和→释放一片）执行；校验器规定：武装原子输入边做累积合法，但**打开该边**必须是无新注入的 `atomic_final` 段；`assert_no_cut_through_atomic()` 提供负向钩子 | 3 个非法计划/切点全部抛 `UnsafeCutError`（测试 + verify 双覆盖）；G1 轨迹 `ATOMIC_START/ATOMIC_DONE` 各恰好 1 条；结果 = 独立真值 47471232 |
| 小图对照静态分配，验证低估 | G1：Inflate 算子真实放大 8×，静态成本模型谎称 1:1（176 B vs 1072 B/片）；静态基线 `adaptive_memory=False`，错误预留 + 真实硬预算 → 真失败；动态探针校准 + 缩批 + 落盘成功 | 见 §3 G1 表：动态峰值 2144 B 成功；静态 tight（5000 B）在 `Inflate.s4` 确定性 `BudgetExceeded`（5536>5000）；静态先知峰值 6432 B 且值正确 |
| 下游暂时阻塞并发：峰值内存/完成顺序/结果值 | G2：`BlockedMapOp` 在真实 `threading.Event` 上阻塞 0.25 s；有界邮箱（cap=3）+ 源边 cap=2 形成真实背压；动态在 640 B 预算下压力落盘；静态基线整波停放全部 8 片 | 见 §4 G2 表：动态 capped 峰值 560 B、顺序 `[0..7]`、值全对；静态同预算在 `s5` 确定性失败（672>640）；无预算两者均顺序/值正确；事件 seq 证明动态流水线重叠、静态整波分离 |

---

## 2. 目录结构与运行方式

```
/workspace
├── verify.py                 # 主验证入口：39 条断言 + 对照表 + verify_report.json
├── verify_report.json        # 最近一次 verify 的机器可读证据（轨迹/指标/稳定性）
├── README.md
├── pointwise/                # 执行器包（仅标准库）
│   ├── model.py              # Shard/ShardData(array('q') 真实 int64 载荷)、Graph/Node/Edge、异常
│   ├── accounting.py         # 单 owner 记账器：register/transfer/release/spill/load + 不变量校验
│   ├── spill.py              # 真实磁盘 spill 容器（magic/版本/长度/sha256）与 SpillStore
│   ├── ops.py                # Source/Inflate(低估陷阱)/Transform/BlockedMap/ReduceSumAll(原子)/Sink
│   ├── planner.py            # SegmentPlan、SafeCutValidator、AdaptivePlanner、StaticWavePlanner
│   ├── runtime.py            # 多线程 Runtime：每节点一个 daemon worker、有界邮箱、切障、
│   │                         #   压力导演、原子 admit/consume、invariant 检查、事件日志
│   ├── scenarios.py          # G1/G2 小图构造 + 独立 Plain-Python 真值
│   └── runner.py             # 六个场景驱动：G1 动态/静态 tight/静态 oracle；
│                             #   G2 动态 capped/动态 uncapped/静态 capped/静态 oracle
└── tests/
    └── test_pointwise.py     # 25 个 unittest：spill/记账/校验器/真值/六类端到端/重复稳定性
```

```bash
# 全量对照验证（推荐；退出码 0 表示全部断言通过）
python3 /workspace/verify.py
python3 -I /workspace/verify.py --no-json   # 隔离模式也可运行

# 测试套件
cd /workspace && python3 -m unittest discover -s tests -v
cd /workspace && python3 -m unittest tests.test_pointwise -v

# 在自己的脚本里调用单个驱动
import sys; sys.path.insert(0, "/workspace")
from pointwise.runner import run_dynamic_g1, run_static_g1, run_dynamic_g2, run_static_g2
rep = run_dynamic_g1(limit=5000)          # RunReport: status/peak_ram/values/trace/...
rep = run_dynamic_g2(block_seconds=0.25, memory_limit=640)
```

`RunReport` 关键字段：`status`（`ok | failed_budget | timeout | error`）、
`peak_ram`、`peak_disk_bytes`、`spill_writes`、`move_node_events`、`reloads`、
`completion_order`、`values`、`truth_match`、`accounting_violations`、
`timings`、`planner_decisions`、`trace`（带单调事件 seq、t、kind、node、shard、nbytes）。

---

## 3. 场景 G1：成本低估（underestimation）

图（链）：

```
SRC(6 片 × 16×int64, 每片 176 B)
  → Inflate(×8 展开，不可拆? 否 —— 逐片可拆；真实每片 1072 B，静态模型谎称 176 B)
  → Map(y=3x+1)
  → ReduceSumAll  ★ atomic=True：把全部 6 片 gather 后一次性求和（不可拆）
  → Sink
预算：5000 B（按真实载荷字节计，含每片 48 B 元数据开销）
独立真值：Plain-Python 按同一数学重算，`truth_total = 47471232`
```

动态分段协议（`run_dynamic_g1`）：

1. 启动前先把 `Inflate->Map`（E1）与 `Map->Reduce`（E2）两道切障**关闭**（worker 启动前
   武装，杜绝竞态）；
2. **探针段**只注入 seq 0,1，等 2 片在 E1 停放，实测 `actual_per_shard=1072`，
   `calibrate(1072, 176)` → 因子 **6.091**；段末 `evict_segment_checkpoints`：
   冷移未启动的 Map 的 2 个输入片到盘；
3. 开 E1 让探针穿过 Map，在 E2 累积；再把未启动 Reduce 的 2 个 E2 输入片落盘；
4. 后续 seq 2..5 由 `choose_width` 选批宽（预算 0.9 目标下 w=2），分 `[2,3]`、`[4,5]`
   两段注入，每段等 E2 累计计数并做段末驱逐（Reduce 的 4 个新输入片依次冷移落盘）；
5. 最后 `atomic_final` 计划（无新注入、reason 标记）开 E2；原子 Reduce 流式回载 6 片
   求和，Sink 记录结果。

实测对照（最近一次 `verify.py`，数字在重复运行中稳定）：

| 运行 | 状态 | 预算 | 峰值 RAM | 溢出写 | 冷移 | 回载 | 结果值 | 真值 | 记账违例 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- | ---: |
| **G1 动态自适应** | `ok` | 5000 | **2144 B** | 8 | 8 | 8 | **47471232** | ✅ | 0 |
| G1 静态·错误估计+硬预算 | `failed_budget` | 5000 | 4640 B（失败时已记账峰值） | 0 | 0 | 0 | — | — | 0 |
| G1 静态·先知无预算 | `ok` | ∞ | 6432 B | 0 | 0 | 0 | 47471232 | ✅ | 0 |

静态 tight 的失败原文（确定性，多次复现一致）：

```
BudgetExceeded('memory budget 5000 exceeded: resident=4464 + shard Inflate.s4 (1072) = 5536')
```

即：静态计划表按 176 B/片预留整波，实际放大后的第 5 个 Inflate 分片把真实驻留推过预算；
静态基线 `adaptive_memory=False`，没有校准、没有 spill/recut，异常直接终止该波。
动态方案峰值仅为静态先知的 **33.3%（省 66.7%）**，且在硬预算内拿到完全相同的结果。
动态首结果时间约 0.042 s（无阻塞，主要是线程/段调度开销）。

---

## 4. 场景 G2：下游暂时阻塞的并发（blocked concurrency）

图（链）：

```
SRC(8 片 × 8×int64 = 112 B/片)
  → PROD(y=2x+1)
  → DOWN(BlockedMapOp：进入算子后在 threading.Event 上真实阻塞 0.25 s，再 y=x+seq)
  → Sink
邮箱：SRC→PROD capacity=2（动态注入背压）；PROD→DOWN capacity=3（显式有界背压）；
      DOWN→SINK capacity=8。
真值：`g2_truth(s)` 用 Plain-Python 独立计算（如 seq0 =
      [1,201,401,601,801,1001,1201,1401]，seq1 = [2002,…,3402]）。
```

并发行为是**真实线程**：每个非源节点一个 daemon worker，邮箱是有界 `queue.Queue`
（`put/get` 带 0.1–0.2 s 超时轮询，响应 stop/fatal）；DOWN 内的阻塞由独立定时器线程在
0.25 s 后 `gate.set()` 打开。阻塞期间 DOWN 持有 1 片在算子内等待，PROD 继续产出直到
capacity=3 的邮箱堆满并在 `put` 上背压，上游 SRC→PROD 边（cap=2）继而把控制器注入
也压住——形成完整的多级背压链。

实测对照：

| 运行 | 状态 | 预算 | 峰值 RAM | 溢出/回载 | 完成顺序 | 结果值 | 记账违例 |
| --- | --- | ---: | ---: | --- | --- | --- | ---: |
| **G2 动态 + 640 B 预算** | `ok` | 640 | **560 B**（=5 片） | 9–16 / 同数 | `[0,1,2,3,4,5,6,7]` | 8 片全部等于独立真值 | 0 |
| G2 静态整波 + 640 B 预算 | `failed_budget` | 640 | 560 B（失败前） | 0 | — | — | 0 |
| G2 动态·无预算 | `ok` | ∞ | 896 B | 0 | `[0..7]` | 全对 | 0 |
| G2 静态整波·先知无预算 | `ok` | ∞ | 896 B | 0 | `[0..7]` | 全对 | 0 |

静态 capped 的失败同样**确定性**（verify 与 4 次独立复现一致）：

```
BudgetExceeded('memory budget 640 exceeded: resident=560 + shard s5 (112) = 672')
```

静态分配的策略是「整波」：W1 把全部 8 个 PROD 产出停放在 `PROD->DOWN` 切边上
（cut gate 在 worker 启动前武装），8×112=896 B 的整波驻留与预算冲突，第 6 片（s5）
注册时即超限；它没有落盘/重切路径。动态流式 + 压力导演把邮箱里的 mb-owned 分片
spill 到盘（并冷移 SINK 尚未启动时停在 `DOWN->SINK` 的输入），驻留稳定压在 560 B，
预算内完成；回载后值与顺序不受影响。

**完成顺序轴**：两种策略在该链图上都输出 `[0..7]`（单 worker 串行 + FIFO 邮箱，
顺序由 seq 保持），但事件轨迹的结构完全不同，测试用**单调事件 seq**（而非墙钟）断言：

- 动态流式：`TASK_START DOWN.s0` 的事件 seq 早于 `TASK_DONE PROD.s7` —— 下游在
  上游波未跑完时就已开工，量化重叠约 **0.17–0.30 s**（随阻塞时长变化，见 JSON
  `stability_g2_capped[*].overlap_seconds`）；
- 静态整波：第一个 DOWN `TASK_START` 的 seq 晚于最后一个 PROD `TASK_DONE`
  （`prod_wave_done_t≈0.0012 s`，全部 PROD 完成并停放后才开 E_PD 切障）——严格
  波间分离，重叠 ≈ 0。

**结果值轴**：所有 `ok` 运行的 `sink.records` 与 `scenarios.g2_truth` 逐片逐值相等
（G1 为单一归约值 47471232）。阻塞只改变时序与内存，不改变确定性整数算术的结果。

**稳定性**：`verify.py` 内置 5 次 cap=640 动态重复（block 0.12/0.16/0.20/0.25/0.25 s），
峰值全部恰为 560 B、零违例、顺序/值全对；开发期另跑过 15 连 + 10 连 + 12 连混合
压力循环（含同预算静态 4 连），结果一致。25 个 unittest 全部通过（约 3.4 s）。

---

## 5. 正确性与并发安全设计要点

1. **单 owner 记账是结构不变量，不是事后统计。**
   每个 sid 在 `Accountant.shard_owner` 中恰有一个 owner；`register` 是出生、
   `transfer` 是所有权平移（驻留时 RAM 计数器旧 owner 减、新 owner 加；spilled
   分片只移 owner 不移字节）、`release` 是消亡。预算检查在任何账本变更之前，超限
   只增 `budget_violations` 并抛 `BudgetExceeded`，不改账。
2. **账本与注册表的提交原子化。**
   早期版本先 `acc.register` 再 `rt.shards[sid]=...`，watcher 可能在两个临界区之间
   观察到「已计数未注册」。现已由 `Runtime.admit_shard()` 在同一把
   `acc._lock`（RLock）持有内完成 register（含自适应 relief+retry）与
   `_reg_lock` 下的注册表插入；`Runtime.consume()` 以相同锁序（accountant →
   registry）原子移除两边。`check_invariants()` 以同一锁序扫描，因此采样不可能看到
   半应用的转换。该修复由压力循环中的真实违例驱动，并由后续 40+ 次零违例运行固化。
3. **回载也受硬预算约束。** `Accountant.load` 在读盘前按 `SpilledRef.nbytes`
   做预算检查；`load_if_spilled` 在锁内捕获 `BudgetExceeded` → 压力导演 → 重试，
   避免并发 admit 偷走 relief 腾出的空间而使峰值破限。
4. **压力动作只动「可安全驱逐」的分片。** `_safe_spill_mb_shard` 在 accountant
   锁内二次确认 owner 仍为 `mb:*` 且载荷仍是 `ShardData`；与 worker 并发 dequeue
   竞争时要么成功落盘（Shard 对象共享、data 换为 SpilledRef，下游回载即可），
   要么放弃。节点正在处理的 `node:*` 分片是不可驱逐的工作集——这也是 640 B 预算下
   动态峰值下限为 560 B（5 片）的原因；预算若低到连不可驱逐工作集都放不下，
   `pressure_relieve` 会在 6 轮驱逐后诚实抛出 `cannot fit after eviction`，
   而不是破坏记账。
5. **切分安全是调度属性。** 原子算子不参与逐片循环：`_atomic_loop` 恰好 gather
   `atomic_counts["Reduce"]=6` 片、`apply_all` 只调用一次；切点只存在于边（邮箱/
   切障）上，校验器禁止「打开原子输入边的同段注入」和「非 atomic_final 理由」，
   负向测试覆盖 `Reduce.gather_split` 这类穿过算子内部的伪切点。
6. **观测本身不影响结论。** invariant watcher 每 10 ms 采样一次并把违例累计进
   报告；驱动 `finally` 中 shutdown（置 stop、开所有 gate、join 线程）后做一次
   权威终态校验，两者合并写入 `accounting_violations`。

## 6. 范围与取舍

- 仅用标准库；载荷用 `array('q')` 真实 int64 缓冲，spill 是真实文件 I/O
  （fsync + sha256），不是模拟字典。
- 执行图为链形小图（runtime 的线程/邮箱/记账机制本身支持任意单输入 DAG 边，
  验证图刻意保持小而可手算真值）；线程在 CPython GIL 下不提供算术并行，
  但提供了**真实的并发调度、阻塞、背压与锁竞争**——这正是本验证关注的语义。
- 峰值口径是 accountant 统计的**分片载荷字节**（含每片 48 B 元数据），
  不含 Python 运行时/RSS；报告另附 `ru_maxrss` 作为进程级参照。
- 未做 git commit（按要求等待你的指示）；`verify_report.json` 是生成物，
  可随时删除后用 `python3 verify.py` 重新生成。
