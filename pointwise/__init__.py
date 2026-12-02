"""Pointwise delivery: a local shard-aware segmented execution engine.

Package layout
--------------
model.py       Graph / Node / Op / Shard / ShardData (real numeric payloads)
accounting.py  Single-owner memory accountant with peak tracking + invariants
spill.py       Real local-disk spill store with a small binary codec
runtime.py     Threaded pipeline runtime: bounded mailboxes, gates, workers,
               event log, memory-pressure director (spill / move pending node)
ops.py         Concrete operators used by the verification graphs
planner.py     Safe-cut validator, adaptive planner, fixed static wave planner
runner.py      Scenario drivers: dynamic vs static runs for G1/G2
scenarios.py   Small verification graphs + independent ground-truth references
"""

__version__ = "0.1.0"
