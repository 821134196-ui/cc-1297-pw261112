"""Single-owner memory accounting.

Every shard has exactly one owner bucket at any instant:

    source / mb:<edge> / node:<node> / results / disk

A handoff is a *transfer*: byte counters move from the old owner to the new
one.  The same shard can therefore never be counted in two live buckets at
once -- this is the structural guarantee behind "shards already dispatched to
a downstream must not accumulate again".

The accountant also owns the hard memory budget (``limit`` bytes of resident
payload).  It is thread-safe because worker threads and the controller move
shards concurrently.
"""
from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Optional

from .model import BudgetExceeded, Shard, ShardData, SpilledRef

if TYPE_CHECKING:
    from .spill import SpillStore


@dataclass
class Accountant:
    limit: Optional[int] = None
    _lock: threading.RLock = field(default_factory=threading.RLock, repr=False)
    ram_owner_bytes: dict[str, int] = field(default_factory=dict)
    disk_bytes: int = 0
    shard_owner: dict[str, str] = field(default_factory=dict)
    shard_resident: dict[str, bool] = field(default_factory=dict)
    shard_bytes: dict[str, int] = field(default_factory=dict)
    peak_ram: int = 0
    peak_owner: Optional[str] = None
    budget_violations: int = 0

    # ---- basic queries ----------------------------------------------------
    @property
    def resident_ram(self) -> int:
        with self._lock:
            return sum(self.ram_owner_bytes.values())

    def owner_bytes(self, owner: str) -> int:
        with self._lock:
            return self.ram_owner_bytes.get(owner, 0)

    def peak(self) -> int:
        with self._lock:
            return self.peak_ram

    # ---- lifecycle transitions -------------------------------------------
    def register(self, shard: Shard, owner: str) -> None:
        """A newly materialised resident shard enters ``owner``."""
        if not isinstance(shard.data, ShardData):
            raise TypeError("register expects a resident ShardData")
        n = shard.data.nbytes
        with self._lock:
            if shard.sid in self.shard_owner:
                raise AssertionError(f"shard {shard.sid} already registered")
            total = sum(self.ram_owner_bytes.values())
            if self.limit is not None and total + n > self.limit:
                self.budget_violations += 1
                raise BudgetExceeded(
                    f"memory budget {self.limit} exceeded: resident={total} "
                    f"+ shard {shard.sid} ({n}) = {total + n}"
                )
            self.shard_owner[shard.sid] = owner
            self.shard_resident[shard.sid] = True
            self.shard_bytes[shard.sid] = n
            self.ram_owner_bytes[owner] = self.ram_owner_bytes.get(owner, 0) + n
            self._update_peak_locked(owner)

    def transfer(self, shard: Shard, new_owner: str) -> None:
        """Move ownership of an existing shard (queue handoff / consumption)."""
        with self._lock:
            old = self.shard_owner.get(shard.sid)
            if old is None:
                raise AssertionError(f"transfer of unknown shard {shard.sid}")
            if old == new_owner:
                return
            n = self.shard_bytes[shard.sid]
            if self.shard_resident[shard.sid]:
                self.ram_owner_bytes[old] = self.ram_owner_bytes.get(old, 0) - n
                if self.ram_owner_bytes[old] == 0:
                    del self.ram_owner_bytes[old]
                self.ram_owner_bytes[new_owner] = (
                    self.ram_owner_bytes.get(new_owner, 0) + n
                )
                self._update_peak_locked(new_owner)
            # Spilled shards carry no RAM bytes; ownership still moves.
            self.shard_owner[shard.sid] = new_owner

    def release(self, shard: Shard) -> None:
        """A shard has been consumed/dead; drop all accounting."""
        with self._lock:
            owner = self.shard_owner.pop(shard.sid, None)
            if owner is None:
                return
            n = self.shard_bytes.pop(shard.sid, 0)
            self.shard_resident.pop(shard.sid, None)
            # Only remove RAM bytes if the shard is still resident (a spilled
            # shard already had its bytes removed at spill time).
            if isinstance(shard.data, ShardData):
                self.ram_owner_bytes[owner] = self.ram_owner_bytes.get(owner, 0) - n
                if self.ram_owner_bytes.get(owner, 0) <= 0:
                    self.ram_owner_bytes.pop(owner, None)

    def spill(self, shard: Shard, store: "SpillStore") -> SpilledRef:
        """Write a resident shard to disk and remove its RAM bytes."""
        with self._lock:
            if isinstance(shard.data, SpilledRef):
                return shard.data
            if not isinstance(shard.data, ShardData):
                raise TypeError("cannot spill non-resident payload")
            owner = self.shard_owner.get(shard.sid)
            n = shard.data.nbytes
            ref = store.write(shard.sid, shard.data)
            shard.data = ref
            self.shard_resident[shard.sid] = False
            self.disk_bytes += n
            self.ram_owner_bytes[owner] = self.ram_owner_bytes.get(owner, 0) - n
            if self.ram_owner_bytes.get(owner, 0) <= 0:
                self.ram_owner_bytes.pop(owner, None)
            return ref

    def load(self, shard: Shard, store: "SpillStore") -> ShardData:
        """Reload a spilled shard into RAM under its current owner.

        Enforces the same hard budget as :meth:`register`; raises
        :class:`BudgetExceeded` before touching disk/ledger so the caller can
        run the pressure director and retry.
        """
        with self._lock:
            ref = shard.data
            if isinstance(ref, ShardData):
                return ref
            n = ref.nbytes
            total = sum(self.ram_owner_bytes.values())
            if self.limit is not None and total + n > self.limit:
                self.budget_violations += 1
                raise BudgetExceeded(
                    f"memory budget {self.limit} exceeded on reload: "
                    f"resident={total} + shard {shard.sid} ({n}) = {total + n}"
                )
            data = store.read(ref.path)  # real disk read + checksum verify
            shard.data = data
            owner = self.shard_owner.get(shard.sid, "unknown")
            self.shard_resident[shard.sid] = True
            self.disk_bytes = max(0, self.disk_bytes - n)
            self.ram_owner_bytes[owner] = self.ram_owner_bytes.get(owner, 0) + n
            self._update_peak_locked(owner)
            try:
                store.delete(ref.path)
            except OSError:
                pass
            return data

    # ---- invariant checking ----------------------------------------------
    def check(self, registry: dict[str, Shard]) -> list[str]:
        with self._lock:
            return self._check_locked(registry)

    def _check_locked(self, registry: dict[str, Shard]) -> list[str]:
        """Cross-check counters against the actual shard registry.

        Caller must hold ``self._lock`` (and, when ``registry`` is the live
        runtime registry, the runtime registry lock) so the scan is atomic
        against transitions.  Returns violation strings (empty == consistent).
        """
        violations: list[str] = []
        computed_ram: dict[str, int] = {}
        total_resident_bytes = 0
        for sid, shard in registry.items():
            owner = self.shard_owner.get(sid)
            if owner is None:
                violations.append(f"shard {sid} in registry but no owner")
                continue
            resident = isinstance(shard.data, ShardData)
            if self.shard_resident.get(sid) != resident:
                violations.append(f"shard {sid} resident flag mismatch")
            if resident:
                n = shard.data.nbytes
                computed_ram[owner] = computed_ram.get(owner, 0) + n
                total_resident_bytes += n
                if self.shard_bytes.get(sid) != n:
                    violations.append(f"shard {sid} byte size mismatch")
            else:
                if not isinstance(shard.data, SpilledRef):
                    violations.append(f"shard {sid} has unknown payload")
        for owner, n in self.ram_owner_bytes.items():
            if computed_ram.get(owner, 0) != n:
                violations.append(
                    f"owner {owner}: counter={n} but registry sums="
                    f"{computed_ram.get(owner, 0)}"
                )
        for owner, n in computed_ram.items():
            if self.ram_owner_bytes.get(owner, 0) != n:
                violations.append(f"owner {owner}: registry={n} missing counter")
        if sum(self.ram_owner_bytes.values()) != total_resident_bytes:
            violations.append("resident total mismatch")
        if self.limit is not None and total_resident_bytes > self.limit:
            violations.append(
                f"resident {total_resident_bytes} exceeds limit {self.limit}"
            )
        return violations

    def snapshot(self) -> dict[str, int]:
        with self._lock:
            return {
                "resident_ram": sum(self.ram_owner_bytes.values()),
                "peak_ram": self.peak_ram,
                "disk_bytes": self.disk_bytes,
                **{f"owner:{k}": v for k, v in sorted(self.ram_owner_bytes.items())},
            }

    def _update_peak_locked(self, owner: str) -> None:
        total = sum(self.ram_owner_bytes.values())
        if total > self.peak_ram:
            self.peak_ram = total
            self.peak_owner = owner
