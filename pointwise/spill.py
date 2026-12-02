"""Local-disk spill store for partial intermediate results.

Each spilled shard is one real file under a spill directory with a tiny
versioned binary container plus a sha256 checksum.  Files are deleted as soon
as the shard is reloaded and consumed.
"""
from __future__ import annotations

import hashlib
import os
import struct
import tempfile
import threading
from pathlib import Path

from .model import ShardData, SpilledRef

MAGIC = b"PWSP"
VERSION = 1


class SpillStore:
    def __init__(self, root: str | os.PathLike[str] | None = None, keep: bool = False):
        if root is None:
            root = tempfile.mkdtemp(prefix="pointwise_spill_")
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.keep = keep
        self._lock = threading.Lock()
        self.bytes_on_disk = 0
        self.peak_disk = 0
        self.files_written = 0
        self.files_read = 0
        self.files_deleted = 0

    # ------------------------------------------------------------------
    @staticmethod
    def _safe_name(sid: str) -> str:
        return sid.replace("/", "_").replace(":", "_").replace("->", "__") + ".pwsp"

    def _container(self, data: ShardData) -> bytes:
        raw = data.encode()
        digest = hashlib.sha256(raw).digest()
        # magic(4) version(B) raw_len(Q) sha(32) raw
        header = MAGIC + struct.pack("<BQ", VERSION, len(raw)) + digest
        return header + raw

    @staticmethod
    def _parse(blob: bytes) -> ShardData:
        if len(blob) < 4 + 1 + 8 + 32 or blob[:4] != MAGIC:
            raise ValueError("bad spill container magic")
        version = blob[4]
        if version != VERSION:
            raise ValueError(f"unsupported spill version {version}")
        (raw_len,) = struct.unpack_from("<Q", blob, 5)
        digest = blob[13:45]
        raw = blob[45:]
        if len(raw) != raw_len:
            raise ValueError("spill length mismatch")
        if hashlib.sha256(raw).digest() != digest:
            raise ValueError("spill checksum mismatch")
        return ShardData.decode(raw)

    # ------------------------------------------------------------------
    def write(self, sid: str, data: ShardData) -> SpilledRef:
        payload = self._container(data)
        name = self._safe_name(sid)
        path = self.root / name
        with self._lock:
            tmp = path.with_suffix(".tmp")
            with open(tmp, "wb") as f:
                f.write(payload)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, path)
            self.bytes_on_disk += len(payload)
            self.peak_disk = max(self.peak_disk, self.bytes_on_disk)
            self.files_written += 1
        return SpilledRef(path=str(path), nbytes=data.nbytes,
                          sha256=hashlib.sha256(data.encode()).hexdigest())

    def read(self, path: str) -> ShardData:
        with open(path, "rb") as f:
            blob = f.read()
        with self._lock:
            self.files_read += 1
        return self._parse(blob)

    def delete(self, path: str) -> None:
        p = Path(path)
        try:
            size = p.stat().st_size
            p.unlink()
            with self._lock:
                self.bytes_on_disk = max(0, self.bytes_on_disk - size)
                self.files_deleted += 1
        except FileNotFoundError:
            pass

    def cleanup(self) -> None:
        if self.keep:
            return
        with self._lock:
            for p in self.root.glob("*.pwsp"):
                try:
                    p.unlink()
                    self.files_deleted += 1
                except OSError:
                    pass
            for p in self.root.glob("*.tmp"):
                try:
                    p.unlink()
                except OSError:
                    pass
            try:
                self.root.rmdir()
            except OSError:
                pass
