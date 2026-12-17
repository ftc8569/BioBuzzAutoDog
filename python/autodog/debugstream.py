"""The robot's test stream: what the auto dog on the robot sees and decides, sent to a laptop.

The "Auto Dog Chase" OpMode listens on a TCP port (AutoDogTuning.streamPort) and sends one client a stream of
messages. Each message is one type byte, a 4-byte big-endian length, and the payload:

  M   JSON: the camera intrinsics and mount, the detector thresholds and the tuning, once after connecting
  T   JSON: one tick record, the same fields as a laptop run log (autodog/runlog.py)
  F   a 4-byte big-endian frame number, then a JPEG of that camera frame

StreamRecorder writes them as a run directory (meta.json, ticks.jsonl, frames/), so that autotune and review
work on a run from the robot as they do on a run from the laptop.
"""

from __future__ import annotations

import json
import socket
import struct
import time
from pathlib import Path

DEFAULT_PORT = 8569
META, TICK, FRAME = b"M", b"T", b"F"


def pack(kind: bytes, payload: bytes) -> bytes:
    return kind + struct.pack(">I", len(payload)) + payload


def pack_frame(seq: int, jpeg: bytes) -> bytes:
    return pack(FRAME, struct.pack(">I", seq) + jpeg)


def _exactly(sock: socket.socket, n: int) -> bytes | None:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            return None
        buf += chunk
    return bytes(buf)


def messages(sock: socket.socket):
    """Yields (kind, payload) until the robot closes the connection."""
    while True:
        head = _exactly(sock, 5)
        if head is None:
            return
        payload = _exactly(sock, struct.unpack(">I", head[1:])[0])
        if payload is None:
            return
        yield head[:1], payload


class StreamRecorder:
    """Writes the stream as a run directory under `root`."""

    def __init__(self, root: str | Path) -> None:
        self.dir = Path(root) / (time.strftime("%Y%m%d-%H%M%S") + "-robot")
        (self.dir / "frames").mkdir(parents=True, exist_ok=True)
        self._ticks = open(self.dir / "ticks.jsonl", "w")
        self.meta: dict | None = None
        self.ticks = self.frames = 0

    def take(self, kind: bytes, payload: bytes):
        """Stores one message. Returns ("meta", dict), ("tick", dict) or ("frame", (seq, jpeg bytes))."""
        if kind == META:
            self.meta = json.loads(payload)
            (self.dir / "meta.json").write_text(json.dumps(self.meta, indent=2))
            return "meta", self.meta
        if kind == TICK:
            self._ticks.write(payload.decode() + "\n")
            self.ticks += 1
            if self.ticks % 30 == 0:
                self._ticks.flush()
            return "tick", json.loads(payload)
        if kind == FRAME:
            seq, jpeg = struct.unpack(">I", payload[:4])[0], payload[4:]
            (self.dir / "frames" / f"{seq:06d}.jpg").write_bytes(jpeg)
            self.frames += 1
            return "frame", (seq, jpeg)
        return "unknown", None

    def close(self) -> None:
        self._ticks.close()
