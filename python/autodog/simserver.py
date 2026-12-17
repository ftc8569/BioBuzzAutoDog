"""Runs the auto dog detector and tracker on camera frames from the 3D match simulator.

The browser simulator (ftc-biobuzz-sim) renders what a camera on the robot
sees and posts each frame here, as raw RGBA bytes or as a JPEG, with the robot's odometry pose. This
server runs the same ColorBallDetector and BallTracker the robot code is ported
from, and replies with the blobs, the tracks and the chase target, in the
auto dog field frame (origin at a field corner, meters, CCW heading).

  cd python && .venv/bin/python -m autodog.simserver            # port 8765
  POST /frame?t=..&x=..&y=..&th=..&hfov=..&pitch=..&cz=..&cx=..&field=..&color=Y
       raw RGBA body: add &w=1280&h=720, and &jpeg=75 to compress it as the MJPG camera does
"""

from __future__ import annotations

import argparse
import json
import math
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np

from .autotune import load_tuning, ranges_from_json
from .config import CameraIntrinsics, CameraMount, TrackerConfig
from .detect import ColorBallDetector, DetectorConfig, biobuzz_ranges
from .targeting import flower_zones
from .tracker import BallTracker, Detection

MAX_CHASE_SPEED = 2.5  # m/s: a track faster than this is a ball in the air (TargetingConfig.match)

# A ball that rides on a robot or sits in the HIVE is above the floor. Projected to the floor it lands far
# behind where it is, so it looks too big for that distance. A blob this many times larger than a floor ball
# would be at its projected spot is not on the floor, and the tracker does not get it.
MAX_SIZE_RATIO = 1.7

# --default-colors: the untuned detector, to see what the tuning changed.
DEFAULT_COLORS = False
# --save DIR: every SAVE_EVERY-th frame is written there as the detector saw it, to compare with real footage.
SAVE_DIR: str | None = None
SAVE_EVERY = 15
_saved = 0

# Smallest blob the detector keeps, in pixels at 1280 x 720 (the limit the camera study used).
MIN_BLOB_PX = 40.0


def pinhole(hfov_deg: float, width: int, height: int) -> CameraIntrinsics:
    """An ideal lens with the given horizontal field of view and square pixels."""
    f = (width / 2) / math.tan(math.radians(hfov_deg) / 2)
    return CameraIntrinsics(fx=f, fy=f, cx=width / 2, cy=height / 2, width=width, height=height)


class Session:
    """One tracker, rebuilt when the camera setup changes or the simulator's clock goes back."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.key: tuple | None = None
        self.tracker: BallTracker | None = None
        self.detector: ColorBallDetector | None = None
        self.last_t = -1.0

    def _build(self, key: tuple) -> None:
        hfov, pitch, cz, cx, field, width, height = key
        cfg = TrackerConfig.biobuzz(field_size=(field, field))
        mount = CameraMount(x=cx, y=0.0, z=cz, pitch_rad=math.radians(pitch))
        self.tracker = BallTracker(pinhole(hfov, width, height), mount, cfg)
        # The same detector as the laptop's live mode: the tuned colors, the bright-side check and the piles.
        tuned = None if DEFAULT_COLORS else load_tuning()
        self.detector = ColorBallDetector(DetectorConfig(
            ranges=ranges_from_json(tuned["ranges"]) if tuned else biobuzz_ranges(),
            min_area_frac=MIN_BLOB_PX / (1280 * 720),
            min_peak_v=(tuned or {}).get("min_peak_v", {}),
            clump_colors=(tuned or {}).get("clump_colors", "") if tuned else ""))
        self.key = key

    def _raised(self, blob, pose) -> bool:
        """True if the blob is too big to be a ball on the floor where its ray meets the floor."""
        proj = self.tracker.projector_for(blob.color)
        proj.set_pose(*pose)
        hit = proj.project(blob.u, blob.v, 1.0)
        if hit is None:
            return False  # the tracker rejects it anyway
        expected = BallTracker.expected_radius(proj, blob.u, blob.v, hit.range_m)
        return bool(blob.radius > MAX_SIZE_RATIO * expected)

    def frame(self, jpeg: bytes, q: dict[str, str]) -> dict:  # jpeg: the request body
        start = time.perf_counter()
        if "w" in q:
            width, height = int(q["w"]), int(q["h"])
            if len(jpeg) != width * height * 4:
                raise ValueError("The body is not w x h RGBA bytes.")
            img = cv2.cvtColor(np.frombuffer(jpeg, np.uint8).reshape(height, width, 4), cv2.COLOR_RGBA2BGR)
            quality = int(q.get("jpeg", 0))
            if 0 < quality < 100:  # the camera streams MJPG, so the detector sees compression artifacts
                packed = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])[1]
                img = cv2.imdecode(packed, cv2.IMREAD_COLOR)
        else:
            img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                raise ValueError("The body is not a JPEG image.")
        height, width = img.shape[:2]
        t = float(q["t"])
        global _saved
        if SAVE_DIR:
            if _saved % SAVE_EVERY == 0:
                cv2.imwrite(f"{SAVE_DIR}/{_saved:06d}.jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 95])
            _saved += 1
        pose = (float(q["x"]), float(q["y"]), float(q["th"]))
        key = (float(q["hfov"]), float(q["pitch"]), float(q["cz"]), float(q["cx"]), float(q["field"]),
               width, height)
        color = q.get("color") or None
        with self.lock:
            if key != self.key or t < self.last_t or q.get("reset") == "1":
                self._build(key)
            self.last_t = t
            blobs = self.detector.blobs(img)
            raised = [self._raised(b, pose) for b in blobs]
            dets = [Detection(b.u, b.v, b.color, b.radius)
                    for b, up in zip(blobs, raised, strict=True) if not up and not b.stacked]
            self.tracker.tick(t, dets, pose=pose)
            # As on the robot: nothing at a FLOWER and nothing that flies, unless flowers=1 asks for them.
            zones = () if q.get("flowers") == "1" else flower_zones(float(q["field"]))
            target = self.tracker.target(
                t, pose=pose, color=color,
                skip=lambda x, y, vx, vy: math.hypot(vx, vy) > MAX_CHASE_SPEED
                or any(math.hypot(x - zx, y - zy) <= zr for zx, zy, zr in zones))
            cfg = self.tracker.cfg
            tracks = [{
                "id": tr.id, "x": float(tr.position[0]), "y": float(tr.position[1]),
                "vx": float(tr.velocity[0]), "vy": float(tr.velocity[1]),
                "color": self.tracker.color_of(tr.id), "confirmed": bool(tr.confirmed(cfg.confirm_hits)),
            } for tr in self.tracker.tracks]
        return {
            "t": t,
            "ms": round((time.perf_counter() - start) * 1000, 1),
            "detections": [{"u": round(b.u, 1), "v": round(b.v, 1), "r": round(b.radius, 1), "color": b.color,
                            "raised": up} for b, up in zip(blobs, raised, strict=True)],
            "tracks": tracks,
            "target": None if target is None else {
                "id": target.track_id, "x": float(target.position[0]), "y": float(target.position[1]),
                "vx": float(target.velocity[0]), "vy": float(target.velocity[1]), "color": target.color,
                "distance": float(target.distance),
            },
        }


SESSION = Session()


class Handler(BaseHTTPRequestHandler):
    def _send(self, code: int, body: dict) -> None:
        raw = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(raw)

    def do_OPTIONS(self) -> None:  # noqa: N802 (http.server naming)
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "POST, GET, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Access-Control-Max-Age", "86400")
        self.end_headers()

    def do_GET(self) -> None:  # noqa: N802
        self._send(200, {"ok": True, "service": "autodog.simserver"})

    def do_POST(self) -> None:  # noqa: N802
        url = urlparse(self.path)
        if url.path != "/frame":
            self._send(404, {"error": "POST /frame"})
            return
        body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        try:
            q = {k: v[0] for k, v in parse_qs(url.query).items()}
            self._send(200, SESSION.frame(body, q))
        except (KeyError, ValueError) as err:
            self._send(400, {"error": str(err)})

    def log_message(self, *_args) -> None:
        pass  # one line per frame at 30 fps would bury everything else


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--save", help="directory for every 15th frame, as the detector saw it")
    ap.add_argument("--default-colors", action="store_true", help="the untuned detector")
    args = ap.parse_args()
    global SAVE_DIR, DEFAULT_COLORS
    DEFAULT_COLORS = args.default_colors
    if args.save:
        import os

        os.makedirs(args.save, exist_ok=True)
        SAVE_DIR = args.save
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"auto dog sim server on http://127.0.0.1:{args.port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
