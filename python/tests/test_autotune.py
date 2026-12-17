"""autotune works out the camera mount and the ball colors from a recorded run."""

import json
import math

import cv2
import numpy as np

from autodog import autotune
from autodog.config import CameraIntrinsics, CameraMount, TrackerConfig
from autodog.detect import biobuzz_ranges
from autodog.geometry import Projector

INTR = CameraIntrinsics(fx=393.0, fy=393.0, cx=640.0, cy=360.0)
MOUNT = CameraMount(x=0.15, y=0.0, z=0.31, pitch_rad=math.radians(36), roll_rad=math.radians(2))
CFG = TrackerConfig.biobuzz()
# BGR of balls under dim, warm light: the yellow is too dark and too orange for the default range.
PAINT = {"Y": (20, 90, 160), "R": (40, 40, 200), "B": (200, 90, 30)}


def render(balls, rng) -> np.ndarray:
    """A frame with `balls` (x, y, color) on the floor, seen from the robot at the origin facing +x."""
    img = np.full((720, 1280, 3), 70, np.uint8)
    img[:120] = (60, 150, 190)  # a wooden wall above the horizon, in the yellow range
    for x, y, color in sorted(balls, key=lambda b: -math.hypot(b[0], b[1])):
        r = CFG.ball_radii[color]
        cam = Projector(INTR, MOUNT, 0.0, 1e9)
        (u, v), = cam.field_to_pixel([[x, y, r]])
        radius = float(autotune.expected_radius(INTR, MOUNT, [[u, v]], r)[0])
        cv2.circle(img, (int(round(u)), int(round(v))), int(round(radius)), PAINT[color], -1, cv2.LINE_AA)
    return np.clip(img + rng.normal(0, 3, img.shape), 0, 255).astype(np.uint8)


def record(tmp_path, frames: int = 40):
    run = tmp_path / "run"
    (run / "frames").mkdir(parents=True)
    wrong = CameraMount(x=0.15, y=0.0, z=0.28, pitch_rad=math.radians(28))  # what the run believed
    meta = {"args": {"game": "biobuzz"}, "intrinsics": INTR.__dict__, "mount": wrong.__dict__}
    (run / "meta.json").write_text(json.dumps(meta))
    rng = np.random.default_rng(1)
    for i in range(frames):
        balls = [(rng.uniform(0.4, 2.2), rng.uniform(-0.9, 0.9), "YYRB"[j % 4]) for j in range(6)]
        cv2.imwrite(str(run / "frames" / f"{i:06d}.jpg"), render(balls, rng))
    (run / "ticks.jsonl").write_text("")
    return run


def test_fits_the_mount_from_ball_sizes():
    rng = np.random.default_rng(0)
    uv = np.column_stack([rng.uniform(100, 1180, 80), rng.uniform(150, 700, 80)])
    radius = autotune.expected_radius(INTR, MOUNT, uv, 0.03556) * rng.normal(1, 0.03, 80)
    fit = autotune.fit_mount(INTR, uv, radius, 0.03556)
    assert abs(fit.pitch_deg - 36) <= 1.5 and abs(fit.roll_deg - 2) <= 1.5 and abs(fit.height_m - 0.31) < 0.02
    assert fit.trusted


def test_a_run_gives_the_mount_and_better_colors(tmp_path):
    run = record(tmp_path)
    report = autotune.analyze(run)
    fit = report["mount_fit"]
    assert fit["trusted"] and abs(fit["pitch_deg"] - 36) <= 2 and abs(fit["height_m"] - 0.31) < 0.03
    yellow = report["colors"]["Y"]
    assert yellow["change"] and yellow["after"]["found"] > yellow["before"]["found"]
    assert yellow["after"]["found"] >= 0.9 * yellow["after"]["balls"]
    assert not report["colors"]["R"]["change"]  # red was already found
    assert list((run / "autotune").glob("review_*.jpg"))
    tuning = autotune.apply(report, tmp_path / "tuned.json")
    assert tuning["mount"]["pitch_deg"] == fit["pitch_deg"]
    assert autotune.ranges_from_json(autotune.load_tuning(tmp_path / "tuned.json")["ranges"])
    assert any("camPitchDownDeg" in line for line in autotune.kotlin_lines(report))


def test_no_balls_changes_nothing(tmp_path):
    run = record(tmp_path, frames=0)
    rng = np.random.default_rng(2)
    for i in range(10):  # yellow clutter of every size, no balls
        img = np.full((720, 1280, 3), 70, np.uint8)
        for _ in range(8):
            center = (int(rng.uniform(0, 1280)), int(rng.uniform(0, 720)))
            cv2.circle(img, center, int(rng.uniform(4, 150)), (30, 200, 240), -1)
        cv2.imwrite(str(run / "frames" / f"{i:06d}.jpg"), img)
    report = autotune.analyze(run)
    assert report["mount_to_use"]["from"] != "fit"
    assert report["ranges"] == autotune.ranges_to_json(biobuzz_ranges())
