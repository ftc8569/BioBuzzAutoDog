"""Tunes the ball colors and the camera mount from a recorded run, without being told what is in the frames.

Record a run with `autodog_run.py live --log runs` (or `robot --log runs`), then:

  python -m autodog.autotune runs/<run>            # report + review images in runs/<run>/autotune/
  python -m autodog.autotune runs/<run> --apply    # also write autodog_tuned.json, which autodog_run.py loads

How it knows what a ball is without trusting the color ranges it is tuning:

1. Mount. A ball on the floor has a known size, so its radius in pixels at an image position depends only on
   the camera's pitch, roll and height. The fit picks the mount that explains the sizes of the round blobs.
2. Colors. A second detector with much looser color ranges finds round blobs. Those that have the size of a
   ball on the floor for the fitted mount are taken as balls. The ones the real detector did not report are
   the misses. The pixels of all of them give the new ranges, which are kept only if they find more balls
   without adding blobs that are not ball sized.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np

from .config import CameraIntrinsics, CameraMount, TrackerConfig
from .detect import Blob, ColorBallDetector, ColorRange, DetectorConfig, biobuzz_ranges
from .geometry import robot_from_camera

TUNING_FILE = Path(__file__).resolve().parent.parent / "autodog_tuned.json"
# The robot's detector keeps blobs from 40 px of area at 1280 x 720 (AutoDogVision.minAreaPx).
MIN_AREA_FRAC = 40.0 / (1280 * 720)

# Wide ranges that take in a ball under bad light. They also take in a lot that is not a ball, so only round
# blobs of the right size count.
LOOSE = [
    ColorRange("Y", [((12, 50, 60), (45, 255, 255))]),
    ColorRange("R", [((0, 70, 50), (12, 255, 255)), ((163, 70, 50), (180, 255, 255))]),
    ColorRange("B", [((90, 70, 40), (135, 255, 255))]),
]
# A blob counts as a ball on the floor when its radius is within these factors of the expected radius.
SIZE_OK = (0.65, 1.5)
MIN_BALLS_FOR_MOUNT = 20
MIN_BALLS_FOR_COLOR = 15


# ----------------------------------------------------------------------------------------------- mount
@dataclass
class MountFit:
    pitch_deg: float
    roll_deg: float
    height_m: float
    n: int
    spread: float  # median absolute error of log(observed radius / expected radius)
    pitch_sd: float
    roll_sd: float
    height_sd: float

    @property
    def trusted(self) -> bool:
        return self.n >= MIN_BALLS_FOR_MOUNT and self.pitch_sd <= 2.0 and self.height_sd <= 0.03 \
            and self.spread <= 0.12


def _rays(intr: CameraIntrinsics, uv: np.ndarray) -> np.ndarray:
    """Unit-depth rays in the camera frame for pixels (N x 2)."""
    k = np.array([[intr.fx, 0, intr.cx], [0, intr.fy, intr.cy], [0, 0, 1]], float)
    n = cv2.undistortPoints(uv.reshape(-1, 1, 2).astype(np.float64), k, np.asarray(intr.dist, float))
    return np.column_stack([n.reshape(-1, 2), np.ones(len(uv))])


def _down(mount: CameraMount) -> np.ndarray:
    """The vector whose dot product with a camera ray is how fast the ray goes down."""
    return -robot_from_camera(mount)[2, :3]


def expected_radius(intr: CameraIntrinsics, mount: CameraMount, uv, ball_r) -> np.ndarray:
    """Radius in pixels of a ball of radius `ball_r` resting on the floor and seen at pixel `uv`.

    The ray through the pixel meets the plane of ball centers at depth s = (z - R) / down. A sphere off the
    lens axis images as an ellipse whose long half-axis is f R |ray| / s. nan where the ray never lands.
    """
    d = _rays(intr, np.asarray(uv, float).reshape(-1, 2))
    down = d @ _down(mount)
    ball_r = np.broadcast_to(np.asarray(ball_r, float), down.shape)
    with np.errstate(invalid="ignore", divide="ignore"):
        r = intr.fx * ball_r * np.linalg.norm(d, axis=1) * down / (mount.z - ball_r)
    return np.where(down > 1e-6, r, np.nan)


def fit_mount(intr: CameraIntrinsics, uv, radius_px, ball_r, height: float | None = None,
              seed: int = 0) -> MountFit | None:
    """Fits pitch, roll and height (or pitch and roll, with `height` given) to the sizes of floor balls."""
    uv, radius_px = np.asarray(uv, float).reshape(-1, 2), np.asarray(radius_px, float)
    ball_r = np.broadcast_to(np.asarray(ball_r, float), radius_px.shape)
    if len(uv) < 6:
        return None
    d = _rays(intr, uv)
    base = np.log(radius_px) - np.log(intr.fx * ball_r * np.linalg.norm(d, axis=1))
    grid = [(p, r) for p in np.arange(0.0, 89.6, 0.5) for r in np.arange(-8.0, 8.1, 1.0)]
    downs = np.array([_down(CameraMount(z=1.0, pitch_rad=math.radians(p), roll_rad=math.radians(r)))
                      for p, r in grid])
    with np.errstate(invalid="ignore", divide="ignore"):
        g = base[None, :] - np.log(downs @ d.T)  # log(observed / expected) + log(1 / (z - R))
    r_mean = float(ball_r.mean())

    def solve(cols: np.ndarray):
        gc = g[:, cols]
        # With the height free it is one offset for all balls, so the median takes it out.
        off = np.nanmedian(gc, axis=1) if height is None else np.full(len(grid), -math.log(height - r_mean))
        cost = np.nanmedian(np.abs(gc - off[:, None]), axis=1)
        cost[np.isnan(gc).any(axis=1)] = np.inf
        i = int(np.argmin(cost))
        return grid[i][0], grid[i][1], r_mean + math.exp(-off[i]), float(cost[i])

    every = np.arange(len(uv))
    pitch, roll, z, cost = solve(every)
    if not math.isfinite(cost):
        return None
    rng = np.random.default_rng(seed)
    boot = np.array([solve(rng.choice(every, len(every)))[:3] for _ in range(40)])
    sd = boot.std(axis=0)
    return MountFit(float(pitch), float(roll), float(z), len(uv), cost, *(float(v) for v in sd))


# ---------------------------------------------------------------------------------------------- colors
def ranges_to_json(ranges: list[ColorRange]) -> dict:
    return {r.color: [[list(lo), list(hi)] for lo, hi in r.boxes] for r in ranges}


def ranges_from_json(data: dict) -> list[ColorRange]:
    return [ColorRange(c, [(tuple(lo), tuple(hi)) for lo, hi in boxes]) for c, boxes in data.items()]


def propose_range(color: str, hsv: np.ndarray, loose: ColorRange) -> ColorRange:
    """A color range that takes in the middle of the ball pixels `hsv` (N x 3), no wider than `loose`."""
    lo_s, lo_v = loose.boxes[0][0][1], loose.boxes[0][0][2]
    s_min = int(max(lo_s, np.percentile(hsv[:, 1], 5) - 15))
    v_min = int(max(lo_v, np.percentile(hsv[:, 2], 5) - 15))
    if color == "R":  # red wraps around H = 0: work on the hue turned half way round
        h = (hsv[:, 0].astype(int) + 90) % 180
        lo, hi = np.percentile(h, 2) - 3, np.percentile(h, 98) + 3
        low_max = int(np.clip(hi - 90, 2, loose.boxes[0][1][0]))
        high_min = int(np.clip(lo + 90, loose.boxes[1][0][0], 178))
        return ColorRange("R", [((0, s_min, v_min), (low_max, 255, 255)),
                                ((high_min, s_min, v_min), (180, 255, 255))])
    h_lo = int(max(loose.boxes[0][0][0], np.percentile(hsv[:, 0], 2) - 3))
    h_hi = int(min(loose.boxes[0][1][0], np.percentile(hsv[:, 0], 98) + 3))
    return ColorRange(color, [((h_lo, s_min, v_min), (h_hi, 255, 255))])


def _disc_pixels(hsv: np.ndarray, b: Blob, keep: int = 300, rng=None) -> np.ndarray:
    """HSV values from the inner disc of a blob, away from its edge."""
    mask = np.zeros(hsv.shape[:2], np.uint8)
    cv2.circle(mask, (int(round(b.u)), int(round(b.v))), max(1, int(0.7 * b.radius)), 255, -1)
    px = hsv[mask > 0]
    if len(px) > keep:
        px = px[(rng or np.random.default_rng(0)).choice(len(px), keep, replace=False)]
    return px


def _matches(b: Blob, others: list[Blob]) -> bool:
    return any(o.color == b.color and math.hypot(o.u - b.u, o.v - b.v) < max(o.radius, b.radius)
               for o in others)


def _inside(b: Blob, w: int, h: int) -> bool:
    return b.u - b.radius > 2 and b.v - b.radius > 2 and b.u + b.radius < w - 3 and b.v + b.radius < h - 3


class Sizer:
    """Says whether a blob has the size of a ball on the floor."""

    def __init__(self, intr: CameraIntrinsics, mount: CameraMount, cfg: TrackerConfig) -> None:
        self.intr, self.mount, self.cfg = intr, mount, cfg

    def ratio(self, b: Blob) -> float:
        r = self.cfg.ball_radii.get(b.color, self.cfg.ball_radius)
        return float(b.radius / expected_radius(self.intr, self.mount, [[b.u, b.v]], r)[0])

    def ball_sized(self, b: Blob) -> bool:
        ratio = self.ratio(b)
        return bool(SIZE_OK[0] <= ratio <= SIZE_OK[1])


def score(frames: list[np.ndarray], balls: list[list[Blob]], ranges: list[ColorRange], sizer: Sizer) -> dict:
    """How many of the `balls` a detector with `ranges` finds, and how many blobs it adds that are not."""
    det = ColorBallDetector(DetectorConfig(ranges=ranges, min_area_frac=MIN_AREA_FRAC))
    out = {r.color: {"balls": 0, "found": 0, "not_ball_sized": 0} for r in ranges}
    for frame, truth in zip(frames, balls, strict=True):
        blobs = det.blobs(frame)
        for b in truth:
            if b.color in out:
                out[b.color]["balls"] += 1
                out[b.color]["found"] += _matches(b, blobs)
        for b in blobs:
            if not _matches(b, truth) and not sizer.ball_sized(b):
                out[b.color]["not_ball_sized"] += 1
    return out


# ------------------------------------------------------------------------------------------- telemetry
def telemetry(ticks: list[dict]) -> dict:
    if len(ticks) < 2:
        return {"frames": len(ticks)}
    seconds = ticks[-1]["t"] - ticks[0]["t"]
    ids, rejected = set(), {}
    for t in ticks:
        ids.update(tr["id"] for tr in t["tracks"] if tr["confirmed"])
        for k, v in t["rejected"].items():
            rejected[k] = rejected.get(k, 0) + v
    gaps = np.diff([t["t"] for t in ticks])
    return {
        "frames": len(ticks), "seconds": round(seconds, 1),
        "fps": round((len(ticks) - 1) / max(seconds, 1e-9), 1),
        "worst_gap_ms": round(1000 * float(gaps.max()), 1),
        "detections_per_frame": round(float(np.mean([len(t["dets"]) for t in ticks])), 2),
        "confirmed_tracks_per_frame": round(float(np.mean(
            [sum(tr["confirmed"] for tr in t["tracks"]) for t in ticks])), 2),
        # Each real ball should become one track. Many more new tracks than balls means tracks keep dying.
        "new_confirmed_tracks_per_minute": round(60 * len(ids) / max(seconds, 1e-9), 1),
        "frames_with_target": round(float(np.mean([t["target"] is not None for t in ticks])), 3),
        "rejected": rejected,
    }


# ---------------------------------------------------------------------------------------------- run
def _load_run(run: Path):
    meta = json.loads((run / "meta.json").read_text())
    intr = CameraIntrinsics(**meta["intrinsics"])
    mount = CameraMount(**meta["mount"])
    game = meta.get("args", {}).get("game", "biobuzz")
    cfg = TrackerConfig.biobuzz() if game == "biobuzz" else TrackerConfig()
    ticks = [json.loads(line) for line in (run / "ticks.jsonl").read_text().splitlines() if line.strip()]
    paths = sorted((run / "frames").glob("*.jpg"))
    return meta, intr, mount, cfg, ticks, paths


def _draw(frame, found, missed, odd, sizer: Sizer) -> np.ndarray:
    img = frame.copy()
    for group, color, label in ((found, (60, 220, 60), ""), (missed, (40, 40, 255), "MISSED "),
                                (odd, (170, 170, 170), "not ball sized ")):
        for b in group:
            cv2.circle(img, (int(b.u), int(b.v)), int(b.radius) + 2, color, 2)
            ratio = sizer.ratio(b)
            text = f"{label}{b.color} " + (f"x{ratio:.2f}" if math.isfinite(ratio) else "above the floor")
            cv2.putText(img, text, (int(b.u - b.radius), int(b.v - b.radius) - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
    return img


def analyze(run: str | Path, current: list[ColorRange] | None = None, max_frames: int = 400,
            review: int = 12, trust_logged_mount: bool = False) -> dict:
    """Analyzes one recorded run. Writes `<run>/autotune/report.json` and review images."""
    run = Path(run)
    meta, intr, logged_mount, cfg, ticks, paths = _load_run(run)
    current = current or biobuzz_ranges()
    if len(paths) > max_frames:
        paths = [paths[i] for i in np.linspace(0, len(paths) - 1, max_frames).astype(int)]
    frames = [f for f in (cv2.imread(str(p)) for p in paths) if f is not None]
    if meta.get("args", {}).get("rotate_180"):
        frames = [cv2.rotate(f, cv2.ROTATE_180) for f in frames]
    report: dict = {"run": str(run), "frames_analyzed": len(frames), "telemetry": telemetry(ticks),
                    "logged_mount": {"pitch_deg": round(math.degrees(logged_mount.pitch_rad), 2),
                                     "roll_deg": round(math.degrees(logged_mount.roll_rad), 2),
                                     "height_m": logged_mount.z}}
    if not frames:
        report["problem"] = "The run has no saved frames."
        return report
    h, w = frames[0].shape[:2]
    strict = ColorBallDetector(DetectorConfig(ranges=current, min_area_frac=MIN_AREA_FRAC))
    loose = ColorBallDetector(DetectorConfig(ranges=LOOSE, min_area_frac=MIN_AREA_FRAC, min_fill=0.6))
    seen = [strict.blobs(f) for f in frames]
    wide = [loose.blobs(f) for f in frames]

    # 1. The mount, from clean round blobs of either detector.
    clean = [b for group in (seen, wide) for blobs in group for b in blobs
             if b.fill >= 0.75 and b.radius >= 6 and _inside(b, w, h)]
    fit = fit_mount(intr, [(b.u, b.v) for b in clean], [b.radius for b in clean],
                    [cfg.ball_radii.get(b.color, cfg.ball_radius) for b in clean]) if clean else None
    mount = logged_mount
    if fit is not None:
        report["mount_fit"] = {**{k: round(v, 3) for k, v in asdict(fit).items()}, "trusted": fit.trusted}
        if fit.trusted:
            mount = CameraMount(x=logged_mount.x, y=logged_mount.y, z=fit.height_m,
                                yaw_rad=logged_mount.yaw_rad, pitch_rad=math.radians(fit.pitch_deg),
                                roll_rad=math.radians(fit.roll_deg))
    sizer = Sizer(intr, mount, cfg)
    # Without a mount it believes, it cannot tell a ball from a yellow table, so it leaves the colors alone.
    mount_known = mount is not logged_mount or trust_logged_mount

    # 2. The balls: round, ball sized blobs of the loose detector, plus ball sized blobs the detector reports.
    rng = np.random.default_rng(0)
    balls, samples, notes = [], {r.color: [] for r in current}, []
    for i, frame in enumerate(frames):
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        truth = [b for b in wide[i] if sizer.ball_sized(b) and b.fill >= 0.7]
        truth += [b for b in seen[i] if sizer.ball_sized(b) and not _matches(b, truth)]
        balls.append(truth)
        for b in truth:
            if b.color in samples and _inside(b, w, h):
                samples[b.color].append(_disc_pixels(hsv, b, rng=rng))
        missed = [b for b in truth if not _matches(b, seen[i])]
        odd = [b for b in seen[i] if not _matches(b, truth)]
        notes.append((len(missed), len(odd), i, [b for b in truth if _matches(b, seen[i])], missed, odd))

    # 3. New color ranges, kept per color only when they do better on these frames.
    before = score(frames, balls, current, sizer)
    proposed, decisions = [], {}
    loose_by = {r.color: r for r in LOOSE}
    for rng_now in current:
        c, n = rng_now.color, len(samples.get(rng_now.color, []))
        if not mount_known or n < MIN_BALLS_FOR_COLOR or c not in loose_by:
            proposed.append(rng_now)
            why = f"only {n} ball sightings, need {MIN_BALLS_FOR_COLOR}" if mount_known else \
                "the camera mount could not be worked out, so balls cannot be told from other things"
            decisions[c] = {"change": False, "why": why}
            continue
        proposed.append(propose_range(c, np.vstack(samples[c]), loose_by[c]))
    after = score(frames, balls, proposed, sizer)
    final = []
    for now, new in zip(current, proposed, strict=True):
        c = now.color
        if c in decisions:
            final.append(now)
            continue
        b, a = before[c], after[c]
        better = a["found"] > b["found"] or (
            a["found"] == b["found"] and a["not_ball_sized"] < b["not_ball_sized"])
        safe = a["not_ball_sized"] <= 1.2 * b["not_ball_sized"] + 0.02 * max(1, a["balls"])
        change = bool(better and safe and new.boxes != now.boxes)
        decisions[c] = {"change": change, "before": b, "after": a, "now": ranges_to_json([now])[c],
                        "proposed": ranges_to_json([new])[c]}
        final.append(new if change else now)
    report["colors"] = decisions
    report["ranges"] = ranges_to_json(final)
    report["mount_to_use"] = {"pitch_deg": round(math.degrees(mount.pitch_rad), 2),
                              "roll_deg": round(math.degrees(mount.roll_rad), 2),
                              "height_m": round(mount.z, 3),
                              "from": "fit" if mount is not logged_mount else "the run's own settings"}

    out = run / "autotune"
    out.mkdir(exist_ok=True)
    for old in out.glob("review_*.jpg"):
        old.unlink()
    worst = sorted(notes, key=lambda n: (-n[0], -n[1]))[: review // 2]
    spread = [notes[i] for i in np.linspace(0, len(notes) - 1, review - len(worst)).astype(int)]
    shown = set()
    for tag, group in (("worst", worst), ("sample", spread)):
        for _, _, i, found, missed, odd in group:
            if i not in shown:
                shown.add(i)
                cv2.imwrite(str(out / f"review_{tag}_{paths[i].stem}.jpg"),
                            _draw(frames[i], found, missed, odd, sizer))
    (out / "report.json").write_text(json.dumps(report, indent=2))
    return report


def apply(report: dict, path: Path = TUNING_FILE) -> dict:
    """Writes the tuning file that autodog_run.py loads: the colors, and the mount if its fit is trusted."""
    tuning = {"from_run": report["run"], "ranges": report["ranges"]}
    old = load_tuning(path)
    if old and "min_peak_v" in old:  # set by hand from labelled frames; autotune does not fit it
        tuning["min_peak_v"] = old["min_peak_v"]
    if report.get("mount_to_use", {}).get("from") == "fit":
        tuning["mount"] = {k: report["mount_to_use"][k] for k in ("pitch_deg", "roll_deg", "height_m")}
    path.write_text(json.dumps(tuning, indent=2))
    return tuning


def load_tuning(path: Path = TUNING_FILE) -> dict | None:
    return json.loads(path.read_text()) if path.exists() else None


def kotlin_lines(report: dict) -> list[str]:
    """The same values under the names the robot code uses (AutoDogVision and AutoDogTuning in Panels)."""
    r, lines = report["ranges"], []
    if "Y" in r:
        (lo, hi), *sat = r["Y"]  # iterate may have added a second, saturated range below the first
        lines.append(f"yellowHMin={lo[0]} yellowHMax={hi[0]} yellowSMin={lo[1]} yellowVMin={lo[2]}"
                     + (f" yellowSatHMin={sat[0][0][0]} yellowSatSMin={sat[0][0][1]}" if sat else ""))
    if "R" in r and len(r["R"]) == 2:
        (lo, hi), (lo2, _) = r["R"]
        lines.append(f"redHLowMax={hi[0]} redHHighMin={lo2[0]} redSMin={lo[1]} redVMin={lo[2]}")
    if "B" in r:
        (lo, hi) = r["B"][0]
        lines.append(f"blueHMin={lo[0]} blueHMax={hi[0]} blueSMin={lo[1]} blueVMin={lo[2]}")
    m = report.get("mount_to_use", {})
    if m.get("from") == "fit":
        lines.append(
            f"camPitchDownDeg={m['pitch_deg']} camRollDeg={m['roll_deg']} camHeightM={m['height_m']}")
    return lines


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("run", help="a run directory, or a directory of runs (the newest is used)")
    ap.add_argument("--apply", action="store_true", help=f"write {TUNING_FILE.name}")
    ap.add_argument("--fresh", action="store_true", help="start from the default colors, not the tuning file")
    ap.add_argument("--trust-mount", action="store_true",
                    help="take the mount the run was recorded with as right when the fit is not trusted")
    args = ap.parse_args(argv)
    run = Path(args.run)
    if not (run / "meta.json").exists():
        runs = sorted(p for p in run.iterdir() if (p / "meta.json").exists())
        if not runs:
            raise SystemExit(f"no run in {run}")
        run = runs[-1]
    tuned = None if args.fresh else load_tuning()
    report = analyze(run, ranges_from_json(tuned["ranges"]) if tuned else None,
                     trust_logged_mount=args.trust_mount)
    print(json.dumps({k: report[k] for k in report if k != "ranges"}, indent=2))
    print("robot (Panels) values:\n  " + "\n  ".join(kotlin_lines(report)))
    print(f"review images: {run / 'autotune'}")
    if args.apply:
        print(f"wrote {TUNING_FILE}: {json.dumps(apply(report))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
