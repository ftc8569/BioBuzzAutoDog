"""Tunes the detector against every saved camera feed at once, so a fix for one room cannot break another.

autotune needs the camera mount to tell a ball from a yellow table, and no real run so far gave it a mount it
trusts. This works without the mount. Each saved run in `runs/` is a test case:

- A run with a `truth.json` says where its balls are. `label` writes that file for a recording where neither
  the camera nor the balls move: it keeps the round blobs of a loose detector that stay in one place, and
  saves `iterate/labels.jpg` to check by eye before the file is trusted.
- A run without one is held to what the accepted tuning (`autodog_tuned.json`) finds in it today. Those
  detections were reviewed when that tuning was accepted, so a new tuning has to keep them and add nothing.

`tune` widens one threshold at a time for the colors that miss labelled balls, and keeps a step only when it
finds more of them, loses nothing in any run and adds no pickups in any run. Besides the thresholds of the
color's range it can add a second range for yellow and blue: hues below the first one, at high saturation
only. A ball in strong light reads more orange and far more saturated than one in dim light, and wood of
the same hue is not that saturated.

A new pickup in an unlabelled run is not always wrong: it can be a ball the accepted tuning missed. `tune`
saves close-ups of them in `new_pickups.jpg`. When they are balls, run it again with `--allow 0.03` to let
that share of a run's detections be new.

  python -m autodog.iterate record --seconds 20     # save a feed from the camera into runs/
  python -m autodog.iterate label runs/<run>        # still camera, still balls: write truth.json
  python -m autodog.iterate score                   # the accepted tuning on every saved run
  python -m autodog.iterate tune                    # search, report, review images in runs/_iterate/<time>/
  python -m autodog.iterate tune --allow 0.03       # after checking new_pickups.jpg by eye
  python -m autodog.iterate tune --apply            # and write autodog_tuned.json
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .autotune import LOOSE, MIN_AREA_FRAC, TUNING_FILE, load_tuning, ranges_from_json, ranges_to_json
from .detect import Blob, ColorBallDetector, ColorRange, DetectorConfig, biobuzz_ranges

FRAMES_PER_RUN = 40
# A labelled ball counts as found when the blob sits on it and has about its size. A blob that covers only
# part of the ball fails this, which is what a color range that is slightly off produces.
CENTER_TOL, SIZE_TOL = 0.35, (0.7, 1.35)
KEEP_SHARE = 0.98  # of the accepted tuning's detections in an unlabelled run
HUE_STEP, SV_STEP, PEAK_STEP = 1, 10, 10
SAT_BOX_START = 200  # saturation minimum of the second range when it is first added
ENOUGH_COVERAGE = 0.85  # of the ball's pixels in range; with every labelled ball found, the search stops here
# How far a threshold may go: the loose ranges of autotune, and no bright-side check at all.
LIMITS = {r.color: r for r in LOOSE}


# ---------------------------------------------------------------------------------------------- tuning
@dataclass
class Tuning:
    """What `autodog_tuned.json` holds for the detector."""

    ranges: list[ColorRange]
    min_peak_v: dict[str, int] = field(default_factory=dict)
    clump_colors: str = "Y"

    @classmethod
    def load(cls, path: Path = TUNING_FILE) -> Tuning:
        data = load_tuning(path)
        if not data:
            return cls(biobuzz_ranges())
        return cls(ranges_from_json(data["ranges"]), dict(data.get("min_peak_v", {})),
                   data.get("clump_colors", "Y"))

    def detector(self) -> ColorBallDetector:
        return ColorBallDetector(DetectorConfig(ranges=self.ranges, min_area_frac=MIN_AREA_FRAC,
                                                min_peak_v=self.min_peak_v, clump_colors=self.clump_colors))

    def to_json(self) -> dict:
        return {"ranges": ranges_to_json(self.ranges), "min_peak_v": self.min_peak_v,
                "clump_colors": self.clump_colors}

    def range(self, color: str) -> ColorRange:
        return next(r for r in self.ranges if r.color == color)


# A threshold of a color: how to read it, how to write it, which way loosens it and how far it may go.
def _knobs(color: str) -> dict:
    lim = LIMITS[color].boxes
    s_lo, v_lo = lim[0][0][1], lim[0][0][2]

    def box(i, end, ch):
        return (lambda t: t.range(color).boxes[i][end][ch]), (lambda t, x: _set(t, color, i, end, ch, x))

    def every_lo(ch, boxes):  # a minimum shared by several boxes of the color
        def put(t, x):
            for i in range(len(t.range(color).boxes)) if boxes is None else boxes:
                _set(t, color, i, 0, ch, x)
        return (lambda t: t.range(color).boxes[0][0][ch]), put

    main = None if color == "R" else [0]  # red's two boxes are one range around H = 0
    knobs = {"s_min": (*every_lo(1, main), -SV_STEP, s_lo), "v_min": (*every_lo(2, None), -SV_STEP, v_lo),
             "peak_v": ((lambda t: t.min_peak_v.get(color, 0)),
                        (lambda t, x: t.min_peak_v.__setitem__(color, x)), -PEAK_STEP, 0)}
    if color == "R":
        knobs["h_low_max"] = (*box(0, 1, 0), HUE_STEP, lim[0][1][0])
        knobs["h_high_min"] = (*box(1, 0, 0), -HUE_STEP, lim[1][0][0])
        return knobs
    knobs["h_max"] = (*box(0, 1, 0), HUE_STEP, lim[0][1][0])

    def put_h_min(t, x):  # the second range, if there is one, ends where the first begins
        _set(t, color, 0, 0, 0, x)
        if len(t.range(color).boxes) > 1:
            _set(t, color, 1, 1, 0, x - 1)

    def put_sat_h(t, x):
        r = t.range(color)
        if len(r.boxes) == 1:
            (h, _, v), _ = r.boxes[0]
            r.boxes.append(((x, max(SAT_BOX_START, r.boxes[0][0][1]), v), (h - 1, 255, 255)))
        else:
            _set(t, color, 1, 0, 0, x)

    def has_sat(t):
        return len(t.range(color).boxes) > 1

    knobs["h_min"] = (box(0, 0, 0)[0], put_h_min, -HUE_STEP, lim[0][0][0])
    knobs["sat_h_min"] = ((lambda t: t.range(color).boxes[1 if has_sat(t) else 0][0][0]), put_sat_h,
                          -HUE_STEP, lim[0][0][0])
    knobs["sat_s_min"] = ((lambda t: t.range(color).boxes[1][0][1] if has_sat(t) else SAT_BOX_START),
                          (lambda t, x: _set(t, color, 1, 0, 1, x) if has_sat(t) else None), -SV_STEP, s_lo)
    return knobs


def _set(t: Tuning, color: str, i: int, end: int, ch: int, x: int) -> None:
    r = t.range(color)
    b = [list(r.boxes[i][0]), list(r.boxes[i][1])]
    b[end][ch] = int(x)
    r.boxes[i] = (tuple(b[0]), tuple(b[1]))


# ------------------------------------------------------------------------------------------------ runs
@dataclass
class Case:
    """One saved run as a test: frames, and what should be found in each."""

    run: Path
    stems: list[str]
    frames: list[np.ndarray]
    wanted: list[list[Blob]]
    labelled: bool


def find_runs(root: Path) -> list[Path]:
    if (root / "meta.json").exists():
        return [root]
    return sorted(p for p in root.iterdir() if (p / "meta.json").exists() and (p / "frames").is_dir())


def load_frames(run: Path, n: int = FRAMES_PER_RUN) -> tuple[list[str], list[np.ndarray]]:
    paths = sorted((run / "frames").glob("*.jpg"))
    if len(paths) > n:
        paths = [paths[i] for i in np.linspace(0, len(paths) - 1, n).astype(int)]
    rotate = json.loads((run / "meta.json").read_text()).get("args", {}).get("rotate_180")
    stems, frames = [], []
    for p in paths:
        f = cv2.imread(str(p))
        if f is not None:
            stems.append(p.stem)
            frames.append(cv2.rotate(f, cv2.ROTATE_180) if rotate else f)
    return stems, frames


def _truth(run: Path) -> list[Blob] | None:
    path = run / "truth.json"
    if not path.exists():
        return None
    return [Blob(b["u"], b["v"], b["r"], b["color"], 1.0, math.pi * b["r"] ** 2, False)
            for b in json.loads(path.read_text())["balls"]]


def load_cases(runs: list[Path], accepted: Tuning, n: int = FRAMES_PER_RUN) -> list[Case]:
    det, cases = accepted.detector(), []
    for run in runs:
        stems, frames = load_frames(run, n)
        if not frames:
            continue
        truth = _truth(run)
        wanted = [list(truth) for _ in frames] if truth is not None else [det.blobs(f) for f in frames]
        cases.append(Case(run, stems, frames, wanted, truth is not None))
    return cases


# ----------------------------------------------------------------------------------------------- label
def label(run: Path, min_share: float = 0.6, n: int = FRAMES_PER_RUN) -> dict:
    """Writes `truth.json` for a recording where the camera and the balls stay still."""
    stems, frames = load_frames(run, n)
    loose = ColorBallDetector(DetectorConfig(ranges=LOOSE, min_area_frac=MIN_AREA_FRAC, min_fill=0.6))
    clusters: list[list[Blob]] = []
    for f in frames:
        for b in loose.blobs(f):
            if b.clump or b.fill < 0.7 or b.radius < 6:
                continue
            for c in clusters:
                if c[0].color == b.color and math.hypot(c[0].u - b.u, c[0].v - b.v) < 0.5 * c[0].radius:
                    c.append(b)
                    break
            else:
                clusters.append([b])
    balls = [{"color": c[0].color, "u": round(float(np.median([b.u for b in c])), 1),
              "v": round(float(np.median([b.v for b in c])), 1),
              "r": round(float(np.median([b.radius for b in c])), 1),
              "seen_in": round(len(c) / len(frames), 2)}
             for c in clusters if len(c) >= min_share * len(frames)]
    truth = {"how": "round blobs of the loose detector that stayed in one place; checked by eye in "
                    "iterate/labels.jpg", "frames": len(frames), "balls": balls}
    (run / "truth.json").write_text(json.dumps(truth, indent=2))
    out = run / "iterate"
    out.mkdir(exist_ok=True)
    img = frames[len(frames) // 2].copy()
    for b in balls:
        cv2.circle(img, (int(b["u"]), int(b["v"])), int(b["r"]), (60, 220, 60), 2)
        cv2.putText(img, f"{b['color']} r={b['r']:.0f} {b['seen_in']:.0%}",
                    (int(b["u"] - b["r"]), int(b["v"] - b["r"]) - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (60, 220, 60), 2, cv2.LINE_AA)
    cv2.imwrite(str(out / "labels.jpg"), img)
    return truth


# ----------------------------------------------------------------------------------------------- score
def _on(b: Blob, want: Blob, strict: bool) -> bool:
    d = math.hypot(b.u - want.u, b.v - want.v)
    if b.color != want.color:
        return False
    if not strict:
        return d < max(b.radius, want.radius)
    return d < CENTER_TOL * want.radius and SIZE_TOL[0] <= b.radius / want.radius <= SIZE_TOL[1]


def score_case(det: ColorBallDetector, case: Case) -> dict:
    """Per color: how many wanted blobs there are, how many were found, and how many blobs are on nothing."""
    out: dict[str, dict] = {}
    extra_at = []
    for i, (frame, wanted) in enumerate(zip(case.frames, case.wanted, strict=True)):
        blobs = det.blobs(frame)
        for w in wanted:
            c = out.setdefault(w.color, {"wanted": 0, "found": 0, "extra": 0})
            c["wanted"] += 1
            c["found"] += any(_on(b, w, case.labelled) for b in blobs)
        for b in blobs:
            # A blob on part of a labelled ball is a poor detection of it, not a pickup of something else.
            if not any(_on(b, w, False) for w in wanted):
                out.setdefault(b.color, {"wanted": 0, "found": 0, "extra": 0})["extra"] += 1
                extra_at.append((i, b))
    return {"colors": out, "extra_at": extra_at}


def score(tuning: Tuning, cases: list[Case]) -> list[dict]:
    det = tuning.detector()
    return [score_case(det, c) for c in cases]


def _total(scores: list[dict], cases: list[Case], color: str, key: str, labelled: bool | None = None) -> int:
    return sum(s["colors"].get(color, {}).get(key, 0) for s, c in zip(scores, cases, strict=True)
               if labelled is None or c.labelled == labelled)


def _allowed(new: list[dict], old: list[dict], cases: list[Case], color: str,
             allow: float = 0.0) -> str | None:
    """Why a tuning may not replace the accepted one, or None.

    `allow` is the share of an unlabelled run's detections that may be new or lost. It is for new pickups that
    were looked at and are balls: a ball found for the first time is new, and one that joins a pile is lost.
    """
    for s, o, c in zip(new, old, cases, strict=True):
        a, b = s["colors"].get(color, {}), o["colors"].get(color, {})
        slack = 0 if c.labelled else math.floor(allow * b.get("found", 0))
        if a.get("extra", 0) > b.get("extra", 0) + slack:
            return f"{a.get('extra', 0) - b.get('extra', 0)} new pickups in {c.run.name}"
        floor = b.get("found", 0) if c.labelled else math.ceil(KEEP_SHARE * b.get("found", 0)) - slack
        if a.get("found", 0) < floor:
            return f"loses {b.get('found', 0) - a.get('found', 0)} of {b.get('found', 0)} in {c.run.name}"
    return None


def _coverage(tuning: Tuning, cases: list[Case], color: str) -> float:
    """Share of the pixels of the labelled balls of a color that its range takes in. Breaks ties."""
    rng, got, n = tuning.range(color), 0, 0
    for case in cases:
        if not case.labelled:
            continue
        for frame, wanted in list(zip(case.frames, case.wanted, strict=True))[::8]:
            hsv = None
            for w in wanted:
                if w.color != color:
                    continue
                hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV) if hsv is None else hsv
                disc = np.zeros(frame.shape[:2], np.uint8)
                cv2.circle(disc, (int(w.u), int(w.v)), max(1, int(0.8 * w.radius)), 255, -1)
                mask = np.zeros(frame.shape[:2], np.uint8)
                for lo, hi in rng.boxes:
                    mask |= cv2.inRange(hsv, np.array(lo, np.uint8), np.array(hi, np.uint8))
                got += int(np.count_nonzero(mask[disc > 0]))
                n += int(np.count_nonzero(disc))
    return got / n if n else 0.0


# ---------------------------------------------------------------------------------------------- search
def tune(accepted: Tuning, cases: list[Case], allow: float = 0.0, log=print) -> tuple[Tuning, dict]:
    """Loosens thresholds one step at a time while that finds more labelled balls and breaks nothing."""
    base = score(accepted, cases)
    best, best_scores, report = copy.deepcopy(accepted), base, {}
    for color in [r.color for r in accepted.ranges]:
        wanted = _total(base, cases, color, "wanted", True)
        found = _total(base, cases, color, "found", True)
        entry = report.setdefault(color, {"labelled": wanted, "found_before": found, "steps": []})
        if color not in LIMITS or wanted == 0 or found >= wanted:
            entry["why"] = "no labelled ball of this color" if wanted == 0 else "every labelled ball is found"
            entry["found_after"] = found
            continue
        value = (found, _coverage(best, cases, color))
        blocked: dict[str, str] = {}
        while True:
            tries = []
            for name, (get, put, step, limit) in _knobs(color).items():
                now = get(best)
                nxt = max(limit, now + step) if step < 0 else min(limit, now + step)
                if nxt == now or name in blocked:
                    continue
                cand = copy.deepcopy(best)
                put(cand, nxt)
                scores = score(cand, cases)
                why = _allowed(scores, base, cases, color, allow)
                if why:
                    blocked[name] = f"{name} {now} -> {nxt}: {why}"
                    continue
                tries.append(((_total(scores, cases, color, "found", True), _coverage(cand, cases, color)),
                              name, now, nxt, cand, scores))
            tries = [t for t in tries if t[0] > value]
            if not tries:
                break
            value, name, now, nxt, best, best_scores = max(tries, key=lambda t: t[0])
            entry["steps"].append({"knob": name, "from": now, "to": nxt, "found": value[0],
                                   "ball_pixels_in_range": round(value[1], 3)})
            log(f"  {color} {name} {now} -> {nxt}: finds {value[0]} of {wanted}, "
                f"{value[1]:.0%} of the ball pixels in range")
            blocked = {k: v for k, v in blocked.items() if k == name}  # another knob may be safe now
            if value[0] >= wanted and value[1] >= ENOUGH_COVERAGE:
                break
        entry["found_after"] = value[0]
        entry["stopped_by"] = sorted(blocked.values())
    report["runs"] = [
        {"run": c.run.name, "labelled": c.labelled, "frames": len(c.frames),
         "before": b["colors"], "after": a["colors"]}
        for c, b, a in zip(cases, base, best_scores, strict=True)]
    report["allow"] = allow
    report["changed"] = best.to_json() != accepted.to_json()
    report["tuning"] = best.to_json()
    return best, report


# ---------------------------------------------------------------------------------------------- review
def _draw(case: Case, i: int, det: ColorBallDetector, title: str) -> np.ndarray:
    img = case.frames[i].copy()
    for w in case.wanted[i]:
        cv2.circle(img, (int(w.u), int(w.v)), int(w.radius) + 4, (255, 255, 255), 1)
    for b in det.blobs(case.frames[i]):
        on = [w for w in case.wanted[i] if _on(b, w, False)]
        good = any(_on(b, w, case.labelled) for w in on)
        color = (60, 220, 60) if good else (0, 200, 255) if on else (40, 40, 255)
        cv2.circle(img, (int(b.u), int(b.v)), int(b.radius), color, 2)
        cv2.putText(img, b.color if good else f"{b.color} partial" if on else f"{b.color} NEW",
                    (int(b.u - b.radius), int(b.v - b.radius) - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    cv2.putText(img, title, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    return img


def write_review(out: Path, cases: list[Case], accepted: Tuning, tuned: Tuning, per_run: int = 2) -> None:
    """Before and after, side by side, for a few frames of every run. White rings are what was wanted."""
    out.mkdir(parents=True, exist_ok=True)
    before, after = accepted.detector(), tuned.detector()
    for case in cases:
        for i in np.linspace(0, len(case.frames) - 1, per_run).astype(int):
            pair = np.hstack([_draw(case, i, before, f"{case.run.name} before"),
                              _draw(case, i, after, "after")])
            cv2.imwrite(str(out / f"{case.run.name}_{case.stems[i]}.jpg"),
                        cv2.resize(pair, None, fx=0.6, fy=0.6, interpolation=cv2.INTER_AREA))


def write_new_pickups(out: Path, cases: list[Case], accepted: Tuning, tuned: Tuning, most: int = 48) -> int:
    """Close-ups of what the new tuning picks up and the accepted one did not want. Returns how many."""
    before, crops = accepted.detector(), []
    for case, s in zip(cases, score(tuned, cases), strict=True):
        for i, b in s["extra_at"]:
            if any(_on(b, o, False) for o in before.blobs(case.frames[i])):
                continue  # the accepted tuning picks it up as well
            img = case.frames[i].copy()
            for w in case.wanted[i]:
                cv2.circle(img, (int(w.u), int(w.v)), int(w.radius), (60, 220, 60), 1)
            cv2.circle(img, (int(b.u), int(b.v)), int(b.radius) + 2, (0, 0, 255), 1)
            h, w_ = img.shape[:2]
            u, v = int(np.clip(b.u, 80, w_ - 80)), int(np.clip(b.v, 60, h - 60))
            crops.append(cv2.resize(img[v - 60:v + 60, u - 80:u + 80], (320, 240)))
    n = len(crops)
    if crops:
        crops = [crops[i] for i in np.linspace(0, n - 1, min(n, most)).astype(int)]
        crops += [np.zeros_like(crops[0])] * (-len(crops) % 6)
        out.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out / "new_pickups.jpg"), np.vstack([np.hstack(crops[i:i + 6])
                                                             for i in range(0, len(crops), 6)]))
    return n


def robot_lines(t: Tuning) -> list[str]:
    """The same values under the names the robot code uses (AutoDogVision in Panels)."""
    lines = []
    for color, name in (("Y", "yellow"), ("B", "blue")):
        boxes = t.range(color).boxes
        (lo, hi) = boxes[0]
        line = f"{name}HMin={lo[0]} {name}HMax={hi[0]} {name}SMin={lo[1]} {name}VMin={lo[2]}"
        if len(boxes) > 1:
            line += f" {name}SatHMin={boxes[1][0][0]} {name}SatSMin={boxes[1][0][1]}"
        lines.append(line + f" {name}PeakV={t.min_peak_v.get(color, 0)}")
    (lo, hi), (lo2, _) = t.range("R").boxes
    lines.insert(1, f"redHLowMax={hi[0]} redHHighMin={lo2[0]} redSMin={lo[1]} redVMin={lo[2]} "
                    f"redPeakV={t.min_peak_v.get('R', 0)}")
    return lines


def apply(tuned: Tuning, note: str, path: Path = TUNING_FILE) -> dict:
    old = load_tuning(path) or {}
    data = {"from_run": note, **tuned.to_json()}
    if "mount" in old:
        data["mount"] = old["mount"]
    path.write_text(json.dumps(data, indent=2))
    return data


def _table(cases: list[Case], scores: list[dict]) -> str:
    rows = []
    for c, s in zip(cases, scores, strict=True):
        cells = [f"{k} {v['found']}/{v['wanted']}" + (f" +{v['extra']}" if v["extra"] else "")
                 for k, v in sorted(s["colors"].items())]
        rows.append(f"  {c.run.name:<20} {'labelled' if c.labelled else 'held to accepted':<17} "
                    f"{len(c.frames):>3} frames  " + ("  ".join(cells) or "nothing wanted, nothing found"))
    return "\n".join(rows)


# ------------------------------------------------------------------------------------------------- cli
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    rec = sub.add_parser("record", help="save a camera feed into runs/")
    rec.add_argument("--seconds", type=float, default=20.0)
    rec.add_argument("--camera", default="0")
    rec.add_argument("--runs", default="runs")
    lab = sub.add_parser("label", help="write truth.json for a still recording")
    lab.add_argument("run")
    for name in ("score", "tune"):
        p = sub.add_parser(name)
        p.add_argument("runs", nargs="?", default="runs")
        p.add_argument("--frames", type=int, default=FRAMES_PER_RUN, help="frames used per run")
    sub.choices["tune"].add_argument("--apply", action="store_true", help=f"write {TUNING_FILE.name}")
    sub.choices["tune"].add_argument("--allow", type=float, default=0.0,
                                     help="share of an unlabelled run's detections that may be new or lost")
    args = ap.parse_args(argv)

    if args.cmd == "record":
        script = Path(__file__).resolve().parent.parent / "autodog_run.py"
        return subprocess.call([sys.executable, str(script), "live", "--source", args.camera,
                                "--no-field-gate", "--log", args.runs, "--log-every", "5", "--headless",
                                "--seconds", str(args.seconds)])
    if args.cmd == "label":
        truth = label(Path(args.run))
        print(json.dumps(truth, indent=2))
        print(f"check {Path(args.run) / 'iterate' / 'labels.jpg'}; delete truth.json if it is wrong")
        return 0

    accepted = Tuning.load()
    cases = load_cases(find_runs(Path(args.runs)), accepted, args.frames)
    if not cases:
        raise SystemExit(f"no run with frames in {args.runs}")
    if args.cmd == "score":
        print(_table(cases, score(accepted, cases)))
        return 0
    tuned, report = tune(accepted, cases, args.allow)
    out = Path(args.runs) / "_iterate" / time.strftime("%Y%m%d-%H%M%S")
    write_review(out, cases, accepted, tuned)
    new = write_new_pickups(out, cases, accepted, tuned)
    (out / "report.json").write_text(json.dumps(report, indent=2))
    print("before:\n" + _table(cases, score(accepted, cases)))
    print("after:\n" + _table(cases, score(tuned, cases)))
    for color in [r.color for r in accepted.ranges]:
        e = report[color]
        print(f"{color}: {e['found_before']} -> {e['found_after']} of {e['labelled']} labelled sightings"
              + (f" ({e['why']})" if "why" in e else ""))
        for why in e.get("stopped_by", []):
            print(f"    not taken: {why}")
    print("robot (Panels) values:\n  " + "\n  ".join(robot_lines(tuned)))
    print(f"review images and report: {out}"
          + (f"; {new} new pickups to check in new_pickups.jpg" if new else ""))
    if args.apply and report["changed"]:
        labelled = ", ".join(c.run.name for c in cases if c.labelled)
        apply(tuned, f"autodog.iterate over {len(cases)} saved runs; labelled: {labelled}")
        print(f"wrote {TUNING_FILE}")
    elif args.apply:
        print("nothing changed, tuning file left alone")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
