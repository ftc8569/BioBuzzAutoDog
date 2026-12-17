"""Reads a recorded run and says where the chase goes wrong.

  python -m autodog.review runs/<run>      # or a directory of runs: the newest is used

It works on a laptop run (`autodog_run.py live --log runs`) and on a run from the robot
(`autodog_run.py watch`). It prints the numbers and a list of moments worth looking at, each with the saved
camera frame closest to it, and writes `<run>/review/map.png`: the path of the robot, every ball position
it had on its map, and where the aim changed.

What it checks:
  jumpy aim       how often the aim changes to another ball, and how far the aim point jumps while it stays
                  on one ball
  ball memory     how many new balls appear per minute against how many are on the map (a high ratio means
                  balls are lost and found again instead of remembered)
  closest ball    in the single-ball modes, whether the aim is the closest ball of that kind
  getting there   while the robot is told to drive at a ball, whether the distance to it shrinks, and
                  whether the turn command flips back and forth
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from .targeting import NECTAR, POLLEN, TargetingConfig


def _load(run: Path) -> tuple[dict, list[dict], list[int]]:
    meta = json.loads((run / "meta.json").read_text()) if (run / "meta.json").exists() else {}
    ticks = [json.loads(line) for line in (run / "ticks.jsonl").read_text().splitlines() if line.strip()]
    frames = sorted(int(p.stem) for p in (run / "frames").glob("*.jpg"))
    return meta, ticks, frames


def _frame_near(frames: list[int], n: int) -> str | None:
    if not frames:
        return None
    return f"frames/{min(frames, key=lambda f: abs(f - n)):06d}.jpg"


def _pct(values, qs=(50, 90, 99)) -> list[float]:
    return [round(float(v), 3) for v in np.percentile(values, qs)] if len(values) else []


def review(run: str | Path, cfg: TargetingConfig | None = None) -> dict:
    run, cfg = Path(run), cfg or TargetingConfig()
    meta, ticks, frames = _load(run)
    out: dict = {"run": str(run), "ticks": len(ticks), "saved_frames": len(frames)}
    if len(ticks) < 10:
        out["problem"] = "The run has fewer than 10 ticks."
        return out
    t0, seconds = ticks[0]["t"], ticks[-1]["t"] - ticks[0]["t"]
    minutes = max(seconds, 1e-9) / 60
    gaps = np.diff([t["t"] for t in ticks])
    out["seconds"] = round(seconds, 1)
    out["frame_rate"] = {"fps": round(len(gaps) / max(seconds, 1e-9), 1),
                         "gap_ms_50_90_99": _pct(1000 * gaps),
                         "gaps_over_150_ms": int((gaps > 0.15).sum())}
    lat = [t["latency_ms"] for t in ticks if "latency_ms" in t]
    if lat:
        out["camera_latency_ms_50_90_99"] = _pct(lat)
    out["detections_per_frame"] = round(float(np.mean([len(t["dets"]) for t in ticks])), 2)
    rejected: dict[str, int] = {}
    for t in ticks:
        for k, v in t.get("rejected", {}).items():
            rejected[k] = rejected.get(k, 0) + v
    out["rejected_detections"] = rejected
    moments: list[dict] = []

    def moment(t: dict, what: str) -> None:
        moments.append({"t": round(t["t"] - t0, 2), "n": t["n"], "what": what,
                        "frame": _frame_near(frames, t["n"])})

    has_map = any("balls" in t for t in ticks)
    if not has_map:
        out["problem"] = "The run has no ball map (it was recorded before the map existed)."
        return out

    # -- ball memory
    ids, counts, remembered = set(), [], []
    for t in ticks:
        balls = t.get("balls", [])
        ids.update(b["id"] for b in balls)
        counts.append(len(balls))
        remembered.append(sum(not b["live"] for b in balls))
    mean_count = float(np.mean(counts))
    out["ball_memory"] = {
        "balls_on_map_mean": round(mean_count, 1),
        "of_them_remembered_mean": round(float(np.mean(remembered)), 1),
        "new_balls_per_minute": round(len(ids) / minutes, 1),
        # 1 means every ball was found once. 10 means each ball was lost and found again ten times a minute.
        "new_per_minute_per_ball": round(len(ids) / minutes / max(mean_count, 1e-9), 1),
    }

    # -- jumpy aim
    with_aim = [t for t in ticks if t.get("aim")]
    out["aim"] = {"share_of_time_with_an_aim": round(len(with_aim) / len(ticks), 3)}
    switches, steps = 0, []
    for a, b in zip(ticks, ticks[1:], strict=False):
        aa, ab = a.get("aim"), b.get("aim")
        if not aa or not ab or a.get("mode") != b.get("mode"):
            continue
        if aa["ball"] != ab["ball"] or aa["kind"] != ab["kind"]:
            switches += 1
            if len(moments) < 400:
                moment(b, f"aim changed: {aa['kind']} #{aa['ball']} at {aa['dist']:.2f} m -> "
                          f"{ab['kind']} #{ab['ball']} at {ab['dist']:.2f} m")
        else:
            steps.append(math.hypot(ab["x"] - aa["x"], ab["y"] - aa["y"]))
    out["aim"]["changes_per_minute"] = round(switches / minutes, 1)
    out["aim"]["step_while_on_one_ball_m_50_90_99"] = _pct(steps)
    out["aim"]["jumps_over_10_cm"] = int(sum(s > 0.10 for s in steps))

    # -- closest ball
    wrong = checked = 0
    for t in ticks:
        aim, pose, mode = t.get("aim"), t.get("pose"), t.get("mode", "")
        if not aim or not pose or mode.endswith("group") or aim["kind"] != "ball":
            continue
        colors = POLLEN if mode == "pollen" else NECTAR if mode == "nectar" else None
        pool = [b for b in t["balls"] if colors is None or b["color"] in colors]
        if not pool:
            continue
        checked += 1
        nearest = min(math.hypot(b["x"] - pose[0], b["y"] - pose[1]) for b in pool)
        if aim["dist"] - nearest > cfg.switch_margin + 0.05:
            wrong += 1
            if wrong <= 20:
                moment(t, f"aim #{aim['ball']} is {aim['dist']:.2f} m away, a ball is {nearest:.2f} m away")
    out["closest_ball"] = {"ticks_checked": checked, "aim_was_not_the_closest": wrong}

    # -- getting there (needs the drive command, so a run from the robot)
    driven = [t for t in ticks
              if t.get("cmd") and t.get("drive") == "CHASE" and t.get("aim") and t.get("pose")]
    if driven:
        stuck = flips = windows = 0
        i = 0
        while i < len(driven):
            j = i
            while j + 1 < len(driven) and driven[j + 1]["t"] - driven[i]["t"] < 1.0 \
                    and driven[j + 1]["aim"]["ball"] == driven[i]["aim"]["ball"] \
                    and driven[j + 1]["t"] - driven[j]["t"] < 0.2:
                j += 1
            win = driven[i:j + 1]
            if win[-1]["t"] - win[0]["t"] >= 0.8:
                windows += 1
                forward = float(np.mean([w["cmd"][0] for w in win]))
                closed = win[0]["aim"]["dist"] - win[-1]["aim"]["dist"]
                turns = [w["cmd"][2] for w in win if abs(w["cmd"][2]) > 0.05]
                sign_flips = sum(1 for a, b in zip(turns, turns[1:], strict=False) if a * b < 0)
                if forward > 0.15 and closed < 0.05:
                    stuck += 1
                    moment(win[0], f"drove forward at {forward:.2f} for 1 s and got {closed:+.2f} m closer "
                                   f"to #{win[0]['aim']['ball']} ({win[0]['aim']['dist']:.2f} m away)")
                if sign_flips >= 4:
                    flips += 1
                    moment(win[0], f"turn command changed direction {sign_flips} times in 1 s "
                                   f"(aim {win[0]['aim']['dist']:.2f} m away)")
            i = j + 1
        out["getting_there"] = {"one_second_windows": windows, "not_getting_closer": stuck,
                                "turn_oscillating": flips,
                                "share_of_run_chasing": round(len(driven) / len(ticks), 3)}
    else:
        out["getting_there"] = "no drive commands in this run (a laptop run, or the robot never chased)"

    out["moments"] = moments[:60]
    out["moments_total"] = len(moments)
    _draw(run, meta, ticks)
    (run / "review").mkdir(exist_ok=True)
    (run / "review" / "report.json").write_text(json.dumps(out, indent=2))
    return out


def _draw(run: Path, meta: dict, ticks: list[dict]) -> None:
    import cv2

    from .render import BGR, MapView

    view = MapView(px_per_m=260.0)
    img = view.draw({"mode": ticks[-1].get("mode", "?"), "balls": [], "aim": None})
    seen = set()
    for t in ticks:  # every place a ball was on the map, drawn once per 2 cm cell
        for b in t.get("balls", []):
            key = (b["id"], round(b["x"] / 0.02), round(b["y"] / 0.02))
            if key not in seen:
                seen.add(key)
                cv2.circle(img, view.px(b["x"], b["y"]), 2, BGR.get(b.get("color"), BGR[None]), -1)
    path = [t["pose"] for t in ticks if t.get("pose")]
    for a, b in zip(path, path[1:], strict=False):
        cv2.line(img, view.px(a[0], a[1]), view.px(b[0], b[1]), (255, 255, 0), 1, cv2.LINE_AA)
    for a, b in zip(ticks, ticks[1:], strict=False):
        aa, ab = a.get("aim"), b.get("aim")
        if aa and ab and aa["ball"] != ab["ball"] and b.get("pose"):
            cv2.line(img, view.px(b["pose"][0], b["pose"][1]), view.px(ab["x"], ab["y"]), (0, 215, 255), 1)
    (run / "review").mkdir(exist_ok=True)
    cv2.imwrite(str(run / "review" / "map.png"), img)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("run", help="a run directory, or a directory of runs (the newest is used)")
    args = ap.parse_args(argv)
    run = Path(args.run)
    if not (run / "ticks.jsonl").exists():
        runs = sorted(p for p in run.iterdir() if (p / "ticks.jsonl").exists())
        if not runs:
            raise SystemExit(f"no run in {run}")
        run = runs[-1]
    print(json.dumps(review(run), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
