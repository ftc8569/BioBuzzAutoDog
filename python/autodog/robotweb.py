"""Talks to the robot's "Auto Dog Diagnostics" web page: pulls frames to tune on, pushes thresholds back.

The OpMode serves http://<robot>:8570 (AutoDogWeb.kt in the robot code). With the laptop on the robot's
Wi-Fi, a tuning session is:

  python -m autodog.robotweb show                     # the robot's thresholds next to the laptop's
  python -m autodog.robotweb pull --frames 80         # save a run into runs/, as the detector saw it
  python -m autodog.iterate label runs/<run>          # still robot, still balls: write truth.json, check it
  python -m autodog.iterate tune --apply              # tune against every saved run, write autodog_tuned.json
  python -m autodog.robotweb push                     # send autodog_tuned.json to the robot, live

`push` changes the running OpMode only. The values are gone when the OpMode stops: to keep them, put them
into the defaults of AutoDogVision in the robot code (`show` prints them under those names).

The standard library only, so it runs wherever Python does.
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from .autotune import TUNING_FILE

DEFAULT_RC, DEFAULT_PORT = "192.168.43.1", 8570


class RobotError(RuntimeError):
    """The robot refused a request or did not answer."""


def fetch(base: str, path: str, data: dict | None = None, timeout: float = 4.0) -> tuple[bytes, dict]:
    """GET `path`, or POST `data` to it as a form. Returns the body and the headers."""
    body = urllib.parse.urlencode(data).encode() if data is not None else None
    try:
        with urllib.request.urlopen(urllib.request.Request(base + path, data=body), timeout=timeout) as res:
            return res.read(), dict(res.headers)
    except urllib.error.HTTPError as e:
        text = e.read().decode(errors="replace")
        try:
            text = json.loads(text).get("error", text)
        except ValueError:
            pass
        raise RobotError(f"the robot answered {e.code} to {path}: {text}") from e
    except OSError as e:
        raise RobotError(
            f"no answer from {base}{path} ({e}). Is the laptop on the robot's Wi-Fi, and is the "
            "'Auto Dog Diagnostics' OpMode initialized?") from e


def robot_params(base: str) -> dict:
    return json.loads(fetch(base, "/params.json")[0])


# ------------------------------------------------------------------------------------------------ pull
def pull(base: str, runs: str | Path = "runs", frames: int = 80, every: float = 0.1,
         patience: float = 20.0, log=print) -> Path:
    """Saves `frames` different camera frames and the ticks that go with them as a run directory.

    `every` is the pause between requests; the robot encodes a few frames per second
    (AutoDogTuning.webFps), and a frame that was already saved is not saved twice. Gives up after
    `patience` seconds without a new one.
    """
    state = json.loads(fetch(base, "/state.json")[0])
    meta = state.get("meta")
    if not meta:
        raise RobotError("the OpMode has not published its camera settings yet; try again in a second")
    run = Path(runs) / (time.strftime("%Y%m%d-%H%M%S") + "-robotweb")
    (run / "frames").mkdir(parents=True)
    meta = {**meta, "source": "robot-web", "pulled_from": base, "params": state.get("params", {}),
            "field": state.get("field"), "flowers": state.get("flowers")}
    (run / "meta.json").write_text(json.dumps(meta, indent=2))
    saved, ticks, last_new = set(), set(), time.monotonic()
    with (run / "ticks.jsonl").open("w") as out:
        while len(saved) < frames:
            if time.monotonic() - last_new > patience:
                if not saved:
                    raise RobotError(
                        f"no camera frame from the robot in {patience:.0f} s: {state.get('camera')}")
                log(f"no new frame for {patience:.0f} s: stopping at {len(saved)} of {frames}")
                break
            try:
                jpeg, headers = fetch(base, "/frame.jpg")
            except RobotError:
                jpeg = None  # 503: no frame yet
            if jpeg is not None:
                n = int(headers.get("X-Frame-N", len(saved)))
                if n not in saved:
                    saved.add(n)
                    last_new = time.monotonic()
                    (run / "frames" / f"{n:06d}.jpg").write_bytes(jpeg)
            state = json.loads(fetch(base, "/state.json")[0])
            tick = state.get("tick")
            if tick and tick["n"] not in ticks:
                ticks.add(tick["n"])
                out.write(json.dumps(tick) + "\n")
            time.sleep(every)
    log(f"saved {len(saved)} frames and {len(ticks)} ticks to {run}")
    return run


# ------------------------------------------------------------------------------------------------ push
def robot_values(tuning) -> dict:
    """An `iterate.Tuning` under the names of AutoDogVision in the robot code."""
    out: dict = {}
    (lo, hi), *sat = tuning.range("Y").boxes
    out.update(yellowHMin=lo[0], yellowHMax=hi[0], yellowSMin=lo[1], yellowVMin=lo[2])
    if sat:  # the second, saturated range below the first
        out.update(yellowSatHMin=sat[0][0][0], yellowSatSMin=sat[0][0][1])
    else:  # yellowSatHMin == yellowHMin turns it off on the robot
        out.update(yellowSatHMin=lo[0])
    (lo, hi), (lo2, _) = tuning.range("R").boxes
    out.update(redHLowMax=hi[0], redHHighMin=lo2[0], redSMin=lo[1], redVMin=lo[2])
    (lo, hi), *_ = tuning.range("B").boxes
    out.update(blueHMin=lo[0], blueHMax=hi[0], blueSMin=lo[1], blueVMin=lo[2])
    for color, name in (("Y", "yellow"), ("R", "red"), ("B", "blue")):
        out[f"{name}PeakVMin"] = int(tuning.min_peak_v.get(color, 0))
    out["clumpColors"] = tuning.clump_colors
    return {k: (v if isinstance(v, str) else int(v)) for k, v in out.items()}


def _load_tuning(path: Path):
    from .iterate import Tuning  # here, so that pull and show do not need OpenCV

    if not path.exists():
        raise RobotError(f"{path} does not exist: run `python -m autodog.iterate tune --apply` first")
    return Tuning.load(path)


def differences(robot: dict, wanted: dict) -> list[tuple[str, object, object]]:
    """(name, robot's value, laptop's value) for every threshold that differs or that the robot lacks."""
    return [(k, robot.get(k), v) for k, v in wanted.items() if robot.get(k) != v]


def push(base: str, tuning_path: Path = TUNING_FILE, log=print) -> dict:
    """Sends the laptop's tuned thresholds to the running OpMode. Returns the robot's thresholds after it."""
    wanted = robot_values(_load_tuning(tuning_path))
    before = robot_params(base)
    missing = [k for k in wanted if k not in before]
    if missing:
        raise RobotError(f"the robot code has no threshold named {', '.join(missing)}: it is older than this "
                         "laptop code. Nothing was sent.")
    changes = differences(before, wanted)
    if not changes:
        log("the robot already has these thresholds")
        return before
    after = json.loads(fetch(base, "/set", {k: _text(v) for k, _, v in changes})[0])
    for name, old, new in changes:
        log(f"  {name}: {old} -> {after.get(name)}" + ("" if after.get(name) == new else f"  (wanted {new})"))
    log(f"sent {len(changes)} thresholds. They last until the OpMode stops.")
    return after


def _text(v) -> str:
    return str(v).lower() if isinstance(v, bool) else str(v)


def show(base: str, tuning_path: Path = TUNING_FILE, log=print) -> list[tuple[str, object, object]]:
    robot = robot_params(base)
    wanted = robot_values(_load_tuning(tuning_path)) if tuning_path.exists() else {}
    log(f"{'threshold':<20}{'robot':>10}{'laptop':>10}")
    for name in sorted(robot, key=lambda k: (k not in wanted, k)):
        mine = wanted.get(name, "")
        mark = "  <- differs" if name in wanted and robot[name] != mine else ""
        log(f"{name:<20}{_text(robot[name]):>10}{_text(mine):>10}{mark}")
    changes = differences(robot, wanted)
    log(f"{len(changes)} of the {len(wanted)} thresholds that the laptop tunes differ"
        + (": `push` sends them" if changes else ""))
    return changes


# ------------------------------------------------------------------------------------------------- cli
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--rc", default=DEFAULT_RC, help="robot controller IP")
    ap.add_argument("--port", type=int, default=DEFAULT_PORT)
    sub = ap.add_subparsers(dest="cmd", required=True)
    pl = sub.add_parser("pull", help="save camera frames from the robot as a run")
    pl.add_argument("--frames", type=int, default=80)
    pl.add_argument("--every", type=float, default=0.1, help="seconds between requests")
    pl.add_argument("--runs", default="runs")
    for name, text in (("push", "send autodog_tuned.json to the robot"),
                       ("show", "the robot's thresholds next to the laptop's")):
        p = sub.add_parser(name, help=text)
        p.add_argument("--tuning", default=str(TUNING_FILE))
    # Also after the command, where one looks for them: `pull --rc 10.0.0.5`.
    for p in sub.choices.values():
        p.add_argument("--rc", default=argparse.SUPPRESS, help=argparse.SUPPRESS)
        p.add_argument("--port", type=int, default=argparse.SUPPRESS, help=argparse.SUPPRESS)
    args = ap.parse_args(argv)
    base = f"http://{args.rc}:{args.port}"
    try:
        if args.cmd == "pull":
            run = pull(base, args.runs, args.frames, args.every)
            print(f"next: python -m autodog.iterate label {run}   (if nothing moved), then: iterate tune")
        elif args.cmd == "push":
            push(base, Path(args.tuning))
        else:
            show(base, Path(args.tuning))
    except RobotError as e:
        raise SystemExit(str(e)) from e
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
