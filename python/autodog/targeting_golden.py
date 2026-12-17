"""Writes a replay of the BallMap and the Selector, which Targeting.kt in the robot code must reproduce.

  python -m autodog.targeting_golden tests/data/targeting_golden.txt

Each frame is one line `F t rx ry theta mode n`, then n lines `K track_id x y vx vy color`, then the
expected balls `B id:track_id:x:y:color ...` and the expected aim `A kind x y distance ball_id count color
members` (or `A none`). Copy the file to TeamCode/src/test/resources/autodog/ in the robot repository.
"""

from __future__ import annotations

import math
import random
import sys

from .targeting import MODES, BallMap, Selector, TargetingConfig, TrackState


def in_view(rx: float, ry: float, th: float, x: float, y: float) -> bool:
    """The camera of the replay: a wedge ahead of the robot, out to 2.5 m."""
    f = (x - rx) * math.cos(th) + (y - ry) * math.sin(th)
    side = -(x - rx) * math.sin(th) + (y - ry) * math.cos(th)
    return f > 0.1 and abs(side) < 1.2 * f and math.hypot(f, side) < 2.5


def under_robot(rx: float, ry: float, x: float, y: float) -> bool:
    return math.hypot(x - rx, y - ry) < 0.2


def lines(frames: int = 720, seed: int = 5) -> list[str]:
    rng = random.Random(seed)
    world = []  # x, y, color
    for cx, cy, n, color in ((1.2, 2.6, 4, "Y"), (2.6, 1.0, 3, "R"), (2.9, 2.9, 5, None), (0.8, 0.9, 2, "B")):
        for _ in range(n):
            x, y = cx + rng.uniform(-0.18, 0.18), cy + rng.uniform(-0.18, 0.18)
            world.append([x, y, color or rng.choice("YRB")])
    for _ in range(6):
        world.append([rng.uniform(0.3, 3.3), rng.uniform(0.3, 3.3), rng.choice("YRB")])
    track_of: dict[int, int] = {}
    unseen: dict[int, int] = {}
    next_track = 1
    balls, selector = BallMap(TargetingConfig()), Selector(TargetingConfig())
    out = []
    rx, ry, th = 0.5, 0.5, 0.6
    for n in range(frames):
        t = round(n / 30.0, 6)
        selector.mode = MODES[(n // 90) % len(MODES)]
        # The robot wanders: it turns steadily and drives forward, and bounces off the walls.
        th = round(th + 0.035 * math.sin(n / 40.0) + 0.02, 6)
        rx = round(min(3.3, max(0.3, rx + 0.02 * math.cos(th))), 6)
        ry = round(min(3.3, max(0.3, ry + 0.02 * math.sin(th))), 6)
        world = [w for w in world if not under_robot(rx, ry, w[0], w[1])]
        tracks = []
        for i, (x, y, color) in enumerate(world):
            key = id(world[i])
            if in_view(rx, ry, th, x, y) and rng.random() < 0.85:
                if key not in track_of:
                    track_of[key] = next_track
                    next_track += 1
                unseen[key] = 0
                tracks.append(TrackState(track_of[key], round(x + rng.uniform(-0.01, 0.01), 6),
                                         round(y + rng.uniform(-0.01, 0.01), 6), 0.0, 0.0,
                                         color if rng.random() < 0.95 else None))
            elif key in track_of:
                unseen[key] += 1
                if unseen[key] > 3:  # the tracker drops it; it comes back under a new id
                    del track_of[key]
        out.append(f"F {t:.6f} {rx:.6f} {ry:.6f} {th:.6f} {selector.mode} {len(tracks)}")
        for tr in tracks:
            out.append(f"K {tr.id} {tr.x:.6f} {tr.y:.6f} {tr.vx:.6f} {tr.vy:.6f} {tr.color or '-'}")
        pose = (rx, ry, th)
        seen = balls.update(t, tracks, lambda x, y, p=pose: in_view(*p, x, y),
                            lambda x, y, p=pose: under_robot(p[0], p[1], x, y))
        out.append("B " + " ".join(
            f"{b.id}:{b.track_id or 0}:{b.x:.6f}:{b.y:.6f}:{b.color or '-'}" for b in seen))
        aim = selector.select(seen, rx, ry)
        out.append("A none" if aim is None else
                   f"A {aim.kind} {aim.x:.6f} {aim.y:.6f} {aim.distance:.6f} {aim.ball_id} {aim.count} "
                   f"{aim.color or '-'} {','.join(map(str, aim.members))}")
    return out


if __name__ == "__main__":
    with open(sys.argv[1], "w") as fh:
        fh.write("\n".join(lines()) + "\n")
