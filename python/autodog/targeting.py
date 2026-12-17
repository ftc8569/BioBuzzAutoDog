"""What to chase: a memory of the balls on the floor, and the choice of one ball or one group of them.

The tracker follows a ball only while the camera sees it, and drops it a few frames after it is hidden. Two
things sit on top of it here, so that the chase does not jump around:

BallMap remembers each confirmed ball under its own id. A ball that drops out of sight for a moment keeps
its place, and when the tracker finds it again under a new track id, it is the same ball again. A ball that
is out of the camera's view is kept for `memory_s`. A ball that should be in view but is not seen for
`gone_s` is forgotten: it was picked up or it rolled away.

Selector picks the aim point for one of six modes: the closest ball, POLLEN or NECTAR, or the closest group
of balls, of POLLEN or of NECTAR. A group far away is chased at its center. Within `group_range` the aim is
the one ball of that group closest to the robot, so that the intake lines up on a ball. Every choice has
hysteresis: the aim changes only when something else is closer by `switch_margin`.

No numpy, and the same order of operations as Targeting.kt in the robot code: tests/data/targeting_golden.txt
is replayed by both.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field

MODES = ("ball", "pollen", "nectar", "group", "pollen_group", "nectar_group")
POLLEN = ("Y",)
NECTAR = ("R", "B")


@dataclass
class TargetingConfig:
    memory_s: float = 4.0  # keep a ball that is outside the camera's view this long
    gone_s: float = 1.5  # forget a ball that should be in view and is not seen for this long
    relink_radius: float = 0.25  # a new track this close to a remembered ball is that ball (m)
    group_link: float = 0.30  # balls with centers closer than this are in one group (m)
    group_min: int = 2  # balls that make a group
    group_range: float = 1.0  # beyond this the aim is the group's center; closer, one ball of it (m)
    group_range_exit: float = 0.15  # back to the center only beyond group_range plus this (m)
    switch_margin: float = 0.25  # change the aim only for something closer by this (m)
    nectar_colors: tuple[str, ...] = NECTAR  # set to ("R",) or ("B",) to chase one alliance's NECTAR
    # Circles (x, y, radius) in the field frame whose balls are never chased: the FLOWERS. See flower_zones.
    keep_out: tuple[tuple[float, float, float], ...] = ()
    # A ball that moves faster than this is not chased until it slows: a ball in the air crosses the floor
    # map at several m/s, a rolling ball does not. 0 turns it off.
    max_chase_speed: float = 0.0

    @classmethod
    def match(cls, field_size: float = 3.6576, avoid_flowers: bool = True, **overrides) -> TargetingConfig:
        """For a real FIELD: FLOWERS left alone, and nothing chased while it flies."""
        zones = flower_zones(field_size) if avoid_flowers else ()
        return cls(**{"keep_out": zones, "max_chase_speed": 2.5, **overrides})


# Where a FLOWER stands, from the FIELD CAD: this far along the wall from the middle of it, and this far in
# from the wall's inner face. The four are the same under a quarter turn of the FIELD, so these hold for
# any field frame that has its origin at a corner and counterclockwise headings.
FLOWER_ALONG, FLOWER_IN = 0.5942, 0.0647
FLOWER_KEEP_OUT = 0.25  # m around a FLOWER's center: the FLOWER is 0.17 m across


def flower_zones(field_size: float = 3.6576,
                 radius: float = FLOWER_KEEP_OUT) -> tuple[tuple[float, float, float], ...]:
    half, a, w = field_size / 2, FLOWER_ALONG, FLOWER_IN
    return ((half - a, field_size - w, radius), (half + a, w, radius),
            (w, half - a, radius), (field_size - w, half + a, radius))


@dataclass
class Ball:
    id: int
    track_id: int | None  # None while the tracker does not have it
    x: float
    y: float
    vx: float
    vy: float
    color: str | None
    seen_t: float

    @property
    def live(self) -> bool:
        return self.track_id is not None


@dataclass
class TrackState:
    """One confirmed track, as the BallMap takes it."""

    id: int
    x: float
    y: float
    vx: float = 0.0
    vy: float = 0.0
    color: str | None = None


@dataclass
class Aim:
    x: float
    y: float
    distance: float
    kind: str  # "ball" or "group"
    ball_id: int  # the ball aimed at, or the group's ball closest to the robot
    count: int  # balls in the group; 1 for a single ball
    color: str | None
    members: list[int] = field(default_factory=list)


def _same_color(a: str | None, b: str | None) -> bool:
    return a is None or b is None or a == b


class BallMap:
    def __init__(self, cfg: TargetingConfig | None = None) -> None:
        self.cfg = cfg or TargetingConfig()
        self.balls: list[Ball] = []
        self._next_id = 1

    def update(self, t: float, tracks: list[TrackState], in_view: Callable[[float, float], bool],
               under_robot: Callable[[float, float], bool] | None = None) -> list[Ball]:
        """Takes the confirmed tracks of one frame at time t. Returns the balls, the oldest first."""
        cfg = self.cfg
        tracks = sorted(tracks, key=lambda tr: tr.id)
        by_track = {b.track_id: b for b in self.balls if b.track_id is not None}
        current = {tr.id for tr in tracks}
        for b in self.balls:  # the tracker dropped these: they stay where they were last seen
            if b.track_id is not None and b.track_id not in current:
                b.track_id, b.vx, b.vy = None, 0.0, 0.0
        for tr in tracks:
            ball = by_track.get(tr.id)
            if ball is None:
                best, best_d = None, cfg.relink_radius
                for b in self.balls:
                    d = math.hypot(b.x - tr.x, b.y - tr.y)
                    if b.track_id is None and _same_color(b.color, tr.color) and d < best_d:
                        best, best_d = b, d
                ball = best
                if ball is None:
                    ball = Ball(self._next_id, tr.id, tr.x, tr.y, tr.vx, tr.vy, tr.color, t)
                    self._next_id += 1
                    self.balls.append(ball)
            ball.track_id, ball.x, ball.y, ball.vx, ball.vy, ball.seen_t = tr.id, tr.x, tr.y, tr.vx, tr.vy, t
            if tr.color is not None:
                ball.color = tr.color
        live = [b for b in self.balls if b.track_id is not None]
        kept = []
        for b in self.balls:
            if b.track_id is None:
                age = t - b.seen_t
                if age > cfg.memory_s or (age > cfg.gone_s and in_view(b.x, b.y)):
                    continue
                if under_robot is not None and under_robot(b.x, b.y):
                    continue
                # A tracked ball has moved onto this spot: it is the same ball.
                if any(_same_color(o.color, b.color) and math.hypot(o.x - b.x, o.y - b.y) < cfg.relink_radius
                       for o in live):
                    continue
            kept.append(b)
        self.balls = kept
        return self.balls


def groups_of(balls: list[Ball], link: float) -> list[list[Ball]]:
    """Single-linkage groups: two balls closer than `link` are in one group. Each group is in ball order."""
    root = list(range(len(balls)))

    def find(i: int) -> int:
        while root[i] != i:
            root[i] = root[root[i]]
            i = root[i]
        return i

    for i in range(len(balls)):
        for j in range(i + 1, len(balls)):
            if math.hypot(balls[i].x - balls[j].x, balls[i].y - balls[j].y) < link:
                a, b = find(i), find(j)
                if a != b:
                    root[max(a, b)] = min(a, b)
    out: dict[int, list[Ball]] = {}
    for i, b in enumerate(balls):
        out.setdefault(find(i), []).append(b)
    return [out[k] for k in sorted(out)]


class Selector:
    def __init__(self, cfg: TargetingConfig | None = None, mode: str = "ball") -> None:
        self.cfg = cfg or TargetingConfig()
        self.mode = mode
        self.ball_id: int | None = None  # the ball aimed at, or the anchor ball of the group aimed at
        self.close = False  # in a group mode: near enough to go for single balls

    def _colors(self) -> tuple[str, ...] | None:
        if self.mode.startswith("pollen"):
            return POLLEN
        if self.mode.startswith("nectar"):
            return self.cfg.nectar_colors
        return None

    def _chaseable(self, b: Ball) -> bool:
        cfg = self.cfg
        if cfg.max_chase_speed > 0 and math.hypot(b.vx, b.vy) > cfg.max_chase_speed:
            return False
        return all(math.hypot(b.x - x, b.y - y) > r for x, y, r in cfg.keep_out)

    def _nearest(self, balls: list[Ball], rx: float, ry: float) -> tuple[Ball, float]:
        """The closest ball, unless the ball aimed at now is within the switch margin of it."""
        best, best_d, cur, cur_d = None, math.inf, None, math.inf
        for b in balls:
            d = math.hypot(b.x - rx, b.y - ry)
            if d < best_d:
                best, best_d = b, d
            if b.id == self.ball_id:
                cur, cur_d = b, d
        if cur is not None and cur_d - best_d <= self.cfg.switch_margin:
            return cur, cur_d
        return best, best_d

    def select(self, balls: list[Ball], rx: float, ry: float) -> Aim | None:
        """The aim point for a robot at (rx, ry), or None when there is nothing of the mode's kind."""
        cfg, colors = self.cfg, self._colors()
        if self.mode not in MODES:
            raise ValueError(f"unknown mode {self.mode!r}")
        pool = [b for b in balls if (colors is None or b.color in colors) and self._chaseable(b)]
        if not pool:
            self.ball_id, self.close = None, False
            return None
        groups = []
        if self.mode.endswith("group"):
            groups = [g for g in groups_of(pool, cfg.group_link) if len(g) >= cfg.group_min]
        if not groups:  # a single-ball mode, or no group anywhere: the closest ball
            ball, d = self._nearest(pool, rx, ry)
            self.ball_id, self.close = ball.id, False
            return Aim(ball.x, ball.y, d, "ball", ball.id, 1, ball.color, [ball.id])

        best, best_d, cur, cur_d = None, math.inf, None, math.inf
        for g in groups:
            cx, cy = sum(b.x for b in g) / len(g), sum(b.y for b in g) / len(g)
            d = math.hypot(cx - rx, cy - ry)
            if d < best_d:
                best, best_d = g, d
            if any(b.id == self.ball_id for b in g):
                cur, cur_d = g, d
        if cur is not None and cur_d - best_d <= cfg.switch_margin:
            best, best_d = cur, cur_d
        else:
            self.ball_id, self.close = None, False  # a new group
        members = [b.id for b in best]
        ball, d = self._nearest(best, rx, ry)
        self.ball_id = ball.id
        self.close = best_d <= cfg.group_range + (cfg.group_range_exit if self.close else 0.0)
        if self.close:
            return Aim(ball.x, ball.y, d, "ball", ball.id, len(best), ball.color, members)
        cx, cy = sum(b.x for b in best) / len(best), sum(b.y for b in best) / len(best)
        same = all(b.color == best[0].color for b in best)
        return Aim(cx, cy, best_d, "group", ball.id, len(best), best[0].color if same else None, members)


def chase_step(tracker, t: float, pose, ball_map: BallMap, selector: Selector, view_margin_px: float = 40.0,
               view_range: float = 2.5) -> tuple[list[Ball], Aim | None, dict]:
    """Runs the map and the selector on a tracker that has just ticked. The dict goes into the tick record."""
    from .gating import point_in_polygon, robot_footprint_polygon

    proj = tracker.projector
    proj.set_pose(*pose)
    intr, r = tracker.intrinsics, tracker.cfg.ball_radius
    footprint = robot_footprint_polygon(tracker.cfg, pose)

    def in_view(x: float, y: float) -> bool:
        if math.hypot(x - pose[0], y - pose[1]) > view_range:
            return False
        u, v = proj.field_to_pixel([[x, y, r]])[0]
        return bool(view_margin_px < u < intr.width - view_margin_px
                    and view_margin_px < v < intr.height - view_margin_px)

    tracks = [TrackState(tr.id, float(tr.position[0]), float(tr.position[1]), float(tr.velocity[0]),
                         float(tr.velocity[1]), tracker.color_of(tr.id)) for tr in tracker.confirmed_tracks()]
    balls = ball_map.update(t, tracks, in_view, lambda x, y: point_in_polygon(x, y, footprint))
    aim = selector.select(balls, pose[0], pose[1])
    return balls, aim, record(balls, aim, selector.mode)


def record(balls: list[Ball], aim: Aim | None, mode: str) -> dict:
    """The targeting part of a tick record."""
    return {
        "mode": mode,
        "balls": [{"id": b.id, "x": round(b.x, 4), "y": round(b.y, 4), "color": b.color, "live": b.live}
                  for b in balls],
        "aim": None if aim is None else {
            "kind": aim.kind, "x": round(aim.x, 4), "y": round(aim.y, 4), "dist": round(aim.distance, 3),
            "ball": aim.ball_id, "count": aim.count, "color": aim.color, "members": aim.members},
    }
