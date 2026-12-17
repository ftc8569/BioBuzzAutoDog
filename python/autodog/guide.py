"""Shows the balls the camera sees and says which way to move to reach the closest one.

For a camera in the hand or on a bench: it needs no camera height or tilt. The direction to a ball comes from
where it is in the image, and the distance from how big it looks (a ball has a known size). That is coarser
than the tracker's floor projection, which needs the mount, but it is right wherever the camera is.

  python autodog_run.py guide           # keys: 1 any ball, 2 pollen, 3 nectar, f flowers, r turn, q quit

Balls stacked in a FLOWER are marked and not chosen. Key f turns that off and on. A ball whose lowest point
is above the horizon is not on the floor for a camera that is level or tilted down (a ball in the HIVE, in
the air). Key h marks those and leaves them out as well; it is off at the start, because a camera that is
tilted up sees far balls on the floor above its horizon too.
  python autodog_run.py guide --save out.mp4  # also record what the window shows
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from .config import CameraIntrinsics
from .render import BGR

TURN_DEADBAND = math.radians(6.0)  # closer to straight ahead than this: drive, do not turn
ARRIVED_M = 0.25
SWITCH_GAIN = 0.85  # another ball takes over only when it is this much closer
SAME_BALL_PX = 1.5  # in radii: a sighting this near the last target is the same ball
SMOOTH = 0.35  # weight of the newest sighting in the shown bearing and distance
HOLD_FRAMES = 12  # stay on the ball this many frames after it drops out or gets crossed out for a moment
WANTS = {"ball": "YRB", "pollen": "Y", "nectar": "RB"}
PANEL_RANGE_M = 2.0
HORIZON_MARGIN = 0.03  # tangent of the angle above the lens axis from which a ball counts as off the floor


@dataclass
class Sighting:
    u: float
    v: float
    radius: float  # px
    color: str | None
    bearing: float  # rad, positive to the left of where the camera points
    distance: float  # m, along the floor from the camera
    stacked: bool = False  # in a FLOWER: has a ball of its color right above or below it
    high: bool = False  # its lowest point is above the horizon of a level camera: not on the floor
    fill: float = 1.0  # how much of its circle the blob fills
    confidence: float = 1.0  # 0 to 1, from Smoother


def sightings(detections, intr: CameraIntrinsics, ball_radii: dict, default_radius: float) -> list[Sighting]:
    """Direction and distance of each detection or blob that has a radius, the closest first."""
    k = np.array([[intr.fx, 0, intr.cx], [0, intr.fy, intr.cy], [0, 0, 1]], float)
    out = []
    for d in detections:
        if d.radius <= 0:
            continue
        # The center, and the lowest point: a ball on the floor touches the floor, which is below the horizon
        # for a camera at any height. The center is not: a camera on the floor looks at a ball's middle.
        (xn, _), (_, y_low) = cv2.undistortPoints(
            np.array([[[d.u, d.v]], [[d.u, d.v + d.radius]]], np.float64), k,
            np.asarray(intr.dist, float)).reshape(-1, 2)
        depth = intr.fx * ball_radii.get(d.color, default_radius) / d.radius
        out.append(Sighting(d.u, d.v, d.radius, d.color, -math.atan(xn), depth * math.hypot(1.0, xn),
                            getattr(d, "stacked", False), y_low < -HORIZON_MARGIN,
                            min(1.0, getattr(d, "fill", 1.0))))
    return sorted(out, key=lambda s: s.distance)


class Smoother:
    """Follows each ball from frame to frame and evens out what one frame says about it.

    The center and above all the radius of a blob move from frame to frame (by up to 15 px for a ball that
    the image edge cuts off), and with them the distance and the drawn circle. A flag such as `stacked` can
    flip for single frames. Each ball here is the running average of its sightings; a flag is what most of
    the recent frames said; a ball is shown once it was seen `BORN` times and until it was missed `GONE`
    times.

    It also gives each ball a confidence from 0 to 1: how sure the picture makes it that this is a ball where
    it is drawn. It is the product of three things, each from 0 to 1: the share of recent frames that showed
    it, how round the blob is, and how steady its size is. It is a score to compare balls by, not a measured
    probability.
    """

    ALPHA = 0.2  # weight of the newest frame
    BORN, GONE = 3, 10
    SEEN_ALPHA = 0.08  # for the share of recent frames that showed the ball: about the last 12 frames
    FULL_FILL = 0.8  # a blob that fills this much of its circle is as round as a ball with holes gets
    WOBBLE_COST = 4.0  # a radius that changes by a quarter from frame to frame leaves no confidence

    def __init__(self) -> None:
        self.balls: list[dict] = []

    def update(self, seen: list[Sighting]) -> list[Sighting]:
        free = list(self.balls)
        for s in seen:
            near = [b for b in free if b["s"].color == s.color
                    and math.hypot(b["s"].u - s.u, b["s"].v - s.v) < 1.2 * max(b["s"].radius, s.radius)]
            if not near:
                self.balls.append({"s": Sighting(**vars(s)), "hits": 1, "missed": 0, "seen": 0.3,
                                   "wobble": 0.0, "fill": s.fill, "stacked": float(s.stacked),
                                   "high": float(s.high)})
                continue
            b = min(near, key=lambda b: math.hypot(b["s"].u - s.u, b["s"].v - s.v))
            free.remove(b)
            m, a = b["s"], self.ALPHA
            b["wobble"] += a * (abs(s.radius - m.radius) / m.radius - b["wobble"])
            b["fill"] += a * (s.fill - b["fill"])
            b["seen"] += self.SEEN_ALPHA * (1.0 - b["seen"])
            for k in ("u", "v", "radius", "bearing", "distance"):
                setattr(m, k, getattr(m, k) + a * (getattr(s, k) - getattr(m, k)))
            for k in ("stacked", "high"):
                b[k] += a * (float(getattr(s, k)) - b[k])
                setattr(m, k, b[k] > 0.5)
            b["hits"], b["missed"] = b["hits"] + 1, 0
        for b in free:
            b["missed"] += 1
            b["seen"] -= self.SEEN_ALPHA * b["seen"]
        # A ball that is not shown yet may miss two frames: one that is seen two frames in three is a ball.
        self.balls = [b for b in self.balls if b["missed"] <= (self.GONE if b["hits"] >= self.BORN else 2)]
        for b in self.balls:
            round_enough = min(1.0, b["fill"] / self.FULL_FILL)
            b["s"].confidence = b["seen"] * round_enough * max(0.0, 1.0 - self.WOBBLE_COST * b["wobble"])
        return sorted((b["s"] for b in self.balls if b["hits"] >= self.BORN), key=lambda s: s.distance)


class Chooser:
    """Picks the closest wanted ball and stays on it, so the instruction does not flip between two balls."""

    def __init__(self, want: str = "ball") -> None:
        self.want = want
        self.avoid_flowers = True
        # Off unless asked for (key h): the rule needs a camera that is level or tilted down. Tilted up by
        # 15 degrees, as on 2026-12-17 with the camera propped on the floor, it crossed out far POLLEN that
        # was on the floor.
        self.floor_only = False
        self.last: Sighting | None = None
        self.bearing = self.distance = 0.0
        self.held = 0  # frames in a row that the ball was kept without a usable sighting of it
        self.turning = False  # the text says TURN: it goes back to FORWARD only well inside the deadband
        self.shown: tuple[float, float] | None = None  # the bearing and distance in the text

    def ignored(self, s: Sighting) -> bool:
        return (s.stacked and self.avoid_flowers) or (s.high and self.floor_only)

    def pick(self, seen: list[Sighting]) -> Sighting | None:
        wanted = [s for s in seen if (s.color or "Y") in WANTS[self.want]]
        seen = [s for s in wanted if not self.ignored(s)]
        last = self.last
        if last is not None and self.held < HOLD_FRAMES and not any(
                math.hypot(s.u - last.u, s.v - last.v) < SAME_BALL_PX * last.radius for s in seen):
            # The ball it was on is missing from this frame, or crossed out in it. One frame does not say
            # much: a blob flickers. Stay on it for a few frames before taking another or giving up.
            self.held += 1
            again = [s for s in wanted if math.hypot(s.u - last.u, s.v - last.v) < SAME_BALL_PX * last.radius]
            if again:
                self.last = min(again, key=lambda s: math.hypot(s.u - last.u, s.v - last.v))
            return self.last
        self.held = 0
        if not seen:
            self.last = None
            return None
        best = seen[0]
        same = None if last is None else min(seen, key=lambda s: math.hypot(s.u - last.u, s.v - last.v))
        if same is not None and math.hypot(same.u - last.u, same.v - last.v) < SAME_BALL_PX * last.radius:
            if best is not same and best.distance > SWITCH_GAIN * same.distance:
                best = same
            if best is same:  # the same ball as before: smooth what is shown
                self.bearing += SMOOTH * (best.bearing - self.bearing)
                self.distance += SMOOTH * (best.distance - self.distance)
                self.last = best
                return best
        self.last, self.bearing, self.distance = best, best.bearing, best.distance
        return best


def steady_instruction(chooser: Chooser, target: Sighting | None) -> str:
    """The instruction for the chooser's ball, written so that it can be read.

    The numbers change only when the value has moved by more than 2 degrees or 4 cm, and TURN gives way to
    FORWARD only at two thirds of the angle where FORWARD gives way to TURN.
    """
    if target is None:
        chooser.shown, chooser.turning = None, False
        return instruction(None)
    b, d = chooser.shown or (chooser.bearing, chooser.distance)
    if abs(math.degrees(chooser.bearing - b)) > 2.0:
        b = chooser.bearing
    if abs(chooser.distance - d) > 0.04:
        d = chooser.distance
    chooser.shown = (b, d)
    chooser.turning = abs(b) > TURN_DEADBAND * (0.67 if chooser.turning else 1.0)
    if d <= ARRIVED_M and abs(b) <= 2 * TURN_DEADBAND:
        return "AT THE BALL"
    if chooser.turning:
        return f"TURN {'LEFT' if b > 0 else 'RIGHT'} {abs(math.degrees(b)):.0f} deg"
    return f"FORWARD {round(d / 0.05) * 0.05:.2f} m"


def instruction(bearing: float | None, distance: float = 0.0) -> str:
    if bearing is None:
        return "NO BALL IN VIEW"
    if distance <= ARRIVED_M and abs(bearing) <= 2 * TURN_DEADBAND:
        return "AT THE BALL"
    if abs(bearing) > TURN_DEADBAND:
        return f"TURN {'LEFT' if bearing > 0 else 'RIGHT'} {abs(math.degrees(bearing)):.0f} deg"
    return f"FORWARD {distance:.2f} m"


def draw(frame: np.ndarray, seen: list[Sighting], target: Sighting | None, chooser: Chooser,
         height: int = 540, stacks=()) -> np.ndarray:
    """The camera image with the balls marked, next to a view from above with the way to go.

    `stacks` are the detector's upright blobs (x, y, w, h, color): balls on top of each other in a FLOWER.
    """
    cam = frame.copy()
    for x, y, w, h, color in stacks if chooser.avoid_flowers else ():
        if color != "Y":  # only POLLEN stands stacked in a FLOWER; red and blue upright blobs are HIVE frame
            continue
        cv2.rectangle(cam, (x - 3, y - 3), (x + w + 3, y + h + 3), (150, 150, 150), 2, cv2.LINE_AA)
        cv2.line(cam, (x, y), (x + w, y + h), (150, 150, 150), 2, cv2.LINE_AA)
        cv2.line(cam, (x + w, y), (x, y + h), (150, 150, 150), 2, cv2.LINE_AA)
    for s in seen:
        color = BGR.get(s.color, BGR[None])
        if chooser.ignored(s):  # crossed out: in a FLOWER or off the floor, not chased
            c, k = (int(s.u), int(s.v)), int(0.7 * s.radius) + 2
            cv2.circle(cam, c, int(s.radius) + 3, (150, 150, 150), 2, cv2.LINE_AA)
            cv2.line(cam, (c[0] - k, c[1] - k), (c[0] + k, c[1] + k), (150, 150, 150), 2, cv2.LINE_AA)
            cv2.line(cam, (c[0] - k, c[1] + k), (c[0] + k, c[1] - k), (150, 150, 150), 2, cv2.LINE_AA)
            continue
        cv2.circle(cam, (int(s.u), int(s.v)), int(s.radius) + 3, color, 2, cv2.LINE_AA)
        label = f"{round(s.distance / 0.05) * 0.05:.2f} m  {round(s.confidence * 20) * 5:.0f}%"
        cv2.putText(cam, label, (int(s.u - s.radius), int(s.v - s.radius) - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    text = steady_instruction(chooser, target)
    if target is not None:
        c = (int(target.u), int(target.v))
        cv2.circle(cam, c, int(target.radius) + 9, (0, 215, 255), 4, cv2.LINE_AA)
        start = (cam.shape[1] // 2, cam.shape[0] - 10)
        cv2.arrowedLine(cam, start, c, (0, 215, 255), 4, cv2.LINE_AA, 0, 0.06)
    cv2.rectangle(cam, (0, 0), (cam.shape[1], 64), (0, 0, 0), -1)
    cv2.putText(cam, text, (16, 46), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 215, 255), 3, cv2.LINE_AA)
    note = f"chasing: {chooser.want}" + (", not flowers" if chooser.avoid_flowers else ", flowers too") \
        + (", floor only" if chooser.floor_only else "")
    cv2.putText(cam, note, (cam.shape[1] - 560, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2,
                cv2.LINE_AA)
    scale = height / cam.shape[0]
    cam = cv2.resize(cam, (int(cam.shape[1] * scale), height))
    return np.hstack([_top_view(seen, target, chooser, height), cam])


def _top_view(seen: list[Sighting], target: Sighting | None, chooser: Chooser, size: int) -> np.ndarray:
    """From above: the camera at the bottom looking up the image, rings every half meter."""
    img = np.full((size, size, 3), 30, np.uint8)
    origin, ppm = (size // 2, size - 40), (size - 80) / PANEL_RANGE_M

    def px(bearing: float, dist: float) -> tuple[int, int]:
        dist = min(dist, PANEL_RANGE_M * 1.05)
        d = ppm * dist
        return int(origin[0] - d * math.sin(bearing)), int(origin[1] - d * math.cos(bearing))

    for ring in (0.5, 1.0, 1.5, 2.0):
        axes = (int(ppm * ring), int(ppm * ring))
        cv2.ellipse(img, origin, axes, 0, 180, 360, (70, 70, 70), 1, cv2.LINE_AA)
        cv2.putText(img, f"{ring:g} m", (origin[0] + 4, int(origin[1] - ppm * ring) - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (120, 120, 120), 1, cv2.LINE_AA)
    cv2.line(img, origin, px(0.0, PANEL_RANGE_M), (70, 70, 70), 1, cv2.LINE_AA)
    for s in seen:
        if chooser.ignored(s):
            cv2.circle(img, px(s.bearing, s.distance), 7, (150, 150, 150), 1, cv2.LINE_AA)
            continue
        cv2.circle(img, px(s.bearing, s.distance), 9, BGR.get(s.color, BGR[None]), -1, cv2.LINE_AA)
    if target is not None:
        tip = px(chooser.bearing, chooser.distance)
        cv2.arrowedLine(img, origin, tip, (0, 215, 255), 3, cv2.LINE_AA, 0, 0.08)
        cv2.circle(img, tip, 14, (0, 215, 255), 2, cv2.LINE_AA)
        b, d = chooser.shown or (chooser.bearing, chooser.distance)
        side = "left" if b > 0 else "right"
        sure = f", {round(target.confidence * 20) * 5:.0f}% sure"
        cv2.putText(img, f"{abs(math.degrees(b)):.0f} deg {side}, {round(d / 0.05) * 0.05:.2f} m" + sure,
                    (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.drawMarker(img, origin, (255, 255, 255), cv2.MARKER_TRIANGLE_UP, 22, 2, cv2.LINE_AA)
    cv2.putText(img, "camera", (origin[0] - 30, size - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1,
                cv2.LINE_AA)
    return img
