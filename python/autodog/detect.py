"""Color-blob ball detector for BIOBUZZ (2026-2027).

POLLEN is yellow, NECTAR is red or blue. Colors are reported as one ASCII
char, which is what the wire format carries: 'Y', 'R', 'B'.

The HSV ranges are starting points, not tuned values. Tune them on frames
from the actual Limelight under the field lights: run autodog_run.py with
--log, then `python -m autodog.detect <logdir>/frames/*.jpg` prints what each
range picks up and writes the masks next to the images.

Field tape and walls are also red and blue, so blobs must be round:
fill ratio against the minimum enclosing circle rejects long strips.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import cv2
import numpy as np

from .tracker import Detection


@dataclass
class ColorRange:
    color: str
    # One or more (lower, upper) HSV boxes, OpenCV scale (H 0-180).
    boxes: list[tuple[tuple[int, int, int], tuple[int, int, int]]]


def biobuzz_ranges() -> list[ColorRange]:
    return [
        ColorRange("Y", [((18, 100, 90), (38, 255, 255))]),
        # red wraps around H = 0
        ColorRange("R", [((0, 120, 70), (8, 255, 255)), ((170, 120, 70), (180, 255, 255))]),
        ColorRange("B", [((100, 120, 50), (125, 255, 255))]),
    ]


@dataclass
class DetectorConfig:
    ranges: list[ColorRange] = field(default_factory=biobuzz_ranges)
    # Blob area limits as a fraction of the image area (resolution independent).
    min_area_frac: float = 0.0004  # ~120 px at 640x480
    max_area_frac: float = 0.25
    # Blob area / enclosing circle area. A full disc is 1, a strip of tape ~0.1.
    min_fill: float = 0.55
    # A round blob that touches the image edge gets the circle of its visible outline, not the enclosing
    # circle of what is left of it. See _uncut.
    fit_cut_balls: bool = True
    # Balls in a FLOWER stand on top of each other. Balls on the floor never look like that: one behind
    # another is only a few pixels higher in the image of a low camera, not a whole ball higher. A blob
    # with a ball of its color and size right above or below it is marked `stacked`, and the detector
    # does not hand it to the tracker. False keeps them.
    drop_stacked: bool = True
    open_px: int = 3  # morphological opening kernel; 0 disables
    # Per color: the brightest part of a blob (the 90th percentile of V over its pixels) must reach this.
    # A ball has a lit side even when half of it is in shadow; wood, floor tiles and dark cloth of the same
    # hue do not. Empty turns the check off.
    min_peak_v: dict[str, int] = field(default_factory=dict)
    # Balls that touch merge into one blob that is not round. For these colors such a blob is kept as one
    # detection at its center (a clump), if it is big, solid and not a long strip. The chase drives to the
    # pile, and close up the balls come apart in the image. "" turns it off.
    clump_colors: str = ""
    clump_min_area_frac: float = 150.0 / (1280 * 720)
    clump_min_solidity: float = 0.75  # blob area / area of its convex hull
    clump_max_aspect: float = 3.0  # long side / short side of the tightest box around it


@dataclass
class Blob:
    u: float
    v: float
    radius: float
    color: str
    fill: float
    area: float
    clump: bool = False  # several touching balls seen as one blob
    stacked: bool = False  # has a ball of its color right above or below it: in a FLOWER, not on the floor


CUT_EDGE_PX = 2  # a blob this close to the image edge may be cut off by it
CUT_MAX_GROWTH = 3.0  # the fitted circle is at most this many times the enclosing circle
CUT_MAX_RMS = 0.08  # of the radius: how far the outline may be from the fitted circle


# Radius of the other ball over this one's. Balls in a stack are the same distance away, so the same size.
# Balls in a row on the floor, seen from above, also line up in the image, but the farther one is smaller:
# 0.77 in the run of 2026-12-17 where a floor ball under the FLOWER's foot was taken for part of the stack.
STACK_SIZE = (0.85, 1.18)
STACK_ASIDE = 0.7  # in radii: how far to the side the other ball's center may be
STACK_APART = (1.3, 2.9)  # in radii: how far above or below. Touching balls are 2 apart.


STACK_TALL = 1.6  # a blob that is not round and this many times taller than wide is a stack of balls
STACK_STRIP_SIZE = (0.8, 1.25)  # radius of a ball over half the width of the stack it sits under or on
STACK_STRIP_GAP = (-0.6, 2.0)  # in radii: from the end of the stack to the ball's center


STACK_COLUMN_WIDTH = 0.8  # in radii to each side of the ball's center
STACK_COLUMN_BANDS = ((1.2, 3.0), (3.0, 5.0))  # in radii above the center: the next ball up, the one after
STACK_COLUMN_SHARE = 0.4  # of each band that has the ball's color


def column_above(mask: np.ndarray, u: float, v: float, r: float) -> bool:
    """True if the ball's color fills a column two balls tall right above it: it is the foot of a stack.

    The balls of a FLOWER are often hidden in part by its ribs, so that they are neither round blobs nor one
    tall blob, and the ball at the foot looks like a ball on the floor. But their color is still there above
    it. Of 1220 POLLEN on the floor in the runs of 2026-12-02, 0.4% have that; of the balls at the foot of the
    FLOWER in the run of 2026-12-17, 64%.
    """
    h, w = mask.shape[:2]
    x0, x1 = int(max(0, u - STACK_COLUMN_WIDTH * r)), int(min(w, u + STACK_COLUMN_WIDTH * r))
    for lo, hi in STACK_COLUMN_BANDS:
        y0, y1 = int(max(0, v - hi * r)), int(max(0, v - lo * r))
        if y1 - y0 < 3 or x1 - x0 < 3 or np.count_nonzero(mask[y0:y1, x0:x1]) < STACK_COLUMN_SHARE * (
                y1 - y0) * (x1 - x0):
            return False
    return True


def mark_stacked(blobs: list[Blob], stacks=()) -> None:
    """Sets `stacked` on every blob that has a ball of its color and size right above or below it.

    `stacks` are upright blobs (x, y, w, h, color): the upper balls of a FLOWER often merge into one tall
    blob, which is not a detection. The ball right under or on top of one is part of that stack.
    """
    for a in blobs:
        for x, y, w, h, color in stacks:
            half = w / 2.0
            if a.clump or a.color != color:
                continue
            if not STACK_STRIP_SIZE[0] <= a.radius / half <= STACK_STRIP_SIZE[1]:
                continue
            gap = max(a.v - (y + h), y - a.v)  # past the lower end, or past the upper end
            if abs(a.u - (x + half)) <= STACK_ASIDE * max(a.radius, half) \
                    and STACK_STRIP_GAP[0] * a.radius <= gap <= STACK_STRIP_GAP[1] * a.radius:
                a.stacked = True
    for a in blobs:
        for b in blobs:
            if a is b or a.color != b.color or a.clump or b.clump:
                continue
            r = max(a.radius, b.radius)
            if (STACK_SIZE[0] <= b.radius / a.radius <= STACK_SIZE[1] and abs(a.u - b.u) <= STACK_ASIDE * r
                    and STACK_APART[0] * r <= abs(a.v - b.v) <= STACK_APART[1] * r):
                a.stacked = True
                break


def _uncut(cnt: np.ndarray, w: int, h: int, r: float) -> tuple[float, float, float] | None:
    """The circle of a ball that the image edge cuts off, from the part of its outline that is in view.

    The enclosing circle of a cut ball is centered on what is left of it: 60% cut off puts the center half
    a radius out and halves the radius. A circle through the outline points away from the edge gives the
    whole ball back, with a center that may lie outside the image. Returns None when the blob does not
    touch the edge or the outline does not make a believable circle; `r` is the enclosing circle's radius.
    """
    x, y, bw, bh = cv2.boundingRect(cnt)
    if x > CUT_EDGE_PX and y > CUT_EDGE_PX and x + bw < w - CUT_EDGE_PX and y + bh < h - CUT_EDGE_PX:
        return None
    pts = cnt.reshape(-1, 2).astype(np.float64)
    m = CUT_EDGE_PX + 1
    pts = pts[(pts[:, 0] > m) & (pts[:, 1] > m) & (pts[:, 0] < w - 1 - m) & (pts[:, 1] < h - 1 - m)]
    fit = None
    for _ in range(2):  # the second pass leaves out dents: a hole of the ball on its outline, a shadow
        if len(pts) < 8:
            return None
        # (x - a)^2 + (y - b)^2 = c^2 is linear in a, b and c^2 - a^2 - b^2
        lhs = np.column_stack([2 * pts, np.ones(len(pts))])
        (a, b, k), *_ = np.linalg.lstsq(lhs, (pts ** 2).sum(axis=1), rcond=None)
        c2 = k + a * a + b * b
        if c2 <= 0:
            return None
        c = math.sqrt(c2)
        off = np.abs(np.hypot(pts[:, 0] - a, pts[:, 1] - b) - c)
        fit = (float(a), float(b), c, float(np.sqrt(np.mean(off ** 2))))
        pts = pts[off <= max(1.0, 2.0 * np.median(off))]
    a, b, c, rms = fit
    if not 0.9 * r <= c <= CUT_MAX_GROWTH * r or rms > CUT_MAX_RMS * c:
        return None
    return a, b, c


def _area_in_view(u: float, v: float, r: float, w: int, h: int) -> float:
    """Pixels of the disc that are inside the image."""
    x0, y0 = max(0, int(u - r) - 1), max(0, int(v - r) - 1)
    x1, y1 = min(w, int(u + r) + 2), min(h, int(v + r) + 2)
    if x1 <= x0 or y1 <= y0:
        return 0.0
    yy, xx = np.mgrid[y0:y1, x0:x1]
    return float(np.count_nonzero((xx - u) ** 2 + (yy - v) ** 2 <= r * r))


class ColorBallDetector:
    def __init__(self, cfg: DetectorConfig | None = None) -> None:
        self.cfg = cfg or DetectorConfig()
        self.stacks: list[tuple[int, int, int, int, str]] = []

    def masks(self, frame: np.ndarray, hsv: np.ndarray | None = None) -> dict[str, np.ndarray]:
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV) if hsv is None else hsv
        out = {}
        k = self.cfg.open_px
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)) if k > 0 else None
        for rng in self.cfg.ranges:
            mask = np.zeros(frame.shape[:2], np.uint8)
            for lo, hi in rng.boxes:
                mask |= cv2.inRange(hsv, np.array(lo, np.uint8), np.array(hi, np.uint8))
            if kernel is not None:
                mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
            out[rng.color] = mask
        return out

    def blobs(self, frame: np.ndarray) -> list[Blob]:
        h, w = frame.shape[:2]
        area_img = float(h * w)
        lo, hi = self.cfg.min_area_frac * area_img, self.cfg.max_area_frac * area_img
        found = []
        self.stacks = []  # (x, y, w, h, color) of the upright blobs of this frame: stacks of balls
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        for color, mask in self.masks(frame, hsv).items():
            peak = self.cfg.min_peak_v.get(color, 0)
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for cnt in contours:
                area = cv2.contourArea(cnt)
                if not lo < area < hi:
                    continue
                (u, v), r = cv2.minEnclosingCircle(cnt)
                fill = area / (np.pi * r * r) if r > 0 else 0.0
                whole = _uncut(cnt, w, h, r) if self.cfg.fit_cut_balls else None
                if whole is not None:  # cut off by the image edge: judge it against the part in view
                    seen = _area_in_view(*whole, w, h)
                    if seen > 0 and area / seen >= self.cfg.min_fill:
                        (u, v, r), fill = whole, min(1.0, area / seen)
                clump = fill < self.cfg.min_fill
                upright = False
                if clump:  # taller than wide: balls on top of each other that merged into one blob
                    bx, by, bw0, bh0 = cv2.boundingRect(cnt)
                    upright = bh0 >= STACK_TALL * bw0
                    if upright and area >= self.cfg.clump_min_area_frac * area_img:
                        self.stacks.append((bx, by, bw0, bh0, color))
                if clump:
                    if color not in self.cfg.clump_colors or area < self.cfg.clump_min_area_frac * area_img:
                        continue
                    (_, (bw_, bh_), _) = cv2.minAreaRect(cnt)
                    hull = cv2.contourArea(cv2.convexHull(cnt))
                    if min(bw_, bh_) <= 0 or max(bw_, bh_) / min(bw_, bh_) > self.cfg.clump_max_aspect \
                            or hull <= 0 or area / hull < self.cfg.clump_min_solidity:
                        continue
                    m = cv2.moments(cnt)
                    u, v, r = m["m10"] / m["m00"], m["m01"] / m["m00"], float(np.sqrt(area / np.pi))
                if peak > 0:
                    x, y, bw, bh = cv2.boundingRect(cnt)
                    inside = mask[y:y + bh, x:x + bw] > 0
                    if np.percentile(hsv[y:y + bh, x:x + bw, 2][inside], 90) < peak:
                        continue
                found.append(Blob(u, v, r, color, fill, area, clump,
                                  stacked=upright or (not clump and column_above(mask, u, v, r))))
        found.sort(key=lambda b: b.u)
        mark_stacked(found, self.stacks)
        return found

    def __call__(self, frame: np.ndarray) -> list[Detection]:
        # Enclosing circle center: closer to the ball center than the bbox
        # center when the ball is cut off by another ball or the robot.
        return [Detection(b.u, b.v, b.color, b.radius) for b in self.blobs(frame)
                if not (b.stacked and self.cfg.drop_stacked)]


def _main(paths: list[str]) -> int:
    det = ColorBallDetector()
    for p in paths:
        img = cv2.imread(p)
        if img is None:
            print(f"{p}: unreadable")
            continue
        blobs = det.blobs(img)
        print(f"{p}: " + (", ".join(
            f"{b.color}@({b.u:.0f},{b.v:.0f}) r={b.radius:.0f} fill={b.fill:.2f}" for b in blobs)
            or "nothing"))
        for color, mask in det.masks(img).items():
            cv2.imwrite(p.rsplit(".", 1)[0] + f".mask{color}.png", mask)
    return 0


if __name__ == "__main__":
    import sys

    raise SystemExit(_main(sys.argv[1:]))
