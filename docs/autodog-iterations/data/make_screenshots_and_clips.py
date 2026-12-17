"""Builds the screenshots and clips for docs/autodog-iterations from the recorded runs."""
import glob, json, sys
from pathlib import Path
import cv2, numpy as np
from autodog.autotune import MIN_AREA_FRAC, load_tuning, ranges_from_json
from autodog.detect import ColorBallDetector, DetectorConfig, ColorRange, biobuzz_ranges
from autodog.render import MapView, BGR

OUT = Path("../docs/autodog-iterations")
COL = {"Y": (0, 255, 255), "R": (255, 0, 255), "B": (255, 128, 0)}
tuned = load_tuning()
Y = lambda h0, h1, s, v: ColorRange("Y", [((h0, s, v), (h1, 255, 255))])
base = biobuzz_ranges()
STAGES = [
    ("1 start: default colors", DetectorConfig(ranges=base, min_area_frac=MIN_AREA_FRAC)),
    ("2 yellow hue 24-36, S>=70", DetectorConfig(ranges=[Y(24, 36, 70, 90), base[1], base[2]], min_area_frac=MIN_AREA_FRAC)),
    ("3 + bright-side check (170/135/115), blue S>=100", DetectorConfig(
        ranges=[Y(24, 36, 70, 90), base[1], ColorRange("B", [((100, 100, 40), (125, 255, 255))])],
        min_area_frac=MIN_AREA_FRAC, min_peak_v={"Y": 170, "R": 135, "B": 115})),
    ("4 final: tighter S, peak 205, piles (red ring)", DetectorConfig(
        ranges=ranges_from_json(tuned["ranges"]), min_area_frac=MIN_AREA_FRAC, min_peak_v=tuned["min_peak_v"],
        clump_colors=tuned.get("clump_colors", "Y"))),
]

def label(img, text, scale=0.8):
    cv2.rectangle(img, (0, 0), (img.shape[1], 34), (0, 0, 0), -1)
    cv2.putText(img, text, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 2, cv2.LINE_AA)
    return img

def draw(img, blobs):
    out = img.copy()
    for b in blobs:
        cv2.circle(out, (int(b.u), int(b.v)), int(b.radius) + 4, (0, 0, 255) if b.clump else COL[b.color], 2, cv2.LINE_AA)
    return out

def frames_of(run, lo=None, hi=None, step=1):
    ps = sorted(glob.glob(f"runs/{run}/frames/*.jpg"))
    ps = [p for p in ps if (lo is None or int(p[-10:-4]) >= lo) and (hi is None or int(p[-10:-4]) <= hi)]
    return ps[::step]

def stages_grid(path, name, title):
    img = cv2.imread(path); tiles = []
    for text, cfg in STAGES:
        blobs = ColorBallDetector(cfg).blobs(img)
        tiles.append(label(draw(img, blobs), f"{text}  ({len(blobs)} detections)"))
    grid = np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:])])
    cv2.imwrite(str(OUT / "screenshots" / name), cv2.resize(grid, None, fx=0.75, fy=0.75), [cv2.IMWRITE_JPEG_QUALITY, 88])

def heat(paths, cfg, name, title):
    det = ColorBallDetector(cfg); out = cv2.imread(paths[-1]); n = 0
    for p in paths:
        for b in det.blobs(cv2.imread(p)):
            n += 1; cv2.circle(out, (int(b.u), int(b.v)), int(b.radius) + 2, (0, 0, 255) if b.clump else COL[b.color], 1, cv2.LINE_AA)
    label(out, f"{title}: every detection over {len(paths)} frames ({n / len(paths):.1f} per frame)")
    cv2.imwrite(str(OUT / "screenshots" / name), out, [cv2.IMWRITE_JPEG_QUALITY, 88])

def writer(name, size, fps):
    return cv2.VideoWriter(str(OUT / "clips" / name), cv2.VideoWriter_fourcc(*"avc1"), fps, size)

def stage_clip(paths, name, fps=4):
    """The same footage through the first and the final detector, side by side."""
    a, b = ColorBallDetector(STAGES[0][1]), ColorBallDetector(STAGES[3][1]); w = None
    for p in paths:
        img = cv2.imread(p)
        left = label(draw(img, a.blobs(img)), "before: default colors")
        right = label(draw(img, b.blobs(img)), "after: tuned colors, bright-side check, piles")
        frame = cv2.resize(np.hstack([left, right]), (1280, 360))
        w = w or writer(name, (1280, 360), fps); w.write(frame)
    w.release()

def map_clip(run, name, step=4, fps=10, max_ticks=1800):
    """Camera with the detections of that tick, next to the 2D map built from the recorded ticks."""
    ticks = [json.loads(l) for l in open(f"runs/{run}/ticks.jsonl") if l.strip()][-max_ticks:]
    saved = {int(p[-10:-4]): p for p in glob.glob(f"runs/{run}/frames/*.jpg")}
    view, cam, w = MapView(), None, None
    for t in ticks:
        if t["n"] in saved:
            cam = cv2.imread(saved[t["n"]])
            for u, v, c, *_ in t["dets"]:
                cv2.circle(cam, (int(u), int(v)), 12, COL.get(c, (255, 255, 255)), 2, cv2.LINE_AA)
            label(cam, f"camera (a frame is saved every 30 ticks)  t={t['t'] - ticks[0]['t']:.1f} s")
        if cam is None or t["n"] % step:
            view.draw(t) if t.get("pose") else None
            continue
        m = view.draw(t); h = 540
        fit = lambda im: cv2.resize(im, (int(im.shape[1] * h / im.shape[0]) // 2 * 2, h))
        frame = np.hstack([fit(m), fit(cam)])
        w = w or writer(name, (frame.shape[1], frame.shape[0]), fps); w.write(frame)
    w.release()

if __name__ == "__main__":
    what = sys.argv[1:]
    if "shots" in what:
        stages_grid(frames_of("20261202-210448")[40], "01-bench-table-no-balls.jpg", "")
        stages_grid(frames_of("20261202-211249")[-1], "02-field-view-person-standing.jpg", "")
        stages_grid(frames_of("20261202-213311")[5], "03-field-view-raised-camera.jpg", "")
        stages_grid(frames_of("20261202-214012")[-1], "04-field-view-final.jpg", "")
        side = frames_of("20261202-211249")[-60:]
        heat(side, STAGES[0][1], "05-where-it-fired-1-default.jpg", "1 default colors")
        heat(side, STAGES[1][1], "06-where-it-fired-2-yellow-tuned.jpg", "2 yellow tuned")
        heat(side, STAGES[2][1], "07-where-it-fired-3-bright-side.jpg", "3 bright-side check")
        heat(side, STAGES[3][1], "08-where-it-fired-4-final.jpg", "4 final")
        late = frames_of("20261202-213311")[-80:]
        heat(late, STAGES[2][1], "09-people-in-view-3-bright-side.jpg", "3 bright-side check")
        heat(late, STAGES[3][1], "10-people-in-view-4-final.jpg", "4 final")
    if "clips" in what:
        stage_clip(frames_of("20261202-210448"), "01-bench-table-before-after.mp4")
        stage_clip(frames_of("20261202-210810", 3300, 8700), "02-field-and-people-before-after.mp4")
        stage_clip(frames_of("20261202-213311", step=2), "03-raised-camera-before-after.mp4", fps=5)
    if "map" in what:
        map_clip(sorted(p.name for p in Path("runs").iterdir())[-1], "04-camera-and-2d-map-latest.mp4")
