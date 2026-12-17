"""Which lens and mount angle should the auto dog camera have?

Sweeps horizontal field of view (HFOV) and mount pitch, and scores each with

1. static geometry: the blind strip in front of the robot, how far the image
   reaches, the floor area where a ball is big enough to detect, and
2. closed-loop chases in the simulator (`sim.Simulation`) with a detection
   model that mirrors the on-robot detector's limits (BallVision.kt): a blob
   must cover more than `min_area_px` pixels and less than
   `max_area_fraction` of the image.

Run from python/:

    .venv/bin/python -m autodog.fov_study out/fov_study.json

Lenses are ideal pinholes with square pixels. A real 120 or 140 degree lens is
closer to a fisheye, which keeps more pixels on a ball at the image edge than a
pinhole of the same HFOV does, so the wide end is slightly pessimistic at the
edges and slightly optimistic at the center.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from dataclasses import dataclass, field
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from .association import greedy_associate
from .config import INCH, CameraIntrinsics, CameraMount, TrackerConfig
from .geometry import robot_from_camera
from .sim import SimBall, SimConfig, SimRobot, Simulation
from .tracker import Detection

HFOVS = (55, 70, 80, 90, 100, 110, 120, 140)  # 55 is the Limelight 3A, 120 about the current lens
PITCHES = tuple(range(0, 65, 5))
HEIGHTS = (0.20, 0.30)  # on the drivetrain frame, or up on the turret structure
CAM_X = 0.15  # lens ahead of the robot center (AutoDogTuning.camForwardM)
FRONT_X = 0.18  # robot center to the front edge of the drivetrain (team CAD: 0.360 m long)
HALF_WIDTH = 0.1825  # team CAD: 0.365 m wide
INTAKE_HALF_WIDTH = 0.095  # team CAD: the intake is about 0.19 m wide, centered
INTAKE_X = FRONT_X + 1.4 * INCH  # center of a POLLEN touching the front edge
MIN_AREA_PX = 40.0  # AutoDogVision.minAreaPx
MAX_AREA_FRACTION = 0.25  # AutoDogVision.maxAreaFraction
POLLEN_R, NECTAR_R = 1.4 * INCH, 1.8 * INCH


def camera(hfov_deg: float, width: int = 1280, height: int = 720) -> CameraIntrinsics:
    """Distortion-free pinhole with square pixels and the given horizontal FOV."""
    f = (width / 2) / math.tan(math.radians(hfov_deg) / 2)
    return CameraIntrinsics(f, f, width / 2, height / 2, [0.0] * 5, width, height)


def vfov_deg(intr: CameraIntrinsics) -> float:
    return math.degrees(2 * math.atan(intr.height / 2 / intr.fy))


def blob_area(intr: CameraIntrinsics, radius: float, z, dist):
    """Image area (px^2) of a ball at camera depth z and straight-line distance dist."""
    return math.pi * (radius * intr.fx) ** 2 / (z * z) * (dist / z)


def _see(intr: CameraIntrinsics, mount: CameraMount, pts: np.ndarray):
    """Robot-frame points -> (in the image, depth, distance)."""
    t_rc = robot_from_camera(mount)
    p_c = (pts - t_rc[:3, 3]) @ t_rc[:3, :3]
    z = p_c[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        u = intr.fx * p_c[:, 0] / z + intr.cx
        v = intr.fy * p_c[:, 1] / z + intr.cy
    inside = (z > 1e-6) & (u >= 0) & (u < intr.width) & (v >= 0) & (v < intr.height)
    return inside, z, np.linalg.norm(p_c, axis=1)


def static_metrics(hfov: float, pitch_deg: float, cam_z: float, width: int = 1280,
                   step: float = 0.02) -> dict:
    """Floor coverage with the robot at the origin facing +x. Distances are from the robot center."""
    intr = camera(hfov, width, width * 9 // 16)
    mount = CameraMount(x=CAM_X, y=0.0, z=cam_z, pitch_rad=math.radians(pitch_deg))
    xs = np.arange(-1.0, 4.5 + step, step)
    ys = np.arange(-4.5, 4.5 + step, step)
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    out: dict = {"hfov": hfov, "pitch": pitch_deg, "cam_z": cam_z, "vfov": round(vfov_deg(intr), 1)}
    for name, r in (("pollen", POLLEN_R), ("nectar", NECTAR_R)):
        pts = np.column_stack([gx.ravel(), gy.ravel(), np.full(gx.size, r)])
        inside, z, dist = _see(intr, mount, pts)
        with np.errstate(divide="ignore", invalid="ignore"):
            area = blob_area(intr, r, z, dist)
        in_range = np.hypot(pts[:, 0], pts[:, 1]) <= 4.0
        big = area > MIN_AREA_PX
        small = area < MAX_AREA_FRACTION * intr.width * intr.height
        seen = (inside & in_range).reshape(gx.shape)
        detect = (inside & in_range & big & small).reshape(gx.shape)
        mid = int(np.argmin(np.abs(ys)))
        line = xs[detect[:, mid]]
        out[f"{name}_area_m2"] = round(float(detect.sum()) * step * step, 2)
        out[f"{name}_range_m"] = round(float(line.max()), 2) if len(line) else 0.0
        if name == "pollen":
            vis = xs[seen[:, mid]]
            out["near_m"] = round(float(vis.min()), 2) if len(vis) else None
            out["far_m"] = round(float(vis.max()), 2) if len(vis) else None
            out["sees_intake"] = bool(len(vis) and vis.min() <= INTAKE_X + step)
            out["visible_area_m2"] = round(float(seen.sum()) * step * step, 2)
            for d in (0.5, 1.0, 2.0):
                row = seen[int(np.argmin(np.abs(xs - d)))]
                out[f"width_at_{d}m"] = round(float(row.sum()) * step, 2)
    # Range at which a ball on the optical axis shrinks to the detector's minimum blob.
    d_min = math.sqrt(4 * MIN_AREA_PX / math.pi)
    out["pollen_axis_range_m"] = round(intr.fx * 2 * POLLEN_R / d_min, 2)
    out["nectar_axis_range_m"] = round(intr.fx * 2 * NECTAR_R / d_min, 2)
    return out


@dataclass
class StudySim(Simulation):
    """`Simulation` with the on-robot detector's size limits and a box intake."""

    search_rate: float = 0.9  # rad/s spin while there is no target
    min_area_px: float = MIN_AREA_PX
    max_area_fraction: float = MAX_AREA_FRACTION
    # Robot frame: x from, x to, half width. A ball is taken once its center is within 2 cm of the front edge.
    intake_box: tuple[float, float, float] = (0.08, FRONT_X + 0.02, INTAKE_HALF_WIDTH)
    truth_pixels: set = field(default_factory=set)

    def _radius(self, color: str) -> float:
        return self.tracker_cfg.ball_radii.get(color, self.tracker_cfg.ball_radius)

    def _render(self) -> list[Detection]:
        cfg, sc, intr = self.tracker_cfg, self.sim_cfg, self.intrinsics
        self.camera.set_pose(*self.robot.pose)
        dets: list[Detection] = []
        for b in self.balls:
            if b.collected:
                continue
            r = self._radius(b.color)
            c = np.array([b.x, b.y, r + b.z_offset])
            p_c = (c - self.camera.o_f) @ self.camera.r_fc
            z, dist = float(p_c[2]), float(np.linalg.norm(p_c))
            if z <= 1e-6 or dist > cfg.max_range:
                continue
            u = intr.fx * p_c[0] / z + intr.cx
            v = intr.fy * p_c[1] / z + intr.cy
            if not (0 <= u < intr.width and 0 <= v < intr.height):
                continue
            area = blob_area(intr, r, z, dist)
            if area <= self.min_area_px or area >= self.max_area_fraction * intr.width * intr.height:
                continue
            if self.rng.random() < sc.miss_prob:
                continue
            # Centroid error: a floor of pixel_noise plus 4% of the blob diameter (shadows, highlights).
            sigma = math.hypot(sc.pixel_noise, 0.04 * 2 * math.sqrt(area / math.pi))
            du, dv = self.rng.normal(0.0, sigma, 2)
            det = Detection(float(u + du), float(v + dv), b.color)
            self.truth_pixels.add((det.u, det.v))
            dets.append(det)
        for _ in range(self.rng.poisson(sc.false_positives_per_frame)):
            dets.append(Detection(
                float(self.rng.uniform(0, intr.width)), float(self.rng.uniform(0, intr.height)),
                str(self.rng.choice(["Y", "R", "B"])),
            ))
        return dets

    def _drive(self, result) -> None:
        super()._drive(result)
        if self.chase and result.target is None:
            self.robot.w = self.search_rate

    def _intake(self) -> None:
        r = self.robot
        c, s = math.cos(r.theta), math.sin(r.theta)
        x0, x1, half = self.intake_box
        for b in self.balls:
            if b.collected or b.z_offset > 0:
                continue
            dx, dy = b.x - r.x, b.y - r.y
            fx, fy = c * dx + s * dy, -s * dx + c * dy
            if x0 <= fx <= x1 and abs(fy) <= half:
                b.collected = True
                self.collected.append((self.t, b))


@dataclass(frozen=True)
class Case:
    hfov: float
    pitch: float
    cam_z: float = 0.20
    width: int = 1280
    fps: float = 30.0
    search_rate: float = 0.9
    coast_s: float = 0.5  # how long a confirmed track survives unseen (15 frames at 30 fps)
    label: str = "base"


N_START, N_SPILL, T_MAX = 6, 4, 45.0


def run_trial(case: Case, seed: int) -> dict:
    """One chase: 6 balls on the floor (2 rolling), then 4 more roll in at 4, 8, 12 and 16 s."""
    rng = np.random.default_rng(1000 + seed)
    lo, hi = 0.4, 144 * INCH - 0.4
    colors = ["Y", "Y", "Y", "R", "B", "Y", "Y", "R", "B", "Y"]
    robot = SimRobot(*rng.uniform(0.6, hi - 0.2, 2), rng.uniform(-math.pi, math.pi))

    def new_ball(i: int, rolling: bool) -> SimBall:
        while True:
            x, y = rng.uniform(lo, hi, 2)
            if math.hypot(x - robot.x, y - robot.y) > 0.6:
                break
        speed, ang = (rng.uniform(0.3, 0.9), rng.uniform(-math.pi, math.pi)) if rolling else (0.0, 0.0)
        return SimBall(float(x), float(y), colors[i], speed * math.cos(ang), speed * math.sin(ang))

    balls = [new_ball(i, i >= N_START - 2) for i in range(N_START)]
    spills = [(4.0 * (k + 1), new_ball(N_START + k, True)) for k in range(N_SPILL)]

    cfg = TrackerConfig.biobuzz(
        robot_footprint=(-FRONT_X, FRONT_X, -HALF_WIDTH, HALF_WIDTH),
        max_frames_unseen=max(2, round(case.coast_s * case.fps)),
        tentative_max_frames_unseen=max(2, round(2 * case.fps / 30)),
    )
    sim = StudySim(
        intrinsics=camera(case.hfov, case.width, case.width * 9 // 16),
        mount=CameraMount(x=CAM_X, y=0.0, z=case.cam_z, pitch_rad=math.radians(case.pitch)),
        tracker_cfg=cfg, sim_cfg=SimConfig(fps=case.fps, seed=seed), balls=balls, robot=robot,
        with_ramp_ball=False, search_rate=case.search_rate,
    )
    last_d2: list = [None]

    def associate(d2, gate):
        last_d2[0] = d2
        return greedy_associate(d2, gate)

    sim.tracker.associate = associate

    d2_true: list[float] = []
    errs: list[float] = []
    frames = search = ghosts = confirmed_n = 0
    losses: list[tuple[float, np.ndarray, float]] = []
    prev = None  # (track id, position, distance)
    done_t = T_MAX
    total = N_START + N_SPILL
    at_20 = None
    while sim.t < T_MAX:
        while spills and sim.t >= spills[0][0]:
            sim.balls.append(spills.pop(0)[1])
        e = sim.step(0.005)
        if at_20 is None and sim.t >= 20.0:
            at_20 = len(sim.collected)
        if len(sim.collected) == total:
            done_t = sim.t
            break
        if e is None:
            continue
        frames += 1
        res = e.result
        search += res.target is None
        if res.association is not None and last_d2[0] is not None:
            for i, j in res.association.matches:
                if res.accepted[j].pixel in sim.truth_pixels:
                    d2_true.append(float(last_d2[0][i, j]))
        if prev is not None and prev[0] in res.deleted:
            losses.append((sim.t, prev[1], prev[2]))
        prev = None if res.target is None else (res.target.track_id, res.target.position, res.target.distance)
        if frames % 5 == 0:
            live = [(b.x, b.y) for b in sim.balls if not b.collected]
            for tr in sim.tracker.confirmed_tracks():
                confirmed_n += 1
                d = min((math.hypot(tr.position[0] - x, tr.position[1] - y) for x, y in live), default=9.0)
                if d > 0.3:
                    ghosts += 1
                else:
                    errs.append(d)
    if at_20 is None:
        at_20 = len(sim.collected)
    # A target whose track died without the ball being eaten nearby was lost, not collected.
    lost_close = 0
    for t, pos, dist in losses:
        eaten = any(
            abs(tc - t) < 0.4 and math.hypot(b.x - pos[0], b.y - pos[1]) < 0.35 for tc, b in sim.collected
        )
        lost_close += (not eaten) and dist < 1.0
    return {
        "time_s": done_t, "finished": len(sim.collected) == total, "collected": len(sim.collected),
        "collected_20s": at_20, "search_frac": search / max(frames, 1), "lost_close": lost_close,
        "d2_sum": float(np.sum(d2_true)), "d2_n": len(d2_true),
        "err_sum": float(np.sum(errs)), "err_n": len(errs),
        "err_p90": float(np.percentile(errs, 90)) if errs else None,
        "ghosts": ghosts, "confirmed": confirmed_n,
    }


def _job(args):
    case, seed = args
    return case, seed, run_trial(case, seed)


def summarize(case: Case, trials: list[dict]) -> dict:
    n = len(trials)

    def ms(key):
        a = np.array([t[key] for t in trials], dtype=float)
        return round(float(a.mean()), 3), round(float(a.std(ddof=1) / math.sqrt(n)), 3)

    time_mean, time_sem = ms("time_s")
    c20, c20_sem = ms("collected_20s")
    coll, coll_sem = ms("collected")
    search, search_sem = ms("search_frac")
    lost, lost_sem = ms("lost_close")
    d2_n = sum(t["d2_n"] for t in trials)
    err_n = sum(t["err_n"] for t in trials)
    conf = sum(t["confirmed"] for t in trials)
    p90 = [t["err_p90"] for t in trials if t["err_p90"] is not None]
    return {
        **case.__dict__, "seeds": n,
        "time_s": time_mean, "time_sem": time_sem,
        "finished_frac": round(sum(t["finished"] for t in trials) / n, 3),
        "collected": coll, "collected_sem": coll_sem,
        "collected_20s": c20, "collected_20s_sem": c20_sem,
        "search_frac": search, "search_frac_sem": search_sem,
        "lost_close_per_run": lost, "lost_close_sem": lost_sem,
        "mean_d2": round(sum(t["d2_sum"] for t in trials) / d2_n, 2) if d2_n else None,
        "track_err_mm": round(1000 * sum(t["err_sum"] for t in trials) / err_n, 1) if err_n else None,
        "track_err_p90_mm": round(1000 * float(np.mean(p90)), 1) if p90 else None,
        "ghost_frac": round(sum(t["ghosts"] for t in trials) / conf, 4) if conf else None,
    }


def run_cases(cases: list[Case], seeds: int, pool: Pool) -> list[dict]:
    jobs = [(c, s) for c in cases for s in range(seeds)]
    by_case: dict[Case, list[dict]] = {c: [] for c in cases}
    for case, _, res in pool.imap_unordered(_job, jobs, chunksize=4):
        by_case[case].append(res)
    return [summarize(c, by_case[c]) for c in cases]


def score(row: dict) -> tuple:
    """Higher is better: balls collected first, then speed."""
    return (row["collected"], -row["time_s"])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("out", type=Path, help="results JSON to write")
    ap.add_argument("--seeds", type=int, default=24)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--quick", action="store_true", help="a small sweep, to check that it runs")
    args = ap.parse_args()
    hfovs = (70, 120) if args.quick else HFOVS
    pitches = (20, 40) if args.quick else PITCHES
    seeds = 3 if args.quick else args.seeds
    t0 = time.time()

    static = [static_metrics(h, p, z) for z in HEIGHTS for h in hfovs for p in pitches]
    static += [static_metrics(h, p, HEIGHTS[0], width=640) for h in hfovs for p in pitches]
    for row in static[-len(hfovs) * len(pitches):]:
        row["width_px"] = 640

    with Pool(args.workers) as pool:
        sweep = run_cases([Case(h, p, cam_z=z) for z in HEIGHTS for h in hfovs for p in pitches], seeds, pool)
        best = {h: max((r for r in sweep if r["hfov"] == h), key=score) for h in hfovs}
        print(f"sweep done {time.time() - t0:.0f} s", flush=True)

        # Sensitivities, each at the best base pitch and its neighbors, because the best pitch can move.
        variants = []
        for h in hfovs:
            z = best[h]["cam_z"]
            around = [p for p in pitches if abs(p - best[h]["pitch"]) <= 5]
            for p in around:
                variants += [
                    Case(h, p, z, width=640, label="640 px wide"),
                    Case(h, p, z, fps=100.0, label="100 fps"),
                    Case(h, p, z, search_rate=0.5, label="search 0.5 rad/s"),
                    Case(h, p, z, search_rate=2.0, label="search 2.0 rad/s"),
                    Case(h, p, z, coast_s=1.5, label="coast 1.5 s"),
                ]
        sens = run_cases(variants, seeds, pool)

    result = {
        "assumptions": {
            "image": "1280x720 pinhole, square pixels, no distortion", "cam_x_m": CAM_X,
            "min_area_px": MIN_AREA_PX, "max_area_fraction": MAX_AREA_FRACTION, "front_edge_m": FRONT_X,
            "intake_half_width_m": INTAKE_HALF_WIDTH,
            "trial": f"{N_START} balls at start (2 rolling), {N_SPILL} rolling spills, {T_MAX:.0f} s cap",
            "seeds": seeds,
        },
        "static": static, "sweep": sweep,
        "best": {str(h): best[h] for h in hfovs}, "sensitivity": sens,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1) + "\n")
    print(f"wrote {args.out} in {time.time() - t0:.0f} s")
    print("hfov pitch  cam_z balls  time_s  search  lost  err_mm  d2   ghost")
    for h in hfovs:
        b = best[h]
        print(f"{h:4.0f} {b['pitch']:5.0f} {b['cam_z']:5.2f} {b['collected']:6.2f} {b['time_s']:7.1f} "
              f"{b['search_frac']:7.2f} "
              f"{b['lost_close_per_run']:5.2f} {b['track_err_mm']:7.1f} {b['mean_d2']:4.2f} "
              f"{b['ghost_frac']:.3f}")


if __name__ == "__main__":
    main()
