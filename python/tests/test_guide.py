"""guide turns detections into a direction, a distance and an instruction without a camera mount."""

import math

import numpy as np

from autodog import guide
from autodog.config import CameraIntrinsics, TrackerConfig
from autodog.tracker import Detection

INTR = CameraIntrinsics(fx=400.0, fy=400.0, cx=640.0, cy=360.0, width=1280, height=720)
CFG = TrackerConfig.biobuzz()


def see(*dets):
    return guide.sightings(list(dets), INTR, CFG.ball_radii, CFG.ball_radius)


def test_direction_from_the_pixel_and_distance_from_the_size():
    r = CFG.ball_radii["Y"]
    ahead, = see(Detection(640, 400, "Y", 400 * r / 0.5))  # as big as a POLLEN half a meter away
    assert abs(ahead.bearing) < 1e-6 and abs(ahead.distance - 0.5) < 1e-6
    right, = see(Detection(1040, 400, "Y", 400 * r / 1.0))  # 45 degrees to the right, 1 m deep
    assert math.isclose(right.bearing, -math.pi / 4, abs_tol=1e-6)
    assert math.isclose(right.distance, math.sqrt(2), abs_tol=1e-6)
    assert see(Detection(640, 400, "Y")) == [], "a detection without a radius has no distance"


def test_nectar_is_bigger_so_the_same_blob_is_farther():
    y, = see(Detection(640, 400, "Y", 30))
    b, = see(Detection(640, 400, "B", 30))
    assert b.distance > y.distance


def test_chooser_takes_the_closest_and_does_not_flip():
    c = guide.Chooser()
    near, far = Detection(300, 400, "Y", 40), Detection(900, 400, "Y", 20)
    assert c.pick(see(near, far)).u == 300
    # The other ball now looks slightly closer: not enough to switch.
    assert c.pick(see(Detection(300, 400, "Y", 40), Detection(900, 400, "Y", 42))).u == 300
    # Much closer: switch.
    assert c.pick(see(Detection(300, 400, "Y", 40), Detection(900, 400, "Y", 80))).u == 900
    # Nothing in the frame: it stays on its ball for a few frames, then gives up.
    assert all(c.pick([]).u == 900 for _ in range(guide.HOLD_FRAMES))
    assert c.pick([]) is None


def test_chooser_holds_its_ball_through_a_flicker():
    c = guide.Chooser()
    ball, other = Detection(300, 500, "Y", 40), Detection(900, 500, "Y", 20)
    assert c.pick(see(ball, other)).u == 300
    assert c.pick(see(other)).u == 300, "one frame without the ball does not move the aim to the other one"
    gone, = see(Detection(302, 500, "Y", 40))
    gone.stacked = True  # crossed out for a frame
    assert c.pick([gone, *see(other)]).u == 302
    assert c.pick(see(ball, other)).u == 300 and c.held == 0


def test_a_ball_on_the_floor_is_not_high_for_a_camera_on_the_floor():
    """A camera on the floor looks at the middle of a ball: the center is on the horizon, the bottom below."""
    floor, = see(Detection(640, 352, "Y", 40))  # center just above the lens axis, bottom well below it
    hive, = see(Detection(900, 100, "Y", 10))
    assert not floor.high and hive.high


def test_chooser_filters_by_what_is_wanted():
    c = guide.Chooser("nectar")
    assert c.pick(see(Detection(300, 400, "Y", 60))) is None
    assert c.pick(see(Detection(300, 400, "Y", 60), Detection(700, 400, "R", 20))).color == "R"


def test_floor_only_is_a_choice():
    c = guide.Chooser()
    hive = see(Detection(900, 100, "Y", 10))
    assert c.pick(hive) is not None, "off at the start: a tilted camera sees floor balls above its horizon"
    c = guide.Chooser()
    c.floor_only = True
    assert c.pick(hive) is None


def test_instructions():
    assert guide.instruction(None) == "NO BALL IN VIEW"
    assert guide.instruction(math.radians(20), 1.0) == "TURN LEFT 20 deg"
    assert guide.instruction(math.radians(-9), 1.0) == "TURN RIGHT 9 deg"
    assert guide.instruction(math.radians(2), 0.8) == "FORWARD 0.80 m"
    assert guide.instruction(math.radians(8), 0.2) == "AT THE BALL"


def test_draw_gives_the_top_view_next_to_the_camera():
    c = guide.Chooser()
    seen = see(Detection(300, 400, "Y", 40), Detection(900, 300, "B", 25))
    out = guide.draw(np.zeros((720, 1280, 3), np.uint8), seen, c.pick(seen), c)
    assert out.shape == (540, 540 + 960, 3) and out.any()


def test_smoother_evens_out_a_pulsing_radius_and_a_flag_that_flips():
    rng = np.random.default_rng(0)
    sm, radii, flags = guide.Smoother(), [], []
    for i in range(80):
        s, = see(Detection(640 + rng.normal(0, 2), 400 + rng.normal(0, 2), "Y", 40 + rng.normal(0, 6)))
        s.stacked = i % 9 == 0  # crossed out in one frame of nine
        out = sm.update([s])
        if i >= 20:
            radii.append(out[0].radius)
            flags.append(out[0].stacked)
    assert np.std(radii) < 2.5, "the sightings had 6 px"
    assert not any(flags)


def test_smoother_shows_a_ball_after_three_frames_and_keeps_it_through_a_gap():
    sm = guide.Smoother()
    ball = see(Detection(640, 400, "Y", 40))
    assert sm.update(ball) == [] and sm.update(ball) == []
    assert len(sm.update(ball)) == 1
    assert all(len(sm.update([])) == 1 for _ in range(guide.Smoother.GONE))
    assert sm.update([]) == []


def test_confidence_is_higher_for_a_round_steady_ball_that_is_always_seen():
    rng = np.random.default_rng(1)
    sm = guide.Smoother()
    for i in range(60):
        steady, = see(Detection(300, 400, "Y", 40))
        shaky, = see(Detection(900, 400, "Y", 40 + rng.normal(0, 8)))
        shaky.fill = 0.5
        out = sm.update([steady] + ([shaky] if i % 3 else []))
    by_u = {round(s.u, -2): s.confidence for s in out}
    assert by_u[300] > 0.9 and by_u[900] < 0.5


def test_the_text_does_not_flicker_around_the_deadband():
    c = guide.Chooser()
    texts = []
    for i in range(40):
        deg = 6.0 + (0.4 if i % 2 else -0.4)  # right at the edge between FORWARD and TURN
        s = guide.Sighting(640, 400, 40, "Y", math.radians(deg), 1.0)
        c.pick([s])
        texts.append(guide.steady_instruction(c, s))
    assert len(set(texts[5:])) == 1
