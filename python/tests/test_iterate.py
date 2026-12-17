"""iterate tunes the detector against several saved feeds at once and keeps what the old ones found."""

import json

import cv2
import numpy as np

from autodog import iterate
from autodog.detect import ColorRange

# The yellow range of 2026-12-02: dim, warm light.
ACCEPTED = iterate.Tuning([ColorRange("Y", [((24, 78, 90), (36, 255, 255))])], {"Y": 205}, "Y")
DIM_BALL, WOOD, BRIGHT_BALL = (28, 120, 230), (22, 120, 230), (22, 225, 230)  # HSV


def frame(discs, rng) -> np.ndarray:
    hsv = np.zeros((360, 640, 3), np.uint8)
    hsv[..., 2] = 90
    for (u, v, r), color in discs:
        cv2.circle(hsv, (u, v), r, color, -1)
    img = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    return np.clip(img + rng.normal(0, 1.5, img.shape), 0, 255).astype(np.uint8)


def record(root, name, discs, frames=6):
    run = root / name
    (run / "frames").mkdir(parents=True)
    (run / "meta.json").write_text(json.dumps({"args": {"game": "biobuzz"}}))
    rng = np.random.default_rng(len(name))
    for i in range(frames):
        cv2.imwrite(str(run / "frames" / f"{i:06d}.jpg"), frame(discs, rng), [cv2.IMWRITE_JPEG_QUALITY, 97])
    return run


def corpus(tmp_path):
    old = record(tmp_path, "old-room", [((200, 150, 30), DIM_BALL), ((450, 200, 30), WOOD)])
    new = record(tmp_path, "new-room", [((300, 180, 40), BRIGHT_BALL)])
    return old, new


def test_label_finds_the_still_ball(tmp_path):
    _, new = corpus(tmp_path)
    truth = iterate.label(new)
    (ball,) = truth["balls"]
    assert ball["color"] == "Y" and abs(ball["u"] - 300) < 3 and abs(ball["r"] - 40) < 4
    assert (new / "iterate" / "labels.jpg").exists()


def test_tune_finds_the_new_ball_and_leaves_the_old_room_alone(tmp_path):
    old, new = corpus(tmp_path)
    iterate.label(new)
    cases = iterate.load_cases(iterate.find_runs(tmp_path), ACCEPTED)
    before = iterate.score(ACCEPTED, cases)
    assert before[0]["colors"]["Y"] == {"wanted": 6, "found": 0, "extra": 0}  # new-room sorts first
    tuned, report = iterate.tune(ACCEPTED, cases, log=lambda _: None)
    after = iterate.score(tuned, cases)
    assert after[0]["colors"]["Y"]["found"] == 6
    # The wood has the new ball's hue but not its saturation: it must not be picked up.
    assert after[1]["colors"]["Y"] == {"wanted": 6, "found": 6, "extra": 0}
    main, sat = tuned.range("Y").boxes
    assert main == ACCEPTED.range("Y").boxes[0], "the first range is not widened onto the wood"
    assert sat[0][0] <= 22 and sat[0][1] > 130 and sat[1][0] == 23
    assert report["changed"] and report["Y"]["found_after"] == 6
    # Widening the first range down to the same hue is what the search must refuse.
    wide = iterate.Tuning([ColorRange("Y", [((22, 78, 90), (36, 255, 255))])], {"Y": 205}, "Y")
    assert "new pickups in old-room" in iterate._allowed(iterate.score(wide, cases), before, cases, "Y")
    assert ACCEPTED.range("Y").boxes == [((24, 78, 90), (36, 255, 255))], "the accepted tuning is not edited"


def test_nothing_changes_without_a_labelled_miss(tmp_path):
    old, _ = corpus(tmp_path)
    cases = iterate.load_cases([old], ACCEPTED)
    tuned, report = iterate.tune(ACCEPTED, cases, log=lambda _: None)
    assert not report["changed"] and tuned.to_json() == ACCEPTED.to_json()


def test_allow_lets_checked_pickups_through():
    cases = [iterate.Case(None, [], [], [], False)]
    old = [{"colors": {"Y": {"wanted": 100, "found": 100, "extra": 0}}}]
    new = [{"colors": {"Y": {"wanted": 100, "found": 100, "extra": 2}}}]

    class Run:
        name = "r"
    cases[0].run = Run
    assert "2 new pickups" in iterate._allowed(new, old, cases, "Y")
    assert iterate._allowed(new, old, cases, "Y", allow=0.03) is None


def test_apply_and_robot_lines(tmp_path):
    t = iterate.Tuning([ColorRange("Y", [((24, 78, 90), (36, 255, 255)), ((21, 190, 90), (23, 255, 255))]),
                        ColorRange("R", [((0, 140, 70), (8, 255, 255)), ((170, 140, 70), (180, 255, 255))]),
                        ColorRange("B", [((107, 140, 40), (125, 255, 255))])], {"Y": 205})
    path = tmp_path / "tuned.json"
    path.write_text(json.dumps({"ranges": {}, "mount": {"pitch_deg": 30}}))
    iterate.apply(t, "test", path)
    back = iterate.Tuning.load(path)
    assert back.to_json() == t.to_json() and json.loads(path.read_text())["mount"] == {"pitch_deg": 30}
    assert "yellowSatHMin=21 yellowSatSMin=190" in iterate.robot_lines(t)[0]


def test_a_ball_cut_by_the_image_edge_keeps_its_center_and_size():
    """The enclosing circle of what is left of the ball would be centered on the part in view."""
    import dataclasses

    hsv = np.zeros((360, 640, 3), np.uint8)
    hsv[..., 2] = 90
    cv2.circle(hsv, (300, 380), 60, DIM_BALL, -1)  # two thirds of it below the bottom edge
    cv2.circle(hsv, (-25, 150), 50, DIM_BALL, -1)  # three quarters of it left of the left edge
    cv2.circle(hsv, (500, 150), 30, DIM_BALL, -1)  # all in view
    img = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    det = ACCEPTED.detector()
    left, bottom, whole = det.blobs(img)  # sorted by u
    assert abs(bottom.u - 300) < 3 and abs(bottom.v - 380) < 3 and abs(bottom.radius - 60) < 3
    assert abs(left.u + 25) < 4 and abs(left.v - 150) < 3 and abs(left.radius - 50) < 4
    assert abs(whole.u - 500) < 1.5 and abs(whole.radius - 30) < 1.5 and not bottom.clump
    det.cfg = dataclasses.replace(det.cfg, fit_cut_balls=False)
    old = min(det.blobs(img), key=lambda b: abs(b.u - 300))
    assert abs(old.v - 380) > 20, "without the fit the center is in the middle of the visible cap"


def test_a_strip_along_the_edge_is_not_made_into_a_ball():
    hsv = np.zeros((360, 640, 3), np.uint8)
    hsv[..., 2] = 90
    cv2.rectangle(hsv, (100, 340), (400, 359), DIM_BALL, -1)
    assert ACCEPTED.detector().blobs(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)) == []
