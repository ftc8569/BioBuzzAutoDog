"""The sim server runs the detector and tracker on frames from the 3D match simulator."""

import json
import math

import cv2
import numpy as np

from autodog.config import CameraMount
from autodog.geometry import Projector
from autodog.simserver import Session, pinhole

Q = {"hfov": "120", "pitch": "35", "cz": "0.3", "cx": "0.15", "field": "3.5858", "color": "Y",
     "x": "1.0", "y": "1.8", "th": "0.0", "w": "1280", "h": "720", "jpeg": "75"}


def frame_with_pollen(x: float, y: float, z: float = 0.03556) -> bytes:
    """A gray RGBA frame with one yellow POLLEN as the camera sees it, its center z above the floor."""
    intr = pinhole(120, 1280, 720)
    cam = Projector(intr, CameraMount(x=0.15, y=0.0, z=0.3, pitch_rad=math.radians(35)), 0.0, 1e9)
    cam.set_pose(1.0, 1.8, 0.0)
    center = np.array([x, y, z])
    u, v = cam.field_to_pixel([center])[0]
    radius = int(intr.fx * 0.03556 / np.linalg.norm(center - cam.o_f))
    img = np.full((720, 1280, 3), 90, np.uint8)
    cv2.circle(img, (int(u), int(v)), radius, (30, 200, 240), -1, cv2.LINE_AA)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGBA).tobytes()


def test_tracks_a_ball_from_raw_frames():
    session, body = Session(), frame_with_pollen(2.0, 1.9)
    for i in range(5):
        reply = session.frame(body, {**Q, "t": str(i / 30)})
    assert [d["color"] for d in reply["detections"]] == ["Y"]
    target = reply["target"]
    assert target is not None and math.hypot(target["x"] - 2.0, target["y"] - 1.9) < 0.05


def test_clock_going_back_starts_a_new_tracker():
    session, body = Session(), frame_with_pollen(2.0, 1.9)
    for i in range(5):
        session.frame(body, {**Q, "t": str(1 + i / 30)})
    assert session.frame(body, {**Q, "t": "0.0"})["target"] is None


def test_ball_on_top_of_a_robot_is_not_tracked():
    session, body = Session(), frame_with_pollen(1.7, 1.9, z=0.24)
    for i in range(5):
        reply = session.frame(body, {**Q, "t": str(i / 30)})
    assert [d["raised"] for d in reply["detections"]] == [True]
    json.dumps(reply)  # the reply must hold plain Python values, not numpy ones
    assert reply["tracks"] == [] and reply["target"] is None
