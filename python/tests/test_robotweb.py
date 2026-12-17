"""robotweb pulls runs from, and pushes thresholds to, the robot's diagnostics page. Here: a fake robot."""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qsl

import cv2
import numpy as np
import pytest

from autodog import iterate, robotweb
from autodog.autotune import _load_run
from autodog.detect import ColorRange

META = {"source": "robot", "args": {"game": "biobuzz", "rotate_180": False},
        "intrinsics": {"fx": 393.0, "fy": 393.0, "cx": 640.0, "cy": 360.0, "dist": [0, 0, 0, 0, 0],
                       "width": 640, "height": 360},
        "mount": {"x": 0.15, "y": 0.0, "z": 0.28, "pitch_rad": 0.49, "yaw_rad": 0.0, "roll_rad": 0.0}}
# What AutoDogVision starts with on the robot (the part the laptop tunes, and one it does not).
ROBOT = {"yellowHMin": 24, "yellowHMax": 36, "yellowSMin": 78, "yellowVMin": 90, "yellowSatHMin": 24,
         "yellowSatSMin": 190, "yellowPeakVMin": 205, "redHLowMax": 8, "redHHighMin": 170, "redSMin": 140,
         "redVMin": 70, "redPeakVMin": 135, "blueHMin": 107, "blueHMax": 125, "blueSMin": 140, "blueVMin": 40,
         "bluePeakVMin": 115, "clumpColors": "Y", "minFill": 0.55}


def picture(n: int) -> bytes:
    hsv = np.zeros((360, 640, 3), np.uint8)
    hsv[..., 2] = 90
    cv2.circle(hsv, (300, 180), 40, (28, 200, 230), -1)
    cv2.putText(hsv, str(n), (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 200), 2)
    return cv2.imencode(".jpg", cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR))[1].tobytes()


class FakeRobot(BaseHTTPRequestHandler):
    params: dict = {}
    frame = 0  # goes up by one every second request for the frame, as a camera slower than the laptop does
    asked = 0
    ready = True

    def _send(self, code, body, kind="application/json", headers=()):
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        for k, v in headers:
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):  # noqa: N802 (http.server naming)
        cls = type(self)
        if self.path == "/params.json":
            self._send(200, json.dumps(cls.params).encode())
        elif self.path == "/state.json":
            n = cls.frame
            tick = {"n": n, "t": n / 10, "pose": [1, 1, 0], "dets": [[300.0, 180.0, "Y", 40.0]],
                    "accepted": [], "rejected": {}, "tracks": [], "target": None, "balls": [], "aim": None}
            state = {"meta": META if cls.ready else None, "tick": tick, "params": cls.params,
                     "frame": {"n": n, "dets": tick["dets"]}, "field": 3.6576, "flowers": [],
                     "camera": "STREAMING 88 fps"}
            self._send(200, json.dumps(state).encode())
        elif self.path == "/frame.jpg":
            cls.asked += 1
            cls.frame = cls.asked // 2
            self._send(200, picture(cls.frame), "image/jpeg", [("X-Frame-N", str(cls.frame))])
        else:
            self._send(404, b"{}")

    def do_POST(self):  # noqa: N802
        cls = type(self)
        values = dict(parse_qsl(self.rfile.read(int(self.headers["Content-Length"])).decode()))
        unknown = [k for k in values if k not in cls.params]
        if unknown:
            self._send(400, json.dumps({"error": f"no threshold named {unknown[0]}"}).encode())
            return
        for k, v in values.items():
            old = cls.params[k]
            cls.params[k] = v if isinstance(old, str) else type(old)(float(v))
        self._send(200, json.dumps(cls.params).encode())

    def log_message(self, *_):
        pass


@pytest.fixture
def robot():
    FakeRobot.params, FakeRobot.frame, FakeRobot.asked, FakeRobot.ready = dict(ROBOT), 0, 0, True
    server = ThreadingHTTPServer(("127.0.0.1", 0), FakeRobot)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()
    server.server_close()


def tuned(tmp_path, second_range=True):
    yellow = [((24, 78, 90), (36, 255, 255))] + ([((21, 190, 90), (23, 255, 255))] if second_range else [])
    t = iterate.Tuning([ColorRange("Y", yellow),
                        ColorRange("R", [((0, 150, 70), (8, 255, 255)), ((170, 150, 70), (180, 255, 255))]),
                        ColorRange("B", [((107, 140, 40), (125, 255, 255))])], {"Y": 205, "R": 135, "B": 115})
    path = tmp_path / "tuned.json"
    iterate.apply(t, "test", path)
    return path


def test_pull_saves_a_run_that_iterate_and_autotune_can_read(robot, tmp_path):
    run = robotweb.pull(robot, tmp_path, frames=5, every=0.0, log=lambda _: None)
    names = sorted(p.name for p in (run / "frames").glob("*.jpg"))
    assert len(names) == 5 and names == sorted(set(names)), "five different frames, none saved twice"
    ticks = [json.loads(line) for line in (run / "ticks.jsonl").read_text().splitlines()]
    assert len({t["n"] for t in ticks}) == len(ticks) >= 4
    assert {int(n[:-4]) for n in names} >= {t["n"] for t in ticks if t["n"] <= 4} - {0}
    assert iterate.find_runs(tmp_path) == [run]
    stems, frames = iterate.load_frames(run)
    assert len(frames) == 5 and frames[0].shape == (360, 640, 3)
    case, = iterate.load_cases([run], iterate.Tuning.load(tuned(tmp_path)))
    assert all(len(w) == 1 and w[0].color == "Y" for w in case.wanted)
    meta, intr, mount, _cfg, loaded, paths = _load_run(run)
    assert intr.fx == 393.0 and mount.z == 0.28 and len(paths) == 5 and len(loaded) == len(ticks)
    assert meta["params"]["yellowHMin"] == 24 and meta["source"] == "robot-web"


def test_pull_says_what_is_wrong(robot, tmp_path):
    FakeRobot.ready = False
    with pytest.raises(robotweb.RobotError, match="not published"):
        robotweb.pull(robot, tmp_path, frames=2, every=0.0)
    with pytest.raises(robotweb.RobotError, match="Auto Dog Diagnostics"):
        robotweb.pull("http://127.0.0.1:9", tmp_path, frames=2)


def test_robot_values_use_the_names_of_the_robot_code(tmp_path):
    two = robotweb.robot_values(iterate.Tuning.load(tuned(tmp_path)))
    assert two["yellowSatHMin"] == 21 and two["yellowSatSMin"] == 190 and two["yellowHMin"] == 24
    assert two["redHLowMax"] == 8 and two["redHHighMin"] == 170 and two["redSMin"] == 150
    assert two["blueHMax"] == 125 and two["bluePeakVMin"] == 115 and two["clumpColors"] == "Y"
    assert set(two) <= set(ROBOT), "every name must exist in AutoDogVision"
    one = robotweb.robot_values(iterate.Tuning.load(tuned(tmp_path, second_range=False)))
    assert one["yellowSatHMin"] == one["yellowHMin"], "one range: the second is off"
    assert "yellowSatSMin" not in one


def test_show_then_push_then_nothing_differs(robot, tmp_path):
    path, lines = tuned(tmp_path), []
    changes = robotweb.show(robot, path, log=lines.append)
    assert sorted(c[0] for c in changes) == ["redSMin", "yellowSatHMin"]
    assert sum("<- differs" in line for line in lines) == 2
    after = robotweb.push(robot, path, log=lambda _: None)
    assert after["redSMin"] == 150 and after["yellowSatHMin"] == 21
    assert FakeRobot.params["minFill"] == 0.55, "what the laptop does not tune is left alone"
    assert robotweb.show(robot, path, log=lambda _: None) == []
    said = []
    robotweb.push(robot, path, log=said.append)
    assert said == ["the robot already has these thresholds"]


def test_push_sends_nothing_to_robot_code_that_lacks_a_threshold(robot, tmp_path):
    del FakeRobot.params["yellowSatHMin"]
    before = dict(FakeRobot.params)
    with pytest.raises(robotweb.RobotError, match="yellowSatHMin"):
        robotweb.push(robot, tuned(tmp_path))
    assert FakeRobot.params == before


def test_command_line(robot, tmp_path, capsys):
    host, port = robot[7:].split(":")
    assert robotweb.main(["show", "--rc", host, "--port", port, "--tuning", str(tuned(tmp_path))]) == 0
    assert "redSMin" in capsys.readouterr().out
    assert robotweb.main(["--rc", host, "--port", port, "pull", "--frames", "2", "--every", "0",
                          "--runs", str(tmp_path / "runs")]) == 0
    assert "iterate label" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="no answer"):
        robotweb.main(["show", "--rc", "127.0.0.1", "--port", "9"])
