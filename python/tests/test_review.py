"""The robot's test stream is recorded as a run, and the review reads a run."""

import json
import socket
import threading

import cv2
import numpy as np

from autodog import debugstream, review
from autodog.detect import ColorBallDetector, DetectorConfig


def tick(n, aim_ball, dist, cmd=(0.3, 0.0, 0.0)):
    balls = [{"id": 1, "x": 1.0, "y": 1.0, "color": "Y", "live": True},
             {"id": 2, "x": 2.0, "y": 1.0, "color": "Y", "live": n % 2 == 0}]
    aim = {"kind": "ball", "x": float(aim_ball), "y": 1.0, "dist": dist + aim_ball - 1, "ball": aim_ball,
           "count": 1, "color": "Y", "members": [aim_ball]}
    return {"n": n, "t": n / 30, "pose": [1.0 - dist, 1.0, 0.0], "dets": [[640, 400, "Y", 20]],
            "rejected": {}, "tracks": [], "target": None, "mode": "ball", "balls": balls, "drive": "CHASE",
            "cmd": list(cmd), "aim": aim}


def serve(messages):
    server = socket.create_server(("127.0.0.1", 0))

    def run():
        conn, _ = server.accept()
        with conn:
            for m in messages:
                conn.sendall(m)
        server.close()

    threading.Thread(target=run, daemon=True).start()
    return server.getsockname()[1]


def test_the_stream_is_recorded_as_a_run_and_reviewed(tmp_path):
    jpeg = cv2.imencode(".jpg", np.full((72, 128, 3), 90, np.uint8))[1].tobytes()
    meta = {"source": "robot", "args": {"game": "biobuzz"}}
    out = [debugstream.pack(debugstream.META, json.dumps(meta).encode())]
    for n in range(90):  # 3 s: the robot is told to drive at ball 1 and gets no closer, then the aim flips
        ball = 1 if n < 60 else (1 if n % 2 else 2)
        out.append(debugstream.pack(debugstream.TICK, json.dumps(tick(n, ball, 0.8)).encode()))
        if n % 30 == 0:
            out.append(debugstream.pack_frame(n, jpeg))
    port = serve(out)
    rec = debugstream.StreamRecorder(tmp_path)
    with socket.create_connection(("127.0.0.1", port), timeout=5) as sock:
        for kind, payload in debugstream.messages(sock):
            rec.take(kind, payload)
    rec.close()
    assert (rec.ticks, rec.frames) == (90, 3) and rec.meta == meta
    saved = sorted(p.name for p in (rec.dir / "frames").iterdir())
    assert saved == ["000000.jpg", "000030.jpg", "000060.jpg"]

    report = review.review(rec.dir)
    assert report["aim"]["changes_per_minute"] > 300
    assert report["getting_there"]["not_getting_closer"] >= 1
    assert report["closest_ball"]["aim_was_not_the_closest"] > 0  # ball 2 is 1 m farther than ball 1
    assert any("aim changed" in m["what"] and m["frame"] for m in report["moments"])
    assert (rec.dir / "review" / "map.png").exists()


def test_touching_balls_are_one_clump_and_a_strip_is_not():
    img = np.full((720, 1280, 3), 70, np.uint8)
    yellow = (30, 200, 240)
    cv2.circle(img, (300, 400), 20, yellow, -1)
    cv2.circle(img, (334, 400), 20, yellow, -1)  # two balls that touch
    cv2.rectangle(img, (600, 300), (900, 320), yellow, -1)  # tape
    off = ColorBallDetector(DetectorConfig()).blobs(img)
    on = ColorBallDetector(DetectorConfig(clump_colors="Y")).blobs(img)
    assert off == []
    assert len(on) == 1 and on[0].clump and abs(on[0].u - 317) < 2 and abs(on[0].v - 400) < 2
