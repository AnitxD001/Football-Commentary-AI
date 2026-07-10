"""
Generates a short synthetic 'football' clip (green pitch, moving colored
blobs as players, a white circle as the ball) purely so the pipeline can be
smoke-tested end to end without a real highlight clip. YOLO won't detect
cartoon blobs as 'person'/'sports ball' well - this is only useful for
testing VideoInputEngine + the plumbing, not detection accuracy. Real
accuracy validation needs football_test.mp4.
"""
import cv2
import numpy as np
import random

W, H, FPS, SECONDS = 640, 360, 25, 6

out = cv2.VideoWriter("tests/synthetic_test.mp4", cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))

random.seed(0)
players = [{"x": random.randint(50, W - 50), "y": random.randint(50, H - 50),
            "dx": random.uniform(-3, 3), "dy": random.uniform(-2, 2),
            "color": (0, 0, 200) if i < 6 else (200, 0, 0)} for i in range(12)]
ball = {"x": W // 2, "y": H // 2, "dx": 4.0, "dy": 2.0}

for f in range(FPS * SECONDS):
    img = np.full((H, W, 3), (40, 130, 40), dtype=np.uint8)  # green pitch
    cv2.rectangle(img, (10, 10), (W - 10, H - 10), (255, 255, 255), 2)

    for p in players:
        p["x"] += p["dx"]; p["y"] += p["dy"]
        if p["x"] < 20 or p["x"] > W - 20: p["dx"] *= -1
        if p["y"] < 20 or p["y"] > H - 20: p["dy"] *= -1
        cv2.circle(img, (int(p["x"]), int(p["y"])), 10, p["color"], -1)

    ball["x"] += ball["dx"]; ball["y"] += ball["dy"]
    if ball["x"] < 20 or ball["x"] > W - 20: ball["dx"] *= -1
    if ball["y"] < 20 or ball["y"] > H - 20: ball["dy"] *= -1
    cv2.circle(img, (int(ball["x"]), int(ball["y"])), 6, (255, 255, 255), -1)

    out.write(img)

out.release()
print("Wrote tests/synthetic_test.mp4")
