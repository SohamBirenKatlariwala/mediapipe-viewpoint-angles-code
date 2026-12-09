"""Paper 2: find the offset between REHAB26 video frames and the dataset's MediaPipe 2D landmark index (cam1 video has
178 more frames than landmarks). Runs MediaPipe (image mode) on candidate video frames and compares with the stored 2D.
Prints the mean landmark distance (normalised units) per candidate offset."""
import sys
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
D = ROOT / "data" / "rehab26-viewangles"
opts = mp.tasks.vision.PoseLandmarkerOptions(base_options=mp.tasks.BaseOptions(model_asset_path=str(ROOT / "models" / "pose_landmarker_full.task")),
                                             running_mode=mp.tasks.vision.RunningMode.IMAGE)
det = mp.tasks.vision.PoseLandmarker.create_from_options(opts)


def detect(video, fi):
    c = cv2.VideoCapture(str(video)); c.set(cv2.CAP_PROP_POS_FRAMES, fi); ok, fr = c.read(); c.release()
    r = det.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)))
    return np.array([[l.x, l.y] for l in r.pose_landmarks[0]]) if r.pose_landmarks else None


cam = int(sys.argv[1]) if len(sys.argv) > 1 else 1
a = np.load(D / "mediapipe" / "ex6" / f"ex6_Honza_cam{cam}_2d.npy")
video = D / "videos_subset" / f"ex6_Honza_cam{cam}.mp4"
n_vid = int(cv2.VideoCapture(str(video)).get(cv2.CAP_PROP_FRAME_COUNT)); diff = n_vid - len(a)
for li in (3000, 9000):
    res = []
    for k in sorted({0, diff, diff // 2} | set(range(diff - 3, diff + 4)) | {1, 2, -1} - {-1}):
        L = detect(video, li + k)
        if L is not None:
            res.append((k, float(np.mean(np.linalg.norm(L - a[li, :, :2], axis=1)))))
    res.sort(key=lambda x: x[1])
    print(f"cam{cam} landmark frame {li}: best offsets", [(k, round(d, 4)) for k, d in res[:4]])
