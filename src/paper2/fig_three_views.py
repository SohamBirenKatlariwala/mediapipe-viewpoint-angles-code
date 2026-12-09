"""Paper 2, figure: one squat seen by three synchronised cameras (REHAB26-ViewAngles; MediaPipe world landmarks only,
no video frames). The repetition is chosen objectively as the valid three-camera squat repetition whose cross-camera
range of peak knee flexion is the median of all such repetitions.
(a) Each camera's 3D skeleton at its own peak knee flexion, rotated into a common body frame (hip axis -> lateral,
    trunk -> vertical) and shown from the side; (b) knee-flexion time series of the repetition from each camera.
Output: figures/paper2/fig5_three_views.pdf/png"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "src" / "paper2"))
import build_reps as B  # noqa: E402

FIG = ROOT / "figures" / "paper2"
EDGES = [(11, 12), (11, 23), (12, 24), (23, 24), (23, 25), (25, 27), (24, 26), (26, 28), (11, 13), (13, 15), (12, 14), (14, 16)]
COL = {1: "#2b6cb0", 2: "#e07b39", 3: "#2f855a"}

r = pd.read_csv(ROOT / "results" / "paper2" / "reps_d1.csv")
s = r[(r.ex == "ex6") & (r.valid_frac >= 0.8)]
key = ["person", "orientation", "rep"]
g = s.groupby(key).filter(lambda x: x.cam.nunique() == 3)
rng = g.groupby(key).knee_flex_peak.agg(lambda x: x.max() - x.min()).rename("range").reset_index()
pick = rng.iloc[(rng["range"] - rng["range"].median()).abs().argsort().iloc[0]]
reps = g.merge(pick[key].to_frame().T, on=key)
print("example:", dict(pick), "\n", reps[["cam", "view", "knee_flex_peak"]].to_string())


def body_frame(P):
    """Rotate so mid-hip is the origin, hip axis is +z (lateral), trunk is +y (up); x = anterior."""
    mh = (P[23] + P[24]) / 2; ms = (P[11] + P[12]) / 2
    up = B.unit(ms - mh); lat = P[24] - P[23]; lat = B.unit(lat - np.dot(lat, up) * up); ant = np.cross(up, lat)
    if np.dot(P[0] - ms, ant) < 0:
        ant = -ant; lat = -lat
    R = np.stack([ant, up, lat]); return (P - mh) @ R.T


fig, (a1, a2) = plt.subplots(1, 2, figsize=(3.5, 1.6), gridspec_kw=dict(width_ratios=[1, 1.35]))
for _, rr in reps.sort_values("cam").iterrows():
    a3 = B.load3d("ex6", rr.person, int(rr.cam)); ang, _ = B.frame_angles("ex6", a3)
    k = ang["knee_flex"][int(rr["first"]):int(rr["last"]) + 1]
    pk = int(rr["first"]) + int(np.nanargmax(k))
    P = body_frame(a3[pk, :, :3]); P[:, 1] = -P[:, 1] if np.nanmean(P[[27, 28], 1]) > 0 else P[:, 1]
    for i, j in EDGES:
        a1.plot([P[i, 0], P[j, 0]], [P[i, 1], P[j, 1]], color=COL[int(rr.cam)], lw=1.2, alpha=0.85)
    lab = f"cam {int(rr.cam)} ({rr['view']}°): {np.nanmax(k):.0f}°"
    a2.plot(np.arange(len(k)) / 30.0, k, color=COL[int(rr.cam)], lw=1.0, label=lab)
a1.set_aspect("equal"); a1.axis("off"); a1.set_title("(a) Peak pose, side view", fontsize=6.5, pad=2)
a2.set_xlabel("Time (s)", fontsize=6); a2.set_ylabel("Knee flexion (°)", fontsize=6); a2.tick_params(labelsize=5.5)
a2.set_ylim(top=a2.get_ylim()[1] + 32)
a2.legend(fontsize=5.2, frameon=False, loc="upper left", title="camera (view): peak", title_fontsize=5.2)
a2.set_title("(b) Same squat, three cameras", fontsize=6.5, pad=2)
fig.tight_layout(pad=0.2, w_pad=0.5)
fig.savefig(FIG / "fig5_three_views.pdf"); fig.savefig(FIG / "fig5_three_views.png", dpi=300)
print("figure written")

# --- real-frame version (2026-11-29): each camera's own video frame at its peak knee flexion, with the dataset's
#     MediaPipe 2D landmarks drawn (stored landmark index = video frame index; checked in align_check.py), face lightly
#     blurred. Clips fetched from the official Zenodo record (src/paper2/fetch_rehab26_clips.py). ---
import cv2  # noqa: E402
VID = ROOT / "data" / "rehab26-viewangles" / "videos_subset"
frames, traces = [], []
for _, rr in reps.sort_values("cam").iterrows():
    c = int(rr.cam)
    a3 = B.load3d("ex6", rr.person, c); ang, _ = B.frame_angles("ex6", a3)
    k = ang["knee_flex"][int(rr["first"]):int(rr["last"]) + 1]; pk = int(rr["first"]) + int(np.nanargmax(k))
    L2 = np.load(ROOT / "data" / "rehab26-viewangles" / "mediapipe" / "ex6" / f"ex6_{rr.person}_cam{c}_2d.npy")[pk]
    cap = cv2.VideoCapture(str(VID / f"ex6_{rr.person}_cam{c}.mp4")); cap.set(cv2.CAP_PROP_POS_FRAMES, pk); _, fr = cap.read(); cap.release()
    H, W = fr.shape[:2]; P = L2[:, :2] * [W, H]
    face = P[:11]; s_ = max(np.ptp(face[:, 0]), np.ptp(face[:, 1]), 20)
    x0, x1 = int(face[:, 0].min() - 0.9 * s_), int(face[:, 0].max() + 0.9 * s_); y0, y1 = int(face[:, 1].min() - 1.3 * s_), int(face[:, 1].max() + 0.8 * s_)
    fr[max(y0, 0):y1, max(x0, 0):x1] = cv2.GaussianBlur(fr[max(y0, 0):y1, max(x0, 0):x1], (0, 0), 6)
    for i, j in EDGES + [(27, 31), (28, 32)]:
        cv2.line(fr, tuple(np.int32(P[i])), tuple(np.int32(P[j])), (255, 255, 255), 5, cv2.LINE_AA)
    for j in range(11, 33):
        cv2.circle(fr, tuple(np.int32(P[j])), 8, (40, 90, 220), -1, cv2.LINE_AA)
    pts = P[11:33]; cx, cy = pts[:, 0].mean(), pts[:, 1].mean(); half = 0.75 * np.ptp(pts[:, 1])
    crop = fr[int(max(cy - half, 0)):int(min(cy + half, H)), int(max(cx - 0.8 * half, 0)):int(min(cx + 0.8 * half, W))]
    frames.append((c, rr["view"], np.nanmax(k), cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)))
    cv2.imwrite(str(FIG / f"thumb_cam{c}.jpg"), cv2.resize(crop, (260, int(260 * crop.shape[0] / crop.shape[1]))), [cv2.IMWRITE_JPEG_QUALITY, 88])
    traces.append((c, rr["view"], k))
fig = plt.figure(figsize=(3.5, 1.75))
gs = fig.add_gridspec(1, 4, width_ratios=[0.62, 0.62, 0.62, 1.55], wspace=0.06)
for n, (c, view, pkv, im) in enumerate(frames):
    ax = fig.add_subplot(gs[0, n]); ax.imshow(im); ax.axis("off")
    ax.set_title(f"cam {c} ({view}°)\npeak {pkv:.0f}°", fontsize=5.6, pad=2, color=COL[c])
ax = fig.add_subplot(gs[0, 3])
for c, view, k in traces:
    ax.plot(np.arange(len(k)) / 30.0, k, color=COL[c], lw=1.0, label=f"cam {c}")
ax.set_xlabel("Time (s)", fontsize=6); ax.set_ylabel("Knee flexion (°)", fontsize=6, labelpad=1); ax.tick_params(labelsize=5.5)
ax.yaxis.set_label_position("right"); ax.yaxis.tick_right()
ax.legend(fontsize=5.2, frameon=False, loc="upper left")
fig.subplots_adjust(left=0.01, right=0.9, top=0.82, bottom=0.2)
fig.savefig(FIG / "fig5_three_views_real.pdf"); fig.savefig(FIG / "fig5_three_views_real.png", dpi=300)
print("real-frame figure written")
