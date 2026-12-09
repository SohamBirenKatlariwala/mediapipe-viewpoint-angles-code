"""Paper 2, D1 (REHAB26-ViewAngles): per-frame 3D angles -> per-repetition x camera table.

Follows docs/analysis_plan_paper2.md v0.3:
- 3D world landmarks only; all-zero rows -> NaN
- gaps <= 5 frames linearly filled; 4th-order zero-lag Butterworth 6 Hz (fs = 30)
- rep valid for a camera if >= 80 % of its frames are valid
Output: results/paper2/reps_d1.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from angles import angle_at, joint_angles, fill_gaps, lowpass, MP  # noqa: E402

D = ROOT / "data" / "rehab26-viewangles"
OUT = ROOT / "results" / "paper2"
CAMS = [1, 2, 3]

# MediaPipe indices
NOSE, LSH, RSH, REL, RWR, LHIP, RHIP = 0, 11, 12, 14, 16, 23, 24

# Angles analysed per exercise; first one is the pre-defined primary angle
ANGLES = {
    "ex6": ["knee_flex", "hip_flex", "trunk_tilt"],
    "ex1": ["sh_abd", "elbow_flex"],
    "ex7": ["sh_ext", "elbow_flex", "sh_hse"],
}
# landmarks whose visibility is averaged for the single-view visibility flag
VIS_LM = {"ex6": [23, 24, 25, 26, 27, 28], "ex1": [12, 14, 16, 24], "ex7": [12, 14, 16, 24]}


def load3d(ex, p, c):
    a = np.load(D / "mediapipe" / ex / f"{ex}_{p}_cam{c}_3d.npy").astype(float)
    zero = np.abs(a[:, :, :3]).sum((1, 2)) == 0
    a[zero] = np.nan
    return a


def unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def frame_angles(ex, a):
    P = a[:, :, :3]
    out = {}
    midhip = (P[:, LHIP] + P[:, RHIP]) / 2
    midsh = (P[:, LSH] + P[:, RSH]) / 2
    if ex == "ex6":
        L, R = joint_angles(P, MP, "L"), joint_angles(P, MP, "R")
        out["knee_flex"] = (L["knee_flex"] + R["knee_flex"]) / 2
        out["hip_flex"] = (L["hip_flex"] + R["hip_flex"]) / 2
        # lateral tilt: atan2(t.m, -t_y); t mid-hip->mid-shoulder, m horizontal unit L->R hip
        t = midsh - midhip
        m = P[:, RHIP] - P[:, LHIP]
        m[:, 1] = 0.0
        m = unit(m)
        out["trunk_tilt"] = np.degrees(np.arctan2(np.sum(t * m, -1), -t[:, 1]))
    else:
        out["elbow_flex"] = 180.0 - angle_at(P[:, RSH], P[:, REL], P[:, RWR])
        if ex == "ex1":
            out["sh_abd"] = angle_at(P[:, RHIP], P[:, RSH], P[:, REL])
        else:
            up = unit(midsh - midhip)
            side = P[:, RHIP] - P[:, LHIP]
            side = unit(side - np.sum(side * up, -1, keepdims=True) * up)
            ant = np.cross(up, side)
            # orient 'anterior' with the nose (sequence-level sign)
            s = np.nanmean(np.sum((P[:, NOSE] - midsh) * ant, -1))
            if s < 0:
                ant = -ant
            e = P[:, REL] - P[:, RSH]
            out["sh_ext"] = np.degrees(np.arctan2(-np.sum(e * ant, -1), -np.sum(e * up, -1)))
            out["sh_hse"] = angle_at(P[:, RHIP], P[:, RSH], P[:, REL])
    return {k: lowpass(fill_gaps(v)) for k, v in out.items()}, a[:, :, 3]


def hip_yaw_view(a):
    """Estimated viewing angle (deg) from the left->right hip line (RQ4, primary) and shoulder line."""
    P = a[:, :, :3]
    res = {}
    for name, (l, r) in {"hip": (LHIP, RHIP), "sh": (LSH, RSH)}.items():
        v = P[:, r] - P[:, l]
        ang = np.degrees(np.arctan2(v[:, 2], v[:, 0])) - 180.0
        res[name] = (ang + 180.0) % 360.0 - 180.0
    return res


def circ_median_deg(x):
    x = x[~np.isnan(x)]
    if len(x) == 0:
        return np.nan
    m = np.degrees(np.angle(np.mean(np.exp(1j * np.radians(x)))))
    d = (x - m + 180) % 360 - 180
    return m + np.median(d)


def main():
    seg = pd.read_csv(D / "raw" / "Segmentation.csv", sep=";",
                      dtype={"error_description": str, "additional_errors": str})
    seg["ex"] = "ex" + seg["exercise_id"].astype(str)
    seg["person"] = seg["video_id"].str.split("_").str[1]
    rows = []
    for (ex, p), g in seg.groupby(["ex", "person"]):
        for c in CAMS:
            a = load3d(ex, p, c)
            ang, vis = frame_angles(ex, a)
            yaw = hip_yaw_view(a)
            n = len(a)
            for _, r in g.iterrows():
                f0, f1 = int(r.first_frame), int(r.last_frame) + 1
                o = int(r.person_orientation)
                row = dict(ex=ex, person=p, cam=c, video_id=r.video_id, rep=int(r.repetition_number),
                           orientation=o, view=-o if c == 1 else (45 - o if c == 2 else 90 - o),
                           first=f0, last=f1 - 1, duration_s=(f1 - f0) / 30.0,
                           incorrect=int(r.correctness_score == 5), error=r.error_description)
                prim = ang[ANGLES[ex][0]][f0:min(f1, n)]
                row["valid_frac"] = np.mean(~np.isnan(prim)) * len(prim) / (f1 - f0) if len(prim) else 0.0
                row["vis_mean"] = np.nanmean(vis[f0:f1][:, VIS_LM[ex]])
                for k, v in ang.items():
                    s = v[f0:f1]
                    if k == "trunk_tilt":
                        row[f"{k}_peak"] = np.nanmax(np.abs(s))
                    else:
                        row[f"{k}_peak"] = np.nanmax(s)
                    row[f"{k}_min"] = np.nanmin(s)
                    row[f"{k}_rom"] = np.nanmax(s) - np.nanmin(s)
                    row[f"{k}_mean"] = np.nanmean(s)
                row["est_view_hip"] = circ_median_deg(yaw["hip"][f0:f1])
                row["est_view_sh"] = circ_median_deg(yaw["sh"][f0:f1])
                rows.append(row)
    df = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "reps_d1.csv", index=False)
    print(df.shape, "rows;", (df.valid_frac < 0.8).sum(), "rep x cam below 80 % valid")
    print(df.groupby("ex").size())


if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    main()
