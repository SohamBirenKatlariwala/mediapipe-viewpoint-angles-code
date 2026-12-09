"""Paper 2, D1 pre-specified sensitivity analysis (plan v0.1/v0.2): RQ1 with per-recording optimal lag.

For each exercise x person, the lag of camera 2 and camera 3 relative to camera 1 is the best lag
(|lag| <= 10 frames, Pearson r) of the plan's sync signal:
  ex6 knee flexion (mean of legs), ex1 right shoulder abduction, ex7 3D right-wrist height relative to mid-hip.
Convention: lag L means camera j's frame t+L matches camera 1's frame t, so camera j's rep window is shifted by +L.
RQ1 ICC(A,1), SEM and MDC95 are then recomputed for every angle. Output: results/paper2/rq1_reliability_lagcorrected.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).parent))
from angles import fill_gaps, lowpass  # noqa: E402
from build_reps import ANGLES, D, load3d, frame_angles, RWR, LHIP, RHIP  # noqa: E402
from analyze_d1 import icc_a1, boot_persons  # noqa: E402

OUT = ROOT / "results" / "paper2"
LAGS = np.arange(-10, 11)


def sync_signal(ex, a, ang):
    if ex == "ex6":
        return ang["knee_flex"]
    if ex == "ex1":
        return ang["sh_abd"]
    P = a[:, :, :3]
    return lowpass(fill_gaps(P[:, RWR, 1] - (P[:, LHIP, 1] + P[:, RHIP, 1]) / 2))


def corr_at(x, y, L):
    if L >= 0:
        xs, ys = x[: len(x) - L] if L else x, y[L:]
    else:
        xs, ys = x[-L:], y[: len(y) + L]
    n = min(len(xs), len(ys))
    xs, ys = xs[:n], ys[:n]
    ok = ~np.isnan(xs) & ~np.isnan(ys)
    return np.corrcoef(xs[ok], ys[ok])[0, 1] if ok.sum() > 30 else np.nan


def main():
    seg = pd.read_csv(D / "raw" / "Segmentation.csv", sep=";", dtype={"error_description": str, "additional_errors": str})
    seg["ex"] = "ex" + seg["exercise_id"].astype(str)
    seg["person"] = seg["video_id"].str.split("_").str[1]
    rows, lagrows = [], []
    for (ex, p), g in seg.groupby(["ex", "person"]):
        data = {}
        for c in [1, 2, 3]:
            a = load3d(ex, p, c)
            ang, _ = frame_angles(ex, a)
            data[c] = (ang, sync_signal(ex, a, ang))
        lag = {1: 0}
        for c in [2, 3]:
            r = np.array([corr_at(data[1][1], data[c][1], L) for L in LAGS])
            lag[c] = int(LAGS[np.nanargmax(r)])
            lagrows.append(dict(ex=ex, person=p, cam=c, lag=lag[c], r=np.nanmax(r)))
        for c in [1, 2, 3]:
            ang = data[c][0]
            n = len(next(iter(ang.values())))
            for _, r in g.iterrows():
                f0 = max(0, int(r.first_frame) + lag[c])
                f1 = min(n, int(r.last_frame) + 1 + lag[c])
                row = dict(ex=ex, person=p, cam=c, video_id=r.video_id, rep=int(r.repetition_number),
                           orientation=int(r.person_orientation))
                for k, v in ang.items():
                    s = v[f0:f1]
                    row[f"{k}_peak"] = np.nanmax(np.abs(s)) if k == "trunk_tilt" else np.nanmax(s)
                rows.append(row)
    df = pd.DataFrame(rows)
    L = pd.DataFrame(lagrows)
    print("lags relative to cam1:", L.lag.value_counts().sort_index().to_dict())
    res = []
    for ex, angs in ANGLES.items():
        d = df[df.ex == ex]
        for ang in angs:
            w = d.pivot_table(index=["person", "video_id", "rep", "orientation"], columns="cam", values=f"{ang}_peak")
            persons = w.index.get_level_values("person").unique()
            stack = lambda ps: np.vstack([w.xs(q, level="person").values for q in ps])
            sem = lambda Y: np.sqrt(np.nanmean(np.nanvar(Y, axis=1, ddof=1)))
            r = dict(ex=ex, angle=ang, primary=ang == angs[0], n_reps=len(w), icc=icc_a1(w.values), sem=sem(w.values))
            r["icc_lo"], r["icc_hi"] = boot_persons(persons, lambda ps: icc_a1(stack(ps)), nboot=2000)
            r["mdc95"] = 1.96 * np.sqrt(2) * r["sem"]
            res.append(r)
    R = pd.DataFrame(res)
    R.to_csv(OUT / "rq1_reliability_lagcorrected.csv", index=False)
    L.to_csv(OUT / "d1_recording_lags.csv", index=False)
    print(R.round(3).to_string())


if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    main()
