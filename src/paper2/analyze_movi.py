"""Paper 2, RQ2 on MoVi round F (plan docs/analysis_plan_paper2.md v0.7-v0.8).

Does cross-view disagreement D = |theta_PG1 - theta_PG2| rank actions by MediaPipe-vs-mocap error?
MediaPipe 3D world angles (same space as RQ1); mocap joint centres with identical angle definitions.
Outputs (results/paper2/movi/): sync.csv, units.csv, rq2_primary.csv, rq2_within_action.csv, per_camera_error.csv
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.io as sio
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from angles import angle_at, fill_gaps, lowpass  # noqa: E402

# sensitivity analysis (plan): "--optimal-lag" uses the per-subject optimal lag for every subject
OPTIMAL = "--optimal-lag" in sys.argv
OUT = ROOT / "results" / "paper2" / ("movi_sens_optimal_lag" if OPTIMAL else "movi"); OUT.mkdir(parents=True, exist_ok=True)
SUBJ = [1, 2, 3, 4, 5, 8, 9]            # both PG1 and PG2 available (PG1 has no subject 6)
# plan v0.12 replication: identical code on every subject with PG1+PG2 MediaPipe output and a mocap file
REPL = "--replication" in sys.argv
# second-estimator check (docs/second_estimator_plan.md): RTMW3D with reference-free depth calibration, original 7 subjects
RTM3D = "--rtm3d" in sys.argv
if RTM3D:
    OUT = ROOT / "results" / "paper2" / "movi_rtm3d"; OUT.mkdir(parents=True, exist_ok=True)
MOCAP_DIRS = [ROOT / "data/movi/F_Subjects_1_45", ROOT / "data/movi/F_Subjects_46_90"]
if REPL:
    _mp = ROOT / "results/paper2/mediapipe_movi/full"
    SUBJ = sorted(s for s in range(1, 91)
                  if all((_mp / f"F_PG{c}_Subject_{s}_L.npz").exists() for c in (1, 2))
                  and any((d / f"F_v3d_Subject_{s}.mat").exists() for d in MOCAP_DIRS))
    OUT = ROOT / "results" / "paper2" / ("movi_replication_sens_optimal_lag" if OPTIMAL else "movi_replication")
    OUT.mkdir(parents=True, exist_ok=True)
LOWER = ["sitting_down", "cross_legged_sitting", "vertical_jumping", "jumping_jack", "kicking", "walking", "jogging",
         "running_in_spot", "sideways", "crawling"]
UPPER = ["hand_waving", "pointing", "throw/catch", "stretching", "scratching_head", "checking_watch", "phone_talking",
         "taking_photo", "crossarms", "hand_clapping"]
MPI = {"L": dict(sh=11, el=13, wr=15, hip=23, kn=25, an=27), "R": dict(sh=12, el=14, wr=16, hip=24, kn=26, an=28)}
RNG = np.random.default_rng(20261110)


def angles_from(get):
    """get(side, key) -> (T,3). Returns dict of per-frame angles averaged over L/R."""
    out = {}
    for name, fn in {
        "knee_flex": lambda s: 180 - angle_at(get(s, "hip"), get(s, "kn"), get(s, "an")),
        "hip_flex": lambda s: 180 - angle_at(get(s, "sh"), get(s, "hip"), get(s, "kn")),
        "sh_abd": lambda s: angle_at(get(s, "hip"), get(s, "sh"), get(s, "el")),
        "elbow_flex": lambda s: 180 - angle_at(get(s, "sh"), get(s, "el"), get(s, "wr")),
    }.items():
        out[name] = np.nanmean([fn("L"), fn("R")], axis=0)
    return out


def prep(x):
    return lowpass(fill_gaps(x, 5), fs=30.0, fc=6.0)


def mocap(s):
    mat = next(d / f"F_v3d_Subject_{s}.mat" for d in MOCAP_DIRS if (d / f"F_v3d_Subject_{s}.mat").exists())
    mv = sio.loadmat(mat, squeeze_me=True,
                     struct_as_record=False)[f"Subject_{s}_F"].move
    V = mv.virtualMarkerLocation.astype(float)
    V[(V == 0).all(-1)] = np.nan
    V[np.abs(V) > 1e8] = np.nan
    names = list(mv.markerName[67:])
    key = {"hip": "HIP", "kn": "KJC", "an": "AJC", "sh": "SJC", "el": "EJC", "wr": "WJC"}
    V30 = V[::4]                                                    # 120 -> 30 Hz at indices 4m
    J = {(sd, k): V30[:, names.index(f"{sd}{v}")].copy() for sd in "LR" for k, v in key.items()}
    # segment-length outliers (> 20 % from the subject median) -> NaN on both endpoints
    for sd in "LR":
        for a, b in [("hip", "kn"), ("kn", "an"), ("sh", "el"), ("el", "wr")]:
            L = np.linalg.norm(J[(sd, a)] - J[(sd, b)], axis=1)
            bad = np.abs(L - np.nanmedian(L)) > 0.2 * np.nanmedian(L)
            J[(sd, a)][bad] = np.nan; J[(sd, b)][bad] = np.nan
    ang = {k: prep(v) for k, v in angles_from(lambda sd, k: J[(sd, k)]).items()}
    acts = list(np.atleast_1d(mv.motions_list)); f30 = np.atleast_2d(mv.flags30)
    return ang, {a: (int(f30[i, 0]) - 1, int(f30[i, 1]) - 1) for i, a in enumerate(acts)}


def mediapipe(s, cam):
    src = "results/paper2/rtm3d_cal" if RTM3D else "results/paper2/mediapipe_movi/full"
    z = np.load(ROOT / f"{src}/F_PG{cam}_Subject_{s}_L.npz")
    W = z["world"]
    ang = {k: prep(v) for k, v in angles_from(lambda sd, k: W[:, MPI[sd][k]]).items()}
    return ang, ~np.isnan(z["img"][:, 0, 0])


def xcorr_lag(a, b, maxlag=10):
    best, br = 0, -np.inf
    for lag in range(-maxlag, maxlag + 1):
        x, y = (a[lag:], b[:len(b) - lag]) if lag >= 0 else (a[:lag], b[-lag:])
        n = min(len(x), len(y)); x, y = x[:n], y[:n]
        m = ~np.isnan(x) & ~np.isnan(y)
        r = np.corrcoef(x[m], y[m])[0, 1] if m.sum() > 30 else -np.inf
        if r > br:
            best, br = lag, r
    return best, br


def shift(x, lag):
    y = np.full_like(x, np.nan)
    if lag >= 0:
        y[:len(x) - lag] = x[lag:]
    else:
        y[-lag:] = x[:lag]
    return y


def fisher_mean(rs):
    rs = np.clip(np.asarray([r for r in rs if np.isfinite(r)]), -0.999, 0.999)
    return np.tanh(np.mean(np.arctanh(rs))) if len(rs) else np.nan


def main():
    sync, units = [], []
    skipped = []
    for s in SUBJ:
        try:
            ref, segs = mocap(s)
        except Exception as e:   # 2026-12-02: mocap files without usable virtual-marker names cannot give a reference
            skipped.append((s, type(e).__name__)); continue
        mp = {c: mediapipe(s, c) for c in (1, 2)}
        lag, r = xcorr_lag(mp[1][0]["knee_flex"], ref["knee_flex"])
        use = lag if (OPTIMAL or abs(lag) > 2) else 0  # decision rule fixed in plan v0.7
        sync.append(dict(subject=s, lag_pg1=lag, r=r, lag_used=use, n_mocap30=len(ref["knee_flex"]),
                         n_video=len(mp[1][0]["knee_flex"])))
        for act, (a, b) in segs.items():
            group = "lower" if act in LOWER else ("upper" if act in UPPER else None)
            if group is None:
                continue
            angs = ["knee_flex", "hip_flex"] if group == "lower" else ["sh_abd", "elbow_flex"]
            row = dict(subject=s, action=act, group=group, start=a, end=b)
            for c in (1, 2):
                det = mp[c][1][a:b + 1]
                row[f"valid_pg{c}"] = det.mean() if len(det) else 0.0
            for ang in angs:
                rr = ref[ang][a:b + 1]
                row[f"{ang}_ref_peak"] = np.nanmax(rr) if np.isfinite(rr).mean() >= 0.8 else np.nan
                row[f"{ang}_ref_rom"] = (np.nanmax(rr) - np.nanmin(rr)) if np.isfinite(rr).mean() >= 0.8 else np.nan
                for c in (1, 2):
                    x = shift(mp[c][0][ang], use)[a:b + 1]
                    ok = np.isfinite(x).mean() >= 0.8 and row[f"valid_pg{c}"] >= 0.8
                    row[f"{ang}_pg{c}_peak"] = np.nanmax(x) if ok else np.nan
                    row[f"{ang}_pg{c}_rom"] = (np.nanmax(x) - np.nanmin(x)) if ok else np.nan
            units.append(row)
    sync, u = pd.DataFrame(sync), pd.DataFrame(units)
    print('skipped (no usable mocap markers):', skipped)
    sync.to_csv(OUT / "sync.csv", index=False); u.to_csv(OUT / "units.csv", index=False)

    prim, within, percam = [], [], []
    for ang, grp in [("knee_flex", "lower"), ("hip_flex", "lower"), ("sh_abd", "upper"), ("elbow_flex", "upper")]:
        d = u[u.group == grp].copy()
        d["D"] = (d[f"{ang}_pg1_peak"] - d[f"{ang}_pg2_peak"]).abs()
        d["E1"] = (d[f"{ang}_pg1_peak"] - d[f"{ang}_ref_peak"]).abs()
        d["E2"] = (d[f"{ang}_pg2_peak"] - d[f"{ang}_ref_peak"]).abs()
        d["Ebar"] = (d.E1 + d.E2) / 2
        d = d.dropna(subset=["D", "Ebar"])
        for c in (1, 2):
            percam.append(dict(angle=ang, camera=f"PG{c}", n=len(d), mae=d.groupby("subject")[f"E{c}"].mean().mean(),
                               bias=(d[f"{ang}_pg{c}_peak"] - d[f"{ang}_ref_peak"]).groupby(d.subject).mean().mean()))

        # per-subject Spearman rho computed once; participant bootstrap resamples these (identical estimator)
        rhos = np.array([spearmanr(g.D, g.Ebar).statistic for _, g in d.groupby("subject") if len(g) >= 4], float)
        rhos = rhos[np.isfinite(rhos)]
        rho = fisher_mean(rhos)
        z = np.arctanh(np.clip(rhos, -0.999, 0.999))
        idx = RNG.integers(0, len(z), size=(10_000, len(z)))
        boots = np.tanh(z[idx].mean(axis=1))
        lab = (d.Ebar > 10).astype(int)
        auc = roc_auc_score(lab, d.D) if lab.nunique() > 1 else np.nan
        prim.append(dict(angle=ang, primary=ang == "knee_flex", n_units=len(d), n_subjects=d.subject.nunique(),
                         rho_within_subject=rho, rho_lo=np.nanpercentile(boots, 2.5), rho_hi=np.nanpercentile(boots, 97.5),
                         auc_D_for_Ebar_gt10=auc, prevalence_Ebar_gt10=lab.mean(),
                         median_D=d.D.median(), median_Ebar=d.Ebar.median()))
        for act, g in d.groupby("action"):
            if len(g) >= 4:
                within.append(dict(angle=ang, action=act, n=len(g), rho=spearmanr(g.D, g.Ebar).statistic))
    w = pd.DataFrame(within)
    if len(w):
        pooled = w.groupby("angle").rho.apply(fisher_mean).rename("rho_within_action_pooled")
        pd.DataFrame(prim).merge(pooled, left_on="angle", right_index=True, how="left").to_csv(OUT / "rq2_primary.csv", index=False)
    else:
        pd.DataFrame(prim).to_csv(OUT / "rq2_primary.csv", index=False)
    w.to_csv(OUT / "rq2_within_action.csv", index=False)
    pd.DataFrame(percam).to_csv(OUT / "per_camera_error.csv", index=False)
    print("sync:", sync[["subject", "lag_pg1", "r", "lag_used"]].round(3).to_dict("records"))
    print(f"units: {len(u)}")


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    main()
