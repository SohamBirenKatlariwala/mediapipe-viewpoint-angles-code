"""Paper 2, exploratory analysis 2A (added 2026-11-17 after internal review; plan v0.11).

Linear mixed model of pairwise cross-camera disagreement for each exercise's primary angle (REHAB26):
  |peak_i - peak_j| ~ max|view| (per 10 deg) + 90-deg separation + min visibility (per 0.1)
                      [+ occluded, arm exercises only] + (1 | participant)
max|view|: the more oblique of the two cameras (0 = frontal, 90 = profile).
occluded: either camera sees the side opposite the exercising (right) arm, defined as view < -45 deg
(view sign as in the dataset geometry; disclosed as informed by the descriptive pairwise figure).
REML fit; Wald 95% CIs. Unit: repetition x camera pair (5 participants).
Output: results/paper2/mixed_disagreement.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

ROOT = Path(__file__).resolve().parents[2]
R = ROOT / "results" / "paper2"
PRIM = {"ex6": "knee_flex", "ex1": "sh_abd", "ex7": "sh_ext"}
NAME = {"ex6": "squat knee flexion", "ex1": "arm-abduction shoulder abduction", "ex7": "shoulder extension"}

reps = pd.read_csv(R / "reps_d1.csv")
rows = []
for ex, ang in PRIM.items():
    d = reps[reps.ex == ex]
    w = d.pivot_table(index=["person", "video_id", "rep", "orientation"], columns="cam",
                      values=[f"{ang}_peak", "view", "vis_mean"]).reset_index()
    pairs = []
    for i, j in [(1, 2), (1, 3), (2, 3)]:
        pr = pd.DataFrame({
            "person": w["person"], "dis": (w[(f"{ang}_peak", i)] - w[(f"{ang}_peak", j)]).abs(),
            "max_view10": np.maximum(w[("view", i)].abs(), w[("view", j)].abs()) / 10.0,
            "sep90": float(abs((j - i)) == 2),
            "min_vis01": np.minimum(w[("vis_mean", i)], w[("vis_mean", j)]) / 0.1,
            "occluded": ((w[("view", i)] < -45) | (w[("view", j)] < -45)).astype(float)})
        pairs.append(pr)
    P = pd.concat(pairs).dropna()
    occ = " + occluded" if ex != "ex6" else ""
    # 'with_visibility' was fitted first; occlusion and visibility proved collinear, so a geometry-only
    # model (camera obliquity, separation, occlusion) is reported alongside it. Both are exploratory.
    for spec, f in [("with_visibility", "dis ~ max_view10 + sep90 + min_vis01" + occ),
                    ("geometry_only", "dis ~ max_view10 + sep90" + occ)]:
        m = smf.mixedlm(f, P, groups=P["person"]).fit(reml=True)
        ci = m.conf_int()
        for k in m.fe_params.index:
            rows.append(dict(model=spec, exercise=NAME[ex], n_pairs=len(P), term=k, coef=m.fe_params[k],
                             lo=ci.loc[k, 0], hi=ci.loc[k, 1]))
        rows.append(dict(model=spec, exercise=NAME[ex], n_pairs=len(P), term="participant SD",
                         coef=float(np.sqrt(m.cov_re.iloc[0, 0])), lo=np.nan, hi=np.nan))
    if ex != "ex6":
        rows.append(dict(model="corr", exercise=NAME[ex], n_pairs=len(P), term="corr(occluded, min_vis)",
                         coef=float(np.corrcoef(P.occluded, P.min_vis01)[0, 1]), lo=np.nan, hi=np.nan))
out = pd.DataFrame(rows)
out.to_csv(R / "mixed_disagreement.csv", index=False)
print(out.round(2).to_string())
