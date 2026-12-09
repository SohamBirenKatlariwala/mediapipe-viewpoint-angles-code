"""RQ1 view dependence, as specified in plan v0.1: mean |theta_i - theta_j| per camera pair,
tabulated by the two cameras' viewing angles (pairwise; no 'mean of others' contamination)."""
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parents[2]; OUT = ROOT / "results" / "paper2"
ANG = {"ex6": ["knee_flex", "hip_flex", "trunk_tilt"], "ex1": ["sh_abd", "elbow_flex"], "ex7": ["sh_ext", "elbow_flex", "sh_hse"]}
VIEW = {1: lambda o: -o, 2: lambda o: 45 - o, 3: lambda o: 90 - o}
df = pd.read_csv(OUT / "reps_d1.csv"); rows = []
for ex, angs in ANG.items():
    d = df[df.ex == ex]
    for a in angs:
        w = d.pivot_table(index=["person", "video_id", "rep", "orientation"], columns="cam", values=f"{a}_peak")
        o = w.index.get_level_values("orientation")
        for i, j in [(1, 2), (1, 3), (2, 3)]:
            s = pd.DataFrame({"o": o, "absd": (w[i] - w[j]).abs().values, "person": w.index.get_level_values("person")})
            for oo, g in s.groupby("o"):
                rows.append(dict(ex=ex, angle=a, cam_i=i, cam_j=j, orientation=oo, view_i=VIEW[i](oo), view_j=VIEW[j](oo),
                                 mean_absd=g.absd.mean(), n=len(g), n_persons=g.person.nunique()))
t = pd.DataFrame(rows); t.to_csv(OUT / "rq1_pairwise_view.csv", index=False)
for ex, a in [("ex6", "knee_flex"), ("ex1", "sh_abd"), ("ex7", "sh_ext")]:
    x = t[(t.ex == ex) & (t.angle == a)]
    print(ex, a); print(x.pivot_table(index=["cam_i", "cam_j"], columns="orientation", values="mean_absd").round(1).to_string())
