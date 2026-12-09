"""Paper 2 figures: cross-camera agreement (REHAB26), orientation estimation, disagreement vs error (MoVi), abstention.
Outputs: figures/paper2/fig{2..5}_*.pdf/.png
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from figstyle import AQUA, BLUE, INK, INK2, MUTED, ORANGE, W1, W2, label_box, save  # noqa: E402

R = ROOT / "results" / "paper2"; OUT = ROOT / "figures" / "paper2"
EXN = {"ex6": "Squat: knee flexion", "ex1": "Arm abduction: shoulder abd.", "ex7": "Shoulder ext.: extension"}
PRIM = {"ex6": "knee_flex", "ex1": "sh_abd", "ex7": "sh_ext"}
PAIRS = {(1, 2): (BLUE, "o", "-", "cam 1 vs cam 2 (45° apart)"), (1, 3): (ORANGE, "s", "-", "cam 1 vs cam 3 (90° apart)"),
         (2, 3): (AQUA, "^", (0, (3, 1.5)), "cam 2 vs cam 3 (45° apart)")}


def fig2_pairwise():
    d = pd.read_csv(R / "rq1_pairwise_view.csv")
    fig, axs = plt.subplots(1, 3, figsize=(W2, 2.2), sharex=True)
    for ax, ex in zip(axs, ["ex6", "ex1", "ex7"]):
        x = d[(d.ex == ex) & (d.angle == PRIM[ex])]
        for (i, j), (c, mk, ls, lab) in PAIRS.items():
            g = x[(x.cam_i == i) & (x.cam_j == j)].sort_values("orientation")
            ax.plot(g.orientation, g.mean_absd, color=c, marker=mk, ms=3.5, ls=ls, lw=1.3, label=lab, mec="white", mew=0.5)
        if ex == "ex1":
            ax.axvspan(57, 92, color="#f0efec", zorder=0)
            ax.text(74, ax.get_ylim()[1] * 0.92, "cam 1 sees the\nnon-moving side", ha="center", va="top", fontsize=6.5, color=INK2)
        ax.set_title(EXN[ex])
    axs[0].set_ylabel("|Δ peak| between cameras (°)")
    fig.supxlabel("Participant orientation (°; 0 = facing camera 1, 90 = facing camera 3)", fontsize=8, color=INK2, y=0.1)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, bbox_to_anchor=(0.5, -0.02))
    fig.subplots_adjust(bottom=0.27, wspace=0.28)
    save(fig, OUT, "fig2_pairwise_disagreement")


def fig3_orientation():
    r = pd.read_csv(R / "reps_d1.csv")
    err = (r.est_view_hip - r.view + 180) % 360 - 180
    fig, axs = plt.subplots(1, 2, figsize=(W1, 1.95))
    ax = axs[0]
    ax.scatter(r.view, r.view + err, s=3, color=BLUE, alpha=0.25, lw=0)
    ax.plot([-90, 90], [-90, 90], color=INK, lw=0.9)
    ax.set_xlabel("Nominal view (°)"); ax.set_ylabel("Hip-line estimate (°)")
    ax.set_title("Estimate vs nominal"); ax.set_xlim(-95, 95); ax.set_ylim(-110, 110)
    o = pd.read_csv(R / "rq4_orientation.csv"); o = o[o.abs_view_bin.notna()]
    ax = axs[1]
    for est, c, mk, lab in (("est_view_hip", BLUE, "o", "Hip line (primary)"), ("est_view_sh", ORANGE, "s", "Shoulder line")):
        g = o[o.estimator == est]
        ax.plot(g.abs_view_bin.astype(float), g.mae, color=c, marker=mk, ms=4, label=lab, mec="white", mew=0.6)
    ax.axhline(10, color=MUTED, lw=0.9, ls=(0, (2, 2)))
    ax.annotate("±10° target", xy=(0.02, 10), xycoords=("axes fraction", "data"), va="bottom", fontsize=6.5, color=INK2)
    ax.set_xlabel("|Nominal view| (°)"); ax.set_ylabel("MAE (°)")
    ax.set_title("Error by view"); ax.set_ylim(0, 15)
    ax.legend(["Hip line", "Shoulder line"], loc="lower right", fontsize=6.5)
    fig.subplots_adjust(wspace=0.45, left=0.15, right=0.98, bottom=0.22, top=0.88)
    save(fig, OUT, "fig3_orientation_estimation")


def fig4_movi():
    u = pd.read_csv(R / "movi" / "units.csv")
    spec = [("knee_flex", "lower", "Knee flexion"), ("sh_abd", "upper", "Shoulder abduction")]
    prim = pd.read_csv(R / "movi" / "rq2_primary.csv").set_index("angle")
    fig, axs = plt.subplots(1, 2, figsize=(W1, 2.0))
    for ax, (ang, grp, ttl) in zip(axs, spec):
        d = u[u.group == grp].copy()
        d["D"] = (d[f"{ang}_pg1_peak"] - d[f"{ang}_pg2_peak"]).abs()
        d["E"] = ((d[f"{ang}_pg1_peak"] - d[f"{ang}_ref_peak"]).abs() + (d[f"{ang}_pg2_peak"] - d[f"{ang}_ref_peak"]).abs()) / 2
        d = d.dropna(subset=["D", "E"])
        ax.scatter(d.D, d.E, s=7, color=BLUE, alpha=0.6, lw=0.3, edgecolor="white")
        p = prim.loc[ang]
        ax.annotate(f"ρ = {p.rho_within_subject:.2f}\nAUC = {p.auc_D_for_Ebar_gt10:.2f}", xy=(0.97, 0.04),
                    xycoords="axes fraction", ha="right", va="bottom", fontsize=6.5, color=INK, bbox=label_box())
        ax.axhline(10, color=MUTED, lw=0.8, ls=(0, (2, 2)))
        ax.set_title(ttl); ax.set_xlabel("|PG1 − PG2| (°)")
    axs[0].set_ylabel("Mean error vs mocap (°)")
    fig.subplots_adjust(wspace=0.35, left=0.14, right=0.98, bottom=0.21, top=0.88)
    save(fig, OUT, "fig4_disagreement_vs_error_movi")


def fig5_risk_coverage():
    rc = pd.read_csv(R / "rq3_risk_coverage.csv")
    names = {"ex6": "Squat", "ex1": "Arm abduction", "ex7": "Shoulder extension"}
    fig, axs = plt.subplots(1, 3, figsize=(W2, 2.1), sharey=True)
    for ax, ex in zip(axs, ["ex6", "ex1", "ex7"]):
        g = rc[rc.ex == ex].sort_values("coverage", ascending=False)
        for col, c, mk, ls, lab in (("err_disagreement", BLUE, "o", "-", "Abstain: cross-camera disagreement"),
                                    ("err_visibility", ORANGE, "s", "-", "Abstain: low MediaPipe visibility"),
                                    ("err_random", INK2, None, (0, (2, 2)), "Random abstention")):
            ax.plot(g.coverage * 100, g[col], color=c, marker=mk, ms=3.2, ls=ls, lw=1.3, label=lab, mec="white", mew=0.5)
        ax.invert_xaxis(); ax.set_title(names[ex]); ax.set_xlabel("Coverage (% of repetitions kept)")
    axs[0].set_ylabel("Balanced error on kept reps")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, bbox_to_anchor=(0.5, -0.02))
    fig.subplots_adjust(bottom=0.28)
    save(fig, OUT, "fig5_risk_coverage")


if __name__ == "__main__":
    fig2_pairwise(); fig3_orientation(); fig4_movi(); fig5_risk_coverage()
    print("paper 2 figures ->", OUT)
