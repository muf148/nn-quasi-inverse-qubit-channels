"""Figures 3-5 of the revised manuscript, from out/results.json (run qi_nn_experiments.py first)."""
import json, os
from collections import defaultdict
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")
R = json.load(open(os.path.join(OUT, "results.json")))

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["cmr10"], "mathtext.fontset": "cm",
    "axes.formatter.use_mathtext": True, "font.size": 8, "axes.labelsize": 8.5,
    "axes.titlesize": 8.5, "legend.fontsize": 7.5, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "axes.edgecolor": "#555555",
    "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.5, "axes.axisbelow": True,
    "savefig.dpi": 300, "pdf.fonttype": 42,
})
INK = "#1f1f1f"
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"   # validated categorical slots 1-4
GRAY = "#8a8a8a"

CHANNELS = ["bit_flip", "phase_flip", "bit_phase_flip", "amplitude_damping"]
TITLES = {"bit_flip": "Bit flip", "phase_flip": "Phase flip", "bit_phase_flip": "Bit-phase flip",
          "amplitude_damping": "Amplitude damping"}
groups = defaultdict(list)
for r in R:
    groups[(r["ensemble"], r["channel"], r["p"])].append(r)
PS = sorted({r["p"] for r in R})


def stat(ens, ch, key, fn=None):
    m, s = [], []
    for p in PS:
        v = np.array([fn(r) if fn else r[key] for r in groups[(ens, ch, p)]])
        m.append(v.mean()); s.append(v.std(ddof=1))
    return np.array(m), np.array(s)


def save(fig, name):
    fig.savefig(os.path.join(OUT, name + ".pdf"), bbox_inches="tight", pad_inches=0.02)
    fig.savefig(os.path.join(OUT, name + ".png"), bbox_inches="tight", pad_inches=0.02, dpi=300)
    plt.close(fig)


# ------------------------------------------------------------------ Fig. 3: training loss (p = gamma = 0.05, run 0)
fig, ax = plt.subplots(figsize=(3.35, 2.15))
for ch, col, ls in zip(CHANNELS, [BLUE, ORANGE, AQUA, YELLOW], ["-", "--", "-.", ":"]):
    run0 = [r for r in groups[("hs", ch, 0.05)] if r["run"] == 0][0]
    ax.plot(np.arange(1, len(run0["history"]) + 1), run0["history"], color=col, lw=1.4, ls=ls, label=TITLES[ch])
ax.axhline(1 / 336, color=GRAY, lw=0.8, ls=(0, (1, 2)))
ax.text(100, 1 / 336 * 1.18, r"$1/336$", ha="right", va="bottom", fontsize=7.5, color=INK)
ax.set_yscale("log"); ax.set_xlim(0, 101)
ax.set_xlabel("Epoch"); ax.set_ylabel("Training loss (MSMTD)")
ax.legend(frameon=False, loc="upper right", handlelength=2.4)
save(fig, "fig3_training_loss")

# ------------------------------------------------------------------ Fig. 4: MSMTD, average fidelity, MSTD vs p
rows = [
    ("MSMTD", lambda r: r["msmtd_noisy"], lambda r: r["msmtd_rec"]),
    (r"$\overline{F}$", lambda r: r["Favg_channel"], lambda r: r["Favg_with_map"]),
    (r"$\overline{D^{2}}$ (MSTD)", lambda r: r["mstd_noisy"], lambda r: r["mstd_rec"]),
]
fig, axes = plt.subplots(3, 4, figsize=(7.0, 4.6), sharex=True, sharey="row")
for i, (ylabel, f_none, f_map) in enumerate(rows):
    for j, ch in enumerate(CHANNELS):
        ax = axes[i, j]
        m0, _ = stat("hs", ch, None, f_none)
        m1, s1 = stat("hs", ch, None, f_map)
        ax.plot(PS, m0, color=BLUE, lw=1.2, ls="--", marker="o", ms=3.2, mfc="white", mew=1.0)
        ax.errorbar(PS, m1, yerr=s1, color=ORANGE, lw=1.2, marker="s", ms=3.0, capsize=1.5, elinewidth=0.8)
        if i == 0:
            ax.set_title(TITLES[ch], color=INK)
        if j == 0:
            ax.set_ylabel(ylabel)
        if i == 2:
            ax.set_xlabel(r"$\gamma$" if ch == "amplitude_damping" else r"$p$")
        ax.set_xticks([0.02, 0.06, 0.10])
handles = [Line2D([], [], color=BLUE, ls="--", marker="o", ms=3.2, mfc="white", mew=1.0, lw=1.2,
                  label="No recovery map (identical to the quasi-inverse here)"),
           Line2D([], [], color=ORANGE, ls="-", marker="s", ms=3.0, lw=1.2,
                  label=r"Learned map $\mathcal{E}^{\rm NN}$ (mean $\pm$ s.d. of 5 runs)")]
fig.legend(handles=handles, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.035))
fig.tight_layout(h_pad=0.6, w_pad=0.4)
save(fig, "fig4_metrics")

# ------------------------------------------------------------------ Fig. 5: training ensembles
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(3.35, 3.9), sharex=True)
for ens, col, mk, lab in [("hs", BLUE, "o", "Hilbert-Schmidt (mixed) states"), ("pure", ORANGE, "s", "Pure states")]:
    vals = np.array([[r["c_mean_contraction"] for ch in CHANNELS for r in groups[(ens, ch, p)]] for p in PS])
    ax1.errorbar(PS, vals.mean(1), yerr=vals.std(1, ddof=1), color=col, marker=mk, ms=3.2, lw=1.2,
                 capsize=1.5, elinewidth=0.8, label=lab)
ax1.axhline(5 / 6, color=GRAY, lw=0.8, ls="--"); ax1.axhline(1.0, color=GRAY, lw=0.8, ls=":")
ax1.text(0.0995, 5 / 6 - 0.008, r"prediction $5/6$", ha="right", va="top", fontsize=7.5, color=INK)
ax1.text(0.0995, 1.0 - 0.008, r"prediction $1$", ha="right", va="top", fontsize=7.5, color=INK)
ax1.set_ylabel(r"$\mathrm{tr}(A)/3$")
ax1.set_ylim(0.78, 1.06)
ax1.legend(frameon=False, loc="center left", bbox_to_anchor=(0.0, 0.62))
ax1.text(0.012, 1.045, "(a)", fontsize=8.5, va="top")

for ens, col in [("hs", BLUE), ("pure", ORANGE)]:
    mk = "o" if ens == "hs" else "s"
    for chans, ls in [(CHANNELS[:3], "-"), (CHANNELS[3:], "--")]:
        vals = np.array([[min(r["chi_eigs"]) for ch in chans for r in groups[(ens, ch, p)]] for p in PS])
        ax2.errorbar(PS, vals.mean(1), yerr=vals.std(1, ddof=1), color=col, ls=ls, marker=mk, ms=3.2,
                     mfc=col if ls == "-" else "white", lw=1.2, capsize=1.5, elinewidth=0.8)
ax2.axhline(0, color=INK, lw=0.7)
ax2.text(0.045, 0.0015, "CP boundary", ha="center", va="bottom", fontsize=7.5, color=INK)
ax2.set_xlabel(r"$p$ or $\gamma$"); ax2.set_ylabel(r"$\lambda_{\min}(\chi)$")
ax2.text(0.012, 0.043, "(b)", fontsize=8.5, va="top")
ax2.set_ylim(-0.052, 0.046)
leg2 = [Line2D([], [], color=GRAY, ls="-", marker="o", ms=3.2, lw=1.0, label="Pauli channels"),
        Line2D([], [], color=GRAY, ls="--", marker="o", ms=3.2, mfc="white", lw=1.0, label="Amplitude damping")]
ax2.legend(handles=leg2, frameon=False, loc="lower left")
ax2.set_xticks([0.02, 0.04, 0.06, 0.08, 0.10])
fig.tight_layout(h_pad=0.4)
save(fig, "fig5_ensembles")
print("figures written to", OUT)
