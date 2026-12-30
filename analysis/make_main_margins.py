"""Figure of SCAFFOLD - FedAvg margins per round and at equal traffic for the main results (PlantVillage + DeepWeeds), 01/12/2026.
Reads only pvl_numbers.json (make_pvl.py) and dw_numbers.json (make_dw.py)."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "font.family": "serif",
                     "font.serif": ["Times New Roman", "DejaVu Serif"], "font.size": 8,
                     "axes.labelsize": 8, "axes.titlesize": 8, "legend.fontsize": 7,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.linewidth": 0.6})
H = Path(__file__).resolve().parent
PV = json.load(open(H / "pvl_numbers.json")); DW = json.load(open(H / "dw_numbers.json"))
C = "#16876b"

pv_rows = []
for o in ("Adam", "SGD"):
    for a, lab in (("iid", "IID"), ("0.5", r"$\alpha=0.5$"), ("0.3", r"$\alpha=0.3$"), ("0.1", r"$\alpha=0.1$")):
        k = f"{o}|{a}"; pv_rows.append((f"{o}, {lab}", PV["pvl_R"][k], PV["pvl_B"][k]))
dw_rows = []
for k, lab in (("cnn_FULL_ADAM", "CNN, full, Adam"), ("cnn_FULL_SGD", "CNN, full, SGD"),
               ("cnn_PP_ADAM", "CNN, partial, Adam"), ("cnn_PP_SGD", "CNN, partial, SGD"),
               ("mnv2_FULL_ADAM", "MobileNetV2, full, Adam"), ("mnv2_PP_ADAM", "MobileNetV2, partial, Adam")):
    c = DW[k]; dw_rows.append((lab, dict(m=c["dR"]["mean"], sd=c["dR"]["sd"]), dict(m=c["dB"]["mean"], sd=c["dB"]["sd"])))

fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.9), gridspec_kw={"width_ratios": [1, 1]})
for ax, rows, title in ((axes[0], pv_rows, "PlantVillage, leaf-grouped split, partial participation"),
                        (axes[1], dw_rows, "DeepWeeds field images, natural participants")):
    y = np.arange(len(rows))[::-1]
    for yi, (lab, r, b) in zip(y, rows):
        ax.plot([r["m"], b["m"]], [yi, yi], color="#999999", lw=0.7, zorder=1)
        ax.errorbar(r["m"], yi, xerr=r["sd"], fmt="o", ms=4, color=C, capsize=1.5, lw=0.7, zorder=2,
                    label="per round" if yi == y[0] else None)
        ax.errorbar(b["m"], yi, xerr=b["sd"], fmt="o", ms=4, mfc="white", color=C, capsize=1.5, lw=0.7, zorder=3,
                    label="equal traffic" if yi == y[0] else None)
    ax.set_yticks(y); ax.set_yticklabels([r[0] for r in rows])
    ax.axvline(0, color="#333333", lw=0.6); ax.grid(axis="x", lw=0.3, alpha=0.6)
    ax.set_xlabel("SCAFFOLD $-$ FedAvg (percentage points)"); ax.set_title(title)
    for s_ in ("top", "right"): ax.spines[s_].set_visible(False)
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, frameon=False, loc="lower center", ncol=2)
fig.tight_layout(rect=(0, 0.06, 1, 1)); fig.savefig(H / "figs/fig_margins_main.pdf"); plt.close(fig)

# counts for the text (14 main settings)
allr = [(r["m"], b["m"]) for _, r, b in pv_rows + dw_rows]
print("per-round SCAFFOLD ahead", sum(r > 0 for r, _ in allr), "of", len(allr))
print("equal-traffic SCAFFOLD ahead", sum(b > 0 for _, b in allr))
print("flips (R>0, B<0)", sum(r > 0 and b < 0 for r, b in allr))
print("DW per-round ahead", sum(r["m"] > 0 for _, r, _ in dw_rows), "DW equal ahead", sum(b["m"] > 0 for _, _, b in dw_rows))
