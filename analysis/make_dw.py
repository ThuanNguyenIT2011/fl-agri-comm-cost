"""DeepWeeds tables and figures (field images, client = camera unit), 01/12/2026.
The design was written down before the runs. Reads json only, does not train, no number typed by hand.
Sources: ../results_dw_win/ (CNN 64 px) and ../kaggle/dw_pt/out_core_*/results/ (MobileNetV2 128 px, Kaggle).
Scores as in Section 3.4 of the manuscript: Eq. lastL (L = 20 full, 50 partial; the pretrained branch runs half the rounds, so L = 10, 25),
Eq. budget (SCAFFOLD at T/2 with window L/2), traffic to target (20-round moving average; pretrained 10), t interval df 2, Holm within each branch.
"""
import json
from pathlib import Path
import numpy as np
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "font.family": "serif",
                     "font.serif": ["Times New Roman", "DejaVu Serif"], "font.size": 8,
                     "axes.labelsize": 8, "axes.titlesize": 8, "legend.fontsize": 7,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.linewidth": 0.6})
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
FIG = HERE / "figs"
COL = {"FedAvg": "#1f5fa8", "SCAFFOLD": "#16876b"}
SEEDS = (42, 7, 2024)
LR1 = "_lr1"   # SCAFFOLD SGD uses learning rate 1.0 after the grid extension (01/12/2026); the 0.5 runs are kept in DW_*_SGD_scaffold
AL = {"fedavg": "FedAvg", "scaffold": "SCAFFOLD"}

# parameter counts: cnn_bn3 with 9 classes from the formula in make_assets.py; MobileNetV2 (Keras, include_top=False) + Dense 1280->9
BR = {
    "cnn": dict(name="CNN", d=286560 + 1792 + 1161, dc=286560 + 896 + 1161,
                path=lambda p, o, a, s: ROOT / f"results_dw_win/DW_{p}_{o}_{a}{LR1 if (o, a) == ('SGD', 'scaffold') else ''}/seed_{s}.json",
                cells=[("FULL", "ADAM"), ("FULL", "SGD"), ("PP", "ADAM"), ("PP", "SGD")],
                T={"FULL": 100, "PP": 200}, L={"FULL": 20, "PP": 50}, MA=20),
    "mnv2": dict(name="MobileNetV2", d=2257984 + 11529, dc=2223872 + 11529,
                 path=lambda p, o, a, s: ROOT / f"kaggle/dw_pt/out_core_{s}/results/DWPT_{p}_{o}_{a}/seed_{s}.json",
                 cells=[("FULL", "ADAM"), ("PP", "ADAM")],
                 T={"FULL": 50, "PP": 100}, L={"FULL": 10, "PP": 25}, MA=10),
}
S = {"FULL": 4, "PP": 2}


def gb(br, algo, rounds, part):
    b = BR[br]; c = (b["d"] + b["dc"]) / b["d"] if algo == "scaffold" else 1.0
    return 2 * S[part] * b["d"] * c * rounds * 4 / 1e9


def run(br, p, o, a, s):
    h = json.load(open(BR[br]["path"](p, o, a, s)))
    r = [x for x in h["rounds"] if x["round"] > 0]
    acc = np.array([x["accuracy"] * 100 for x in r])
    f1 = {x["round"]: x["macro_f1"] * 100 for x in r if "macro_f1" in x}
    return acc, f1


def win(y, end, k): return float(np.mean(y[end - k:end]))
def winf(f1, end, k): return float(np.mean([f1[t] for t in range(end - k + 1, end + 1) if t in f1]))


def reach(y, tgt, w):
    m = np.convolve(y, np.ones(w) / w, mode="valid"); i = np.flatnonzero(m >= tgt)
    return int(i[0] + w) if len(i) else None


def holm(ps):
    o = np.argsort(ps); adj = np.empty(len(ps)); run_ = 0
    for k, i in enumerate(o): run_ = max(run_, (len(ps) - k) * ps[i]); adj[i] = min(1, run_)
    return adj


def ci(d):
    m, s = float(np.mean(d)), float(np.std(d, ddof=1)); h = stats.t.ppf(.975, 2) * s / np.sqrt(len(d))
    p = float(2 * stats.t.sf(abs(m) / (s / np.sqrt(len(d))), len(d) - 1)) if s > 0 else 0.0
    return dict(mean=m, sd=s, lo=m - h, hi=m + h, p=p, seeds=[float(x) for x in d])


OUT = {}
for br, b in BR.items():
    for p, o in b["cells"]:
        T, L = b["T"][p], b["L"][p]
        acc = {a: [] for a in AL}; budget = []; f1 = {a: [] for a in AL}; rch = []; curves = {a: [] for a in AL}
        for s in SEEDS:
            y = {}; f = {}
            for a in AL:
                y[a], f[a] = run(br, p, o, a, s)
                assert len(y[a]) == T, (br, p, o, a, s, len(y[a]))
                acc[a].append(win(y[a], T, L)); f1[a].append(winf(f[a], T, L)); curves[a].append(y[a])
            budget.append(win(y["scaffold"], T // 2, L // 2))
            rch.append((reach(y["fedavg"], acc["fedavg"][-1], b["MA"]), reach(y["scaffold"], acc["fedavg"][-1], b["MA"])))
        fa, sc = np.array(acc["fedavg"]), np.array(acc["scaffold"])
        c = dict(fa=float(fa.mean()), sc=float(sc.mean()), fa_sd=float(fa.std(ddof=1)), sc_sd=float(sc.std(ddof=1)),
                 dR=ci(sc - fa), dB=ci(np.array(budget) - fa), dF1=float(np.mean(np.array(f1["scaffold"]) - np.array(f1["fedavg"]))),
                 reach=rch, gb_run={a: gb(br, a, T, p) for a in AL}, mb_round={a: gb(br, a, 1, p) * 1e3 for a in AL})
        both = [(x, z) for x, z in rch if x and z]
        c["reach_n"] = len(both)
        if both:
            c["reach_R"] = (float(np.mean([x for x, _ in both])), float(np.mean([z for _, z in both])))
            c["reach_GB"] = (gb(br, "fedavg", c["reach_R"][0], p), gb(br, "scaffold", c["reach_R"][1], p))
            c["reach_ratio"] = [gb(br, "scaffold", z, p) / gb(br, "fedavg", x, p) for x, z in both]
        c["_curves"] = {a: np.mean(v, axis=0) for a, v in curves.items()}
        OUT[(br, p, o)] = c
    keys = [k for k in OUT if k[0] == br]
    for m in ("dR", "dB"):
        for k, ph in zip(keys, holm(np.array([OUT[k][m]["p"] for k in keys]))): OUT[k][m]["holm"] = float(ph)

# centralised reference (CNN)
cen = []; cenf = []
for s in SEEDS:
    h = json.load(open(ROOT / f"results_dw_win/DW_CENTRAL_ADAM/seed_{s}.json"))
    r = [x for x in h["rounds"] if x["round"] > 0]
    y = np.array([x["accuracy"] * 100 for x in r]); f = {x["round"]: x["macro_f1"] * 100 for x in r if "macro_f1" in x}
    cen.append(win(y, 100, 20)); cenf.append(winf(f, 100, 20))

# ---------------------------------------------------------------- table
PL = {"FULL": "Full", "PP": "Partial"}
OL = {"ADAM": "Adam", "SGD": "SGD"}
def pm(c): return rf"{c['mean']:+.2f}$\pm${c['sd']:.2f}"
def cis(c): return rf"[{c['lo']:+.2f}, {c['hi']:+.2f}]"
def ps(c): return f"{c['p']:.3f} / {c['holm']:.3f}"
L = [r"\begin{table*}[t]", r"\centering",
     r"\caption{DeepWeeds field images, natural participants (the four cameras): test accuracy (\%) of FedAvg and SCAFFOLD, mean over seeds 42, 7 and 2024, "
     r"and SCAFFOLD's margin per round ($\Delta_R$) and at an equal communication budget ($\Delta_B$, Eq.~(\ref{eq:budget})), as mean$\pm$standard deviation over the three seeds "
     r"with the 95\% confidence interval ($t$, two degrees of freedom) and the two-sided paired $p$-value, unadjusted and Holm-adjusted within each model. "
     r"The small network (CNN, $64\times64$ pixels) runs 100 rounds under full (4 of 4 participants) and 200 under partial participation (2 of 4) and is scored over the last 20 and 50 rounds. The pretrained MobileNetV2 ($128\times128$ pixels) runs half as many rounds with half the windows. "
     r"$\Delta F_1$ is the margin in macro-$F_1$ over the same window. The last columns give the traffic each method needs to reach FedAvg's final accuracy in the same seed, "
     r"averaged over the $n$ seeds in which both reach it; a dash means SCAFFOLD reached it in no seed.}",
     r"\label{tab:dw}", r"\scriptsize", r"\setlength{\tabcolsep}{1.5pt}",
     r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lllrrrrrrrrrrrr@{}}", r"\toprule",
     r" & & & & & \multicolumn{3}{c}{Per round, $\Delta_R$} & \multicolumn{3}{c}{Equal budget, $\Delta_B$} & & \multicolumn{3}{c}{To target (GB)} \\",
     r"\cmidrule(lr){6-8}\cmidrule(lr){9-11}\cmidrule(lr){13-15}",
     r"Model & Part. & Opt. & FedAvg & SCAF. & mean$\pm$sd & 95\% CI & $p$ / Holm & mean$\pm$sd & 95\% CI & $p$ / Holm & $\Delta F_1$ & $n$ & FedAvg & SCAF. \\",
     r"\midrule"]
for br in BR:
    first = True
    for (b_, p, o), c in OUT.items():
        if b_ != br: continue
        tg = [str(c["reach_n"]), f"{c['reach_GB'][0]:.2f}", f"{c['reach_GB'][1]:.2f}"] if c["reach_n"] else ["0", "--", "--"]
        L.append(" & ".join([BR[br]["name"] if first else "", PL[p], OL[o], f"{c['fa']:.2f}", f"{c['sc']:.2f}",
                             pm(c["dR"]), cis(c["dR"]), ps(c["dR"]), pm(c["dB"]), cis(c["dB"]), ps(c["dB"]),
                             f"{c['dF1']:+.2f}"] + tg) + r" \\")
        first = False
    if br == "cnn": L.append(r"\midrule")
L += [r"\bottomrule", r"\end{tabular*}", r"\end{table*}", ""]
(HERE / "tab_dw.tex").write_text("\n".join(L))

# ---------------------------------------------------------------- figure: per round (top) and per byte (bottom)
cells = [("cnn", "FULL", "ADAM"), ("cnn", "FULL", "SGD"), ("cnn", "PP", "ADAM"), ("cnn", "PP", "SGD"), ("mnv2", "FULL", "ADAM"), ("mnv2", "PP", "ADAM")]
fig, axes = plt.subplots(2, 6, figsize=(7.2, 3.5), sharey="col")
for j, k in enumerate(cells):
    br, p, o = k; c = OUT[k]; w = 10 if br == "cnn" else 5
    for a in AL:
        y = c["_curves"][a]; ys = np.convolve(y, np.ones(w) / w, mode="valid"); t = np.arange(w, len(y) + 1)
        axes[0, j].plot(t, ys, color=COL[AL[a]], lw=0.9, label=AL[a])
        axes[1, j].plot([gb(br, a, r, p) for r in t], ys, color=COL[AL[a]], lw=0.9)
    axes[1, j].axvline(gb(br, "fedavg", len(c["_curves"]["fedavg"]), p), color="#333333", lw=0.7, ls=":")
    if br == "cnn":
        axes[0, j].axhline(np.mean(cen), color="#777777", lw=0.7, ls="--")
    axes[0, j].set_title(("CNN" if br == "cnn" else "MobileNetV2") + f"\n{'full' if p == 'FULL' else 'partial'}, {OL[o]}")
    axes[0, j].set_xlabel("Round"); axes[1, j].set_xlabel("GB")
    for i in (0, 1):
        axes[i, j].grid(lw=0.3, alpha=0.6)
        for s_ in ("top", "right"): axes[i, j].spines[s_].set_visible(False)
axes[0, 0].set_ylabel("Test accuracy (%)"); axes[1, 0].set_ylabel("Test accuracy (%)")
h, l = axes[0, 0].get_legend_handles_labels()
fig.legend(h, l, frameon=False, loc="lower center", ncol=2)
fig.tight_layout(rect=(0, 0.05, 1, 1)); fig.savefig(FIG / "fig_dw_curves.pdf"); plt.close(fig)

# ---------------------------------------------------------------- numbers for the text
TXT = {"%s_%s_%s" % k: {kk: vv for kk, vv in c.items() if kk != "_curves"} for k, c in OUT.items()}
TXT["central"] = dict(acc=cen, mean=float(np.mean(cen)), sd=float(np.std(cen, ddof=1)), f1=float(np.mean(cenf)))
TXT["params"] = {br: dict(d=b["d"], dc=b["dc"], ratio=(b["d"] + b["dc"]) / b["d"]) for br, b in BR.items()}
json.dump(TXT, open(HERE / "dw_numbers.json", "w"), indent=1)
for k, c in OUT.items():
    print(k, f"FA {c['fa']:.2f} SC {c['sc']:.2f} dR {c['dR']['mean']:+.2f} p{c['dR']['p']:.3f}/{c['dR']['holm']:.3f} "
          f"dB {c['dB']['mean']:+.2f} p{c['dB']['p']:.3f}/{c['dB']['holm']:.3f} dF1 {c['dF1']:+.2f} reach {c['reach']} "
          f"GB {c.get('reach_GB')} ratio {np.round(c.get('reach_ratio', []), 2)} MB/round {c['mb_round']}")
print("central", np.round(cen, 2), TXT["central"]["mean"], TXT["central"]["sd"], "F1", TXT["central"]["f1"])
print("params", TXT["params"])
