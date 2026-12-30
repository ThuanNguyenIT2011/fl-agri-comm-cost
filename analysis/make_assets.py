"""Tables and figures for CIFAR-10 and the image-level PlantVillage split, 10/10/2026.
Every number is read directly from results/<cell>/seed_*.json; no number is typed by hand.
Scoring: mean of the last L rounds; equal budget = SCAFFOLD stopped at R/2, window max(5, L/2).
"""
import json, math, statistics as st
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
HERE = Path(__file__).resolve().parent
FIG = HERE / "figs"; FIG.mkdir(exist_ok=True)
plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "font.family": "serif",
                     "font.serif": ["Times New Roman", "DejaVu Serif"], "font.size": 8,
                     "axes.labelsize": 8, "axes.titlesize": 8, "legend.fontsize": 7,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.linewidth": 0.6,
                     "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "figure.dpi": 300})
COL = {"FedAvg": "#1f5fa8", "FedProx": "#c8501e", "SCAFFOLD": "#16876b"}
ALPHAS = ["iid", "0.5", "0.3", "0.1"]
ALAB = {"iid": "IID", "0.5": r"$\alpha{=}0.5$", "0.3": r"$\alpha{=}0.3$", "0.1": r"$\alpha{=}0.1$"}
ALGOS = ["FedAvg", "FedProx", "SCAFFOLD"]
OPTS = ["Adam", "SGD"]

def dense(c): return 128 * c + c
DS = {
    "cifar": dict(name="CIFAR-10", classes=10, parts={"full": (100, 20, 100), "pp": (500, 50, 10)}),
    "pv": dict(name="PlantVillage", classes=38, parts={"full": (200, 20, 100), "pp": (1000, 50, 10)}),
}
for d in DS.values():
    d["params"] = 286560 + 1792 + dense(d["classes"])
    d["train"] = 286560 + 896 + dense(d["classes"])
    d["ratio"] = (d["params"] + d["train"]) / d["params"]

def cdir(ds, a, algo, p, opt):
    s = "SGD_" if opt == "SGD" else ""
    t = "iid" if a == "iid" else f"a{a}"
    if ds == "pv":
        return f"PV_F100_{s}{t}_{algo.lower()}" if p == "full" else f"PV_PP_{s}n100_{t}_{algo.lower()}"
    if p == "full":
        if a == "iid" and algo == "FedAvg" and opt == "Adam":
            return "C100_n100"
        return f"F100_{s}{t}_{algo.lower()}"
    return f"PP_{s}n100_{t}_{algo.lower()}"

def curves(ds, a, algo, p, opt):
    R = DS[ds]["parts"][p][0]; out = {}
    for f in sorted((ROOT / "results" / cdir(ds, a, algo, p, opt)).glob("seed_*.json")):
        h = json.load(open(f))
        y = np.array([r["accuracy"] * 100 for r in h["rounds"] if "accuracy" in r and r["round"] > 0])
        if len(y) == R:
            out[h["seed"]] = (y, h.get("wall_time_sec", 0) / 3600)
    assert out, cdir(ds, a, algo, p, opt)
    return out

def win(y, end, k): return float(np.mean(y[max(0, end - k):end]))

def p_two(d):
    if len(d) < 2: return None
    m, s, n = st.mean(d), st.stdev(d), len(d)
    t = m / (s / math.sqrt(n))
    return 1 - abs(t) / math.sqrt((n - 1) + t * t) if n == 3 else None   # closed form for df=2

def gb(ds, algo, rounds, S):
    c = DS[ds]["ratio"] if algo == "SCAFFOLD" else 1.0
    return 2 * DS[ds]["params"] * c * rounds * S * 4 / 1e9

# ---------------------------------------------------------------- numbers of each cell
CELLS = {}
for ds in DS:
    for p, (R, k, S) in DS[ds]["parts"].items():
        for opt in OPTS:
            for a in ALPHAS:
                cv = {al: curves(ds, a, al, p, opt) for al in ALGOS}
                acc = {al: st.mean(win(y, R, k) for y, _ in cv[al].values()) for al in ALGOS}
                sd = {al: (st.stdev([win(y, R, k) for y, _ in cv[al].values()]) if len(cv[al]) > 1 else None) for al in ALGOS}
                com = sorted(set(cv["FedAvg"]) & set(cv["SCAFFOLD"]) & set(cv["FedProx"]))
                dsc = [win(cv["SCAFFOLD"][s][0], R, k) - win(cv["FedAvg"][s][0], R, k) for s in com]
                dpx = [win(cv["FedProx"][s][0], R, k) - win(cv["FedAvg"][s][0], R, k) for s in com]
                dbg = [win(cv["SCAFFOLD"][s][0], R // 2, max(5, k // 2)) - win(cv["FedAvg"][s][0], R, k) for s in com]
                CELLS[(ds, p, opt, a)] = dict(
                    acc=acc, sd=sd, n=len(com),
                    d_sc=st.mean(dsc), d_px=st.mean(dpx), d_bg=st.mean(dbg),
                    sd_sc=st.stdev(dsc) if len(com) > 1 else None, sd_px=st.stdev(dpx) if len(com) > 1 else None,
                    sd_bg=st.stdev(dbg) if len(com) > 1 else None,
                    p_sc=p_two(dsc), p_px=p_two(dpx), p_bg=p_two(dbg),
                    hours={al: cv[al][42][1] for al in ALGOS},
                    y42={al: cv[al][42][0] for al in ALGOS})

def fmt(v, s=None, pv=None, dig=2):
    t = f"{v:+.{dig}f}" if s is None else rf"{v:+.{dig}f}$\pm${s:.{dig}f}"
    if s is None: return t + r"$^\dagger$"
    return rf"\textbf{{{t}}}" if (pv is not None and pv < 0.05) else t

# ---------------------------------------------------------------- 48-cell PlantVillage table
L = [r"\begin{table*}[t]", r"\centering",
     r"\caption{PlantVillage, image-level split of the earlier version (photographs of the same leaf in training and test; Section~\ref{sec:data}): mean test accuracy (\%) at 100 clients, seed 42, with Adam at 0.003 and SGD at 0.2. These results are not used in the counts of Section~\ref{sec:res-unit}. Full participation trains 200 rounds and "
     r"averages the last 20; partial participation draws 10 of 100 clients per round, trains 1\,000 rounds and averages the last 50. "
     r"$\Delta$ is the margin over FedAvg in the same cell, in percentage points; every margin is single-seed ($\dagger$) and carries no test. "
     r"Bold marks the highest accuracy in a row and optimizer.}", r"\label{tab:pvgrid}",
     r"\small", r"\setlength{\tabcolsep}{3.2pt}",
     r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}llrrrrrrrrrr@{}}", r"\toprule",
     r" & & \multicolumn{5}{c}{Adam (lr 0.003)} & \multicolumn{5}{c}{SGD (lr 0.2)} \\",
     r"\cmidrule(lr){3-7}\cmidrule(lr){8-12}",
     r"Participation & Partition & FedAvg & FedProx & SCAFFOLD & $\Delta$Prox & $\Delta$SC & FedAvg & FedProx & SCAFFOLD & $\Delta$Prox & $\Delta$SC \\", r"\midrule"]
for p, plab in (("full", "Full, 100/100"), ("pp", "Partial, 10/100")):
    for i, a in enumerate(ALPHAS):
        row = [plab if i == 0 else "", ALAB[a]]
        for opt in OPTS:
            c = CELLS[("pv", p, opt, a)]; best = max(c["acc"], key=c["acc"].get)
            row += [(rf"\textbf{{{c['acc'][al]:.2f}}}" if al == best else f"{c['acc'][al]:.2f}") for al in ALGOS]
            row += [fmt(c["d_px"]), fmt(c["d_sc"])]
        L.append(" & ".join(row) + r" \\")
    if p == "full": L.append(r"\midrule")
L += [r"\bottomrule", r"\end{tabular*}", r"\end{table*}", ""]
(HERE / "tab_pvgrid.tex").write_text("\n".join(L))

# ---------------------------------------------------------------- transfer table: SCAFFOLD per round/at equal budget on both datasets
def sgn(v): return "+" if v > 0 else "-"
agree_r = agree_b = 0; flips = {"cifar": 0, "pv": 0}; wins_b = {"cifar": 0, "pv": 0}
L = [r"\begin{table*}[t]", r"\centering",
     r"\caption{SCAFFOLD's margin over FedAvg (percentage points) in the 16 settings of each grid, scored per round and at an equal "
     r"communication budget. SCAFFOLD moves %.3f$\times$ (CIFAR-10) and %.3f$\times$ (PlantVillage) the bytes of FedAvg per round, so an equal budget "
     r"buys it half the rounds. Values with $\pm$ are the mean and standard deviation over seeds 7, 42 and 2024 (bold: $p<0.05$, paired $t$-test, uncorrected); "
     r"$\dagger$ marks a single-seed margin. The last column reports whether the two datasets agree in sign under each unit (R: per round, B: per byte).}"
     % (DS["cifar"]["ratio"], DS["pv"]["ratio"]), r"\label{tab:transfer}",
     r"\small", r"\setlength{\tabcolsep}{4pt}",
     r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lllrrrrc@{}}", r"\toprule",
     r" & & & \multicolumn{2}{c}{CIFAR-10} & \multicolumn{2}{c}{PlantVillage} & Sign agrees \\",
     r"\cmidrule(lr){4-5}\cmidrule(lr){6-7}",
     r"Participation & Optimizer & Partition & per round & per byte & per round & per byte & R / B \\", r"\midrule"]
for p, plab in (("full", "Full"), ("pp", "Partial")):
    for oi, opt in enumerate(OPTS):
        for i, a in enumerate(ALPHAS):
            c, v = CELLS[("cifar", p, opt, a)], CELLS[("pv", p, opt, a)]
            ar = sgn(c["d_sc"]) == sgn(v["d_sc"]); ab = sgn(c["d_bg"]) == sgn(v["d_bg"])
            agree_r += ar; agree_b += ab
            for ds, cc in (("cifar", c), ("pv", v)):
                flips[ds] += (cc["d_sc"] > 0) != (cc["d_bg"] > 0)
                wins_b[ds] += cc["d_bg"] <= 0
            L.append(" & ".join([plab if (oi == 0 and i == 0) else "", opt if i == 0 else "", ALAB[a],
                                 fmt(c["d_sc"], c["sd_sc"], c["p_sc"]), fmt(c["d_bg"], c["sd_bg"], c["p_bg"]),
                                 fmt(v["d_sc"]), fmt(v["d_bg"]),
                                 ("yes" if ar else "no") + " / " + ("yes" if ab else "no")]) + r" \\")
        if not (p == "pp" and opt == "SGD"): L.append(r"\midrule" if opt == "SGD" else r"\cmidrule(l){2-8}")
L += [r"\midrule", rf"\multicolumn{{7}}{{@{{}}l}}{{Settings in which the two datasets agree in sign}} & {agree_r}/16 / {agree_b}/16 \\",
      r"\bottomrule", r"\end{tabular*}", r"\end{table*}", ""]
(HERE / "tab_transfer.tex").write_text("\n".join(L))

# ---------------------------------------------------------------- cost table (both datasets)
L = [r"\begin{table}[t]", r"\centering",
     r"\caption{Cost of one run, averaged over the eight cells (four partitions, two optimizers) of each block, seed 42. "
     r"Hours are wall-clock on one GPU; gigabytes count both directions in float32 from Eqs.~(\ref{eq:costavg})--(\ref{eq:costsc}).}",
     r"\label{tab:cost}", r"\small", r"\setlength{\tabcolsep}{3pt}",
     r"\begin{tabular*}{\columnwidth}{@{\extracolsep{\fill}}lllrr@{}}", r"\toprule",
     r"Dataset & Participation & Algorithm & h/run & GB/run \\", r"\midrule"]
TOT = {}
for ds in DS:
    TOT[ds] = 0.0
    for p, (R, k, S) in DS[ds]["parts"].items():
        for j, al in enumerate(ALGOS):
            hs = [CELLS[(ds, p, opt, a)]["hours"][al] for opt in OPTS for a in ALPHAS]
            TOT[ds] += sum(hs)
            lab_ds = DS[ds]["name"] if (p == "full" and j == 0) else ""
            lab_p = (f"Full, {R} rounds" if p == "full" else f"Partial, {R} rounds") if j == 0 else ""
            L.append(f"{lab_ds} & {lab_p} & {al} & {st.mean(hs):.2f} & {gb(ds, al, R, S):.1f} " + r"\\")
    if ds == "cifar": L.append(r"\midrule")
L += [r"\bottomrule", r"\end{tabular*}", r"\end{table}", ""]
(HERE / "tab_cost.tex").write_text("\n".join(L))

# ---------------------------------------------------------------- figure 1: margins per round and per byte, both datasets
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6), sharey=False)
for ax, ds in zip(axes, DS):
    labs, xr, xb = [], [], []
    for p in ("full", "pp"):
        for opt in OPTS:
            for a in ALPHAS:
                c = CELLS[(ds, p, opt, a)]
                labs.append(f"{'Full' if p=='full' else 'Partial'}, {opt}, " + ('IID' if a == 'iid' else rf'$\alpha$={a}'))
                xr.append(c["d_sc"]); xb.append(c["d_bg"])
    yy = np.arange(len(labs))[::-1]
    for y_, r_, b_ in zip(yy, xr, xb):
        ax.plot([r_, b_], [y_, y_], color="#b5b5b5", lw=0.8, zorder=1)
    ax.scatter(xr, yy, s=14, color=COL["SCAFFOLD"], label="per round", zorder=2)
    ax.scatter(xb, yy, s=14, facecolor="white", edgecolor="#333333", lw=0.8, label="equal budget", zorder=3)
    ax.axvline(0, color="#333333", lw=0.6)
    ax.set_yticks(yy); ax.set_yticklabels(labs, fontsize=6)
    ax.set_title(DS[ds]["name"]); ax.set_xlabel("SCAFFOLD $-$ FedAvg (pp)")
    ax.grid(axis="x", lw=0.3, alpha=0.6)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, frameon=False, loc="upper center", ncol=2, fontsize=7, bbox_to_anchor=(0.5, 1.04))
fig.tight_layout(); fig.savefig(FIG / "fig_margins.pdf"); plt.close(fig)

# ---------------------------------------------------------------- figure 2: PlantVillage, accuracy against GB, two partial settings
pick = [("pp", "SGD", "0.3", "Partial, SGD, $\\alpha=0.3$"), ("pp", "Adam", "0.1", "Partial, Adam, $\\alpha=0.1$")]
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.4))
for ax, (p, opt, a, title) in zip(axes, pick):
    R, k, S = DS["pv"]["parts"][p]; c = CELLS[("pv", p, opt, a)]
    for al in ALGOS:
        y = c["y42"][al]; w = 20
        ys = np.convolve(y, np.ones(w) / w, mode="valid")
        x = np.array([gb("pv", al, r, S) for r in range(w, len(y) + 1)])
        ax.plot(x, ys, color=COL[al], lw=1.0, label=al)
    ax.axvline(gb("pv", "FedAvg", R, S), color="#333333", lw=0.7, ls=":")
    ax.set_ylim(85, 100); ax.set_title(title); ax.set_xlabel("Data communicated (GB, both directions)")
    ax.grid(lw=0.3, alpha=0.6)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
axes[0].set_ylabel("Test accuracy (%), 20-round mean"); axes[0].legend(frameon=False, loc="lower right")
fig.tight_layout(); fig.savefig(FIG / "fig_pv_bytes.pdf"); plt.close(fig)


# ---------------------------------------------------------------- table: reaching FedAvg's target (PlantVillage, partial)
def reach(y, tgt, w=20):
    m = np.convolve(y, np.ones(w) / w, mode="valid"); i = np.flatnonzero(m >= tgt)
    return int(i[0] + w) if len(i) else None
L = [r"\begin{table}[t]", r"\centering",
     r"\caption{PlantVillage, partial participation, seed 42: rounds and data needed to reach FedAvg's own endpoint (its last-50 mean), "
     r"counted at the first round where the 20-round moving average reaches it. A dash means the target was not reached within 1\,000 rounds.}",
     r"\label{tab:reach}", r"\footnotesize", r"\setlength{\tabcolsep}{2.5pt}",
     r"\begin{tabular}{@{}llrrrrr@{}}", r"\toprule",
     r" & & & \multicolumn{2}{c}{Rounds} & \multicolumn{2}{c}{GB} \\", r"\cmidrule(lr){4-5}\cmidrule(lr){6-7}",
     r"Opt. & Partition & Target (\%) & FedAvg & SCAF. & FedAvg & SCAF. \\", r"\midrule"]
REACH = []
for opt in OPTS:
    for i, a in enumerate(ALPHAS):
        c = CELLS[("pv", "pp", opt, a)]; tgt = c["acc"]["FedAvg"]
        rf, rs = reach(c["y42"]["FedAvg"], tgt), reach(c["y42"]["SCAFFOLD"], tgt)
        gf = gb("pv", "FedAvg", rf, 10) if rf else None; gs = gb("pv", "SCAFFOLD", rs, 10) if rs else None
        REACH.append((opt, a, rf, rs, gf, gs))
        L.append(" & ".join([opt if i == 0 else "", ALAB[a], f"{tgt:.2f}", str(rf) if rf else "--", str(rs) if rs else "--",
                             f"{gf:.1f}" if gf else "--", f"{gs:.1f}" if gs else "--"]) + r" \\")
    if opt == "Adam": L.append(r"\midrule")
L += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
(HERE / "tab_reach.tex").write_text("\n".join(L))
print("reach", REACH)

# ---------------------------------------------------------------- numbers used in the text
TXT = dict(ratio_cifar=DS["cifar"]["ratio"], ratio_pv=DS["pv"]["ratio"], params_pv=DS["pv"]["params"],
           agree_r=agree_r, agree_b=agree_b, flips=flips, fedavg_wins_budget=wins_b, hours=TOT,
           pv_dsc=[CELLS[("pv", p, o, a)]["d_sc"] for p in ("full", "pp") for o in OPTS for a in ALPHAS],
           pv_dbg=[CELLS[("pv", p, o, a)]["d_bg"] for p in ("full", "pp") for o in OPTS for a in ALPHAS],
           pv_dpx=[CELLS[("pv", p, o, a)]["d_px"] for p in ("full", "pp") for o in OPTS for a in ALPHAS])
json.dump(TXT, open(HERE / "numbers.json", "w"), indent=1)
print(json.dumps({k: v for k, v in TXT.items() if not k.startswith("pv_")}, indent=1))
print("pv dsc range", round(min(TXT["pv_dsc"]), 2), round(max(TXT["pv_dsc"]), 2),
      "dbg range", round(min(TXT["pv_dbg"]), 2), round(max(TXT["pv_dbg"]), 2),
      "dpx range", round(min(TXT["pv_dpx"]), 2), round(max(TXT["pv_dpx"]), 2))

# ================================================================ additional figures (10/10)
def rank(a):
    o = np.argsort(a); r = np.empty(len(a)); r[o] = np.arange(len(a)); return r
def spearman(a, b):
    return float(np.corrcoef(rank(np.array(a)), rank(np.array(b)))[0, 1])

# --- (A) PlantVillage: accuracy of the 48 cells as bars
fig, axes = plt.subplots(1, 4, figsize=(7.0, 2.3), sharey=True)
panels = [("full", "Adam", "Full, Adam"), ("full", "SGD", "Full, SGD"), ("pp", "Adam", "Partial, Adam"), ("pp", "SGD", "Partial, SGD")]
xs = np.arange(4); wbar = 0.26
for ax, (p, opt, t) in zip(axes, panels):
    for j, al in enumerate(ALGOS):
        ax.bar(xs + (j - 1) * wbar, [CELLS[("pv", p, opt, a)]["acc"][al] for a in ALPHAS], wbar, color=COL[al], label=al)
    ax.set_xticks(xs); ax.set_xticklabels(["IID", "0.5", "0.3", "0.1"]); ax.set_title(t); ax.set_ylim(93, 100)
    ax.set_xlabel(r"Partition ($\alpha$)"); ax.grid(axis="y", lw=0.3, alpha=0.6)
    for s_ in ("top", "right"): ax.spines[s_].set_visible(False)
axes[0].set_ylabel("Test accuracy (%)")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, frameon=False, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.07))
fig.tight_layout(); fig.savefig(FIG / "fig_pv_acc.pdf"); plt.close(fig)

# --- (B) PlantVillage: learning curves per round, partial participation
fig, axes = plt.subplots(2, 4, figsize=(7.0, 3.6), sharex=True)
for r, opt in enumerate(OPTS):
    for c, a in enumerate(ALPHAS):
        ax = axes[r, c]; cc = CELLS[("pv", "pp", opt, a)]
        for al in ALGOS:
            y = cc["y42"][al]; ys = np.convolve(y, np.ones(20) / 20, mode="valid")
            ax.plot(np.arange(20, len(y) + 1), ys, color=COL[al], lw=0.9, label=al)
        ax.set_ylim(88 if a != "0.1" else 80, 100); ax.grid(lw=0.3, alpha=0.6)
        ax.set_title(f"{opt}, " + ("IID" if a == "iid" else rf"$\alpha={a}$"))
        for s_ in ("top", "right"): ax.spines[s_].set_visible(False)
        if r == 1: ax.set_xlabel("Round")
    axes[r, 0].set_ylabel("Accuracy (%), 20-rnd mean")
h, l = axes[0, 0].get_legend_handles_labels()
fig.legend(h, l, frameon=False, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.04))
fig.tight_layout(); fig.savefig(FIG / "fig_pv_curves.pdf"); plt.close(fig)

# --- (C) cost of the collaboration: GB and hours per run
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.3))
groups = [(ds, p) for ds in DS for p in ("full", "pp")]
glab = [f"{DS[ds]['name']}\n{'full' if p == 'full' else 'partial'}" for ds, p in groups]
xs = np.arange(len(groups))
for j, al in enumerate(ALGOS):
    gbv = [gb(ds, al, *DS[ds]["parts"][p][0:1], DS[ds]["parts"][p][2]) for ds, p in groups]
    hv = [st.mean(CELLS[(ds, p, o, a)]["hours"][al] for o in OPTS for a in ALPHAS) for ds, p in groups]
    axes[0].bar(xs + (j - 1) * wbar, gbv, wbar, color=COL[al], label=al)
    axes[1].bar(xs + (j - 1) * wbar, hv, wbar, color=COL[al], label=al)
axes[0].set_ylabel("Traffic per run (GB)"); axes[1].set_ylabel("Training time per run (h)")
for ax in axes:
    ax.set_xticks(xs); ax.set_xticklabels(glab, fontsize=6.5); ax.grid(axis="y", lw=0.3, alpha=0.6)
    for s_ in ("top", "right"): ax.spines[s_].set_visible(False)
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, frameon=False, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.07))
fig.tight_layout(); fig.savefig(FIG / "fig_cost.pdf"); plt.close(fig)

# --- (D) transfer: CIFAR margin (x) against PlantVillage (y)
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8))
keys = [(p, o, a) for p in ("full", "pp") for o in OPTS for a in ALPHAS]
mk = {("full", "Adam"): ("o", "Full, Adam"), ("full", "SGD"): ("s", "Full, SGD"),
      ("pp", "Adam"): ("^", "Partial, Adam"), ("pp", "SGD"): ("D", "Partial, SGD")}
RHO = {}
for ax, (fld, t) in zip(axes, [("d_sc", "Per round"), ("d_bg", "Equal traffic")]):
    xv = [CELLS[("cifar",) + k][fld] for k in keys]; yv = [CELLS[("pv",) + k][fld] for k in keys]
    RHO[fld] = spearman(xv, yv)
    for (p, o), (m, lab) in mk.items():
        sel = [i for i, k in enumerate(keys) if k[0] == p and k[1] == o]
        ax.scatter([xv[i] for i in sel], [yv[i] for i in sel], marker=m, s=22, color="#16876b" if p == "pp" else "#1f5fa8",
                   facecolor="none" if o == "SGD" else None, label=lab)
    ax.axhline(0, color="#333", lw=0.6); ax.axvline(0, color="#333", lw=0.6)
    lim = max(abs(np.array(xv + yv))) * 1.08
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim if fld == "d_bg" else -1.6, (lim if fld == "d_bg" else 1.2))
    ax.set_title(f"{t} (Spearman $\\rho$ = {RHO[fld]:.2f})")
    ax.set_xlabel("SCAFFOLD $-$ FedAvg on CIFAR-10 (pp)"); ax.set_ylabel("on PlantVillage (pp)")
    ax.grid(lw=0.3, alpha=0.6)
    for s_ in ("top", "right"): ax.spines[s_].set_visible(False)
axes[0].legend(frameon=False, fontsize=6.5, loc="lower right")
fig.tight_layout(); fig.savefig(FIG / "fig_transfer.pdf"); plt.close(fig)
json.dump({"spearman": RHO}, open(HERE / "numbers_extra.json", "w"), indent=1)
print("spearman", RHO)

# ================================================================ several budget levels + break-even point (10/10)
FRACS = [0.25, 0.5, 0.75, 1.0]
def margin_at(ds, p, opt, a, f):
    R, k, S = DS[ds]["parts"][p]
    out = []
    cv_fa = curves(ds, a, "FedAvg", p, opt); cv_sc = curves(ds, a, "SCAFFOLD", p, opt)
    for s_ in sorted(set(cv_fa) & set(cv_sc)):
        rf = int(round(f * R)); rs = int(round(f * R / DS[ds]["ratio"]))
        wf = max(5, int(round(k * rf / R))); ws = max(5, int(round(k * rs / R)))
        out.append(win(cv_sc[s_][0], rs, ws) - win(cv_fa[s_][0], rf, wf))
    return st.mean(out)
MB = {}
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6), sharey=False)
for ax, ds in zip(axes, DS):
    for p in ("full", "pp"):
        for opt in OPTS:
            for a in ALPHAS:
                ys = [margin_at(ds, p, opt, a, f) for f in FRACS]
                MB[(ds, p, opt, a)] = ys
                ax.plot(FRACS, ys, color="#1f5fa8" if p == "full" else "#16876b", lw=0.8, alpha=0.75,
                        ls="-" if opt == "Adam" else "--", marker="o", ms=2.2)
    ax.axhline(0, color="#333", lw=0.6)
    ax.set_xticks(FRACS); ax.set_xticklabels(["25%", "50%", "75%", "100%"])
    ax.set_xlabel("Common traffic budget (share of FedAvg's full run)"); ax.set_title(DS[ds]["name"])
    ax.grid(lw=0.3, alpha=0.6)
    for s_ in ("top", "right"): ax.spines[s_].set_visible(False)
axes[0].set_ylabel("SCAFFOLD $-$ FedAvg (pp)")
from matplotlib.lines import Line2D
hl = [Line2D([], [], color="#1f5fa8", lw=1, label="Full"), Line2D([], [], color="#16876b", lw=1, label="Partial"),
      Line2D([], [], color="#555", lw=1, ls="-", label="Adam"), Line2D([], [], color="#555", lw=1, ls="--", label="SGD")]
fig.legend(handles=hl, frameon=False, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.06))
fig.tight_layout(); fig.savefig(FIG / "fig_budgets.pdf"); plt.close(fig)
cnt = {ds: [sum(MB[(ds, p, o, a)][i] > 0 for p in ("full", "pp") for o in OPTS for a in ALPHAS) for i in range(4)] for ds in DS}
print("SCAFFOLD ahead at budget fractions", FRACS, cnt)

# break-even point: how many FedAvg rounds of traffic one round must cost for SCAFFOLD to be cheaper overall
L = [r"\begin{table}[t]", r"\centering",
     r"\caption{Break-even coordination cost per round, PlantVillage, partial participation (seed 42), from Eq.~(\ref{eq:breakeven}). $R_{\mathrm{FA}}-R_{\mathrm{SC}}$ is the number of rounds SCAFFOLD saves in reaching FedAvg's endpoint "
     r"(Table~\ref{tab:reach}) and $B_{\mathrm{SC}}-B_{\mathrm{FA}}$ the extra data it sends. SCAFFOLD is cheaper only if the coordination cost of one round, converted into data at the price of transmission, exceeds the ratio; "
     r"the ratio is given in megabytes and in multiples of the traffic of one FedAvg round (23.5\,MB).}",
     r"\label{tab:breakeven}", r"\footnotesize", r"\setlength{\tabcolsep}{2.5pt}",
     r"\begin{tabular}{@{}llrrrr@{}}", r"\toprule",
     r"Opt. & Part. & \makecell[r]{Rounds\\saved} & \makecell[r]{Extra\\GB} & \makecell[r]{MB per\\round} & \makecell[r]{FedAvg\\rounds} \\", r"\midrule"]
c_fa_mb = gb("pv", "FedAvg", 1, 10) * 1000
BE = []
for (opt, a, rf, rs, gf, gs) in REACH:
    if rf is None or rs is None:
        L.append(f"{opt} & {ALAB[a]} & \\multicolumn{{4}}{{c}}{{target not reached}} " + r"\\"); continue
    dR, dB = rf - rs, gs - gf
    if dR <= 0:
        L.append(f"{opt} & {ALAB[a]} & {dR} & {dB:.1f} & \\multicolumn{{2}}{{c}}{{never cheaper}} " + r"\\"); BE.append((opt, a, dR, dB, None)); continue
    mb = dB * 1000 / dR; BE.append((opt, a, dR, dB, mb))
    L.append(f"{opt} & {ALAB[a]} & {dR} & {dB:.1f} & {mb:.1f} & {mb / c_fa_mb:.2f} " + r"\\")
L += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
(HERE / "tab_breakeven.tex").write_text("\n".join(L))
print("break-even", BE, "fedavg round MB", round(c_fa_mb, 2))
