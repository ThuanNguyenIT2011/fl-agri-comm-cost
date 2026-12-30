"""Tables and figures for PlantVillage split by leaf, 17/10/2026.
Reads results_pvl/; CIFAR-10 comes from make_assets.CELLS. No number is typed by hand.
Scores as fixed before the runs: mean of the last 50 rounds; equal traffic = SCAFFOLD round 500 (window 25) vs FedAvg round 1000;
95% t interval (df 2), two-sided paired p, Holm over 8 settings. No pass/fail gate."""
import json, math, statistics as st
from pathlib import Path
import numpy as np
from scipy import stats
import make_assets as M
plt = M.plt

HERE = M.HERE; NEW = HERE / "results_pvl"; FIG = M.FIG
R, K, S = 1000, 50, 10
SEEDS = (42, 7, 2024)
ALPHAS, ALAB, OPTS, COL = M.ALPHAS, M.ALAB, M.OPTS, M.COL
RATIO = M.DS["pv"]["ratio"]
gb = lambda algo, rounds: M.gb("pv", algo, rounds, S)

def ddir(opt, a, algo, ps=43):
    s = "SGD_" if opt == "SGD" else ""; t = "iid" if a == "iid" else f"a{a}"
    pre = "" if ps == 43 else f"PS{ps}_"
    return NEW / f"PVL_{pre}PP_{s}n100_{t}_{algo.lower()}"

def load(d):
    out = {}
    for f in sorted(d.glob("seed_*.json")):
        h = json.load(open(f)); r = [x for x in h["rounds"] if x["round"] > 0 and "accuracy" in x]
        y = np.array([x["accuracy"] * 100 for x in r]); assert len(y) == R, (d, len(y))
        f1 = np.array([x.get("macro_f1", np.nan) * 100 for x in r])
        out[h["seed"]] = dict(acc=y, f1=f1, h=h.get("wall_time_sec", 0) / 3600)
    return out

win = M.win
def f1w(X, end=R, k=K):
    v = X["f1"][max(0, end - k):end]; return float(np.nanmean(v))
def reach(y, tgt): return M.reach(y, tgt)

def tstat(d):
    d = np.asarray(d, float); m, s = d.mean(), d.std(ddof=1); n = len(d)
    h = stats.t.ppf(.975, n - 1) * s / math.sqrt(n)
    return dict(m=float(m), sd=float(s), lo=float(m - h), hi=float(m + h), p=float(stats.ttest_1samp(d, 0).pvalue), v=d.tolist())

def holm(ps):
    ps = np.asarray(ps); o = np.argsort(ps); m = len(ps); adj = np.empty(m); run = 0.0
    for i, j in enumerate(o):
        run = max(run, (m - i) * ps[j]); adj[j] = min(1.0, run)
    return adj.tolist()

# ------------------------------------------------------------------ numbers of 8 settings x 3 seeds
C = {}
for opt in OPTS:
    for a in ALPHAS:
        F, Sc = load(ddir(opt, a, "FedAvg")), load(ddir(opt, a, "SCAFFOLD"))
        assert set(SEEDS) <= set(F) and set(SEEDS) <= set(Sc), (opt, a)
        fa = [win(F[s]["acc"], R, K) for s in SEEDS]; sc = [win(Sc[s]["acc"], R, K) for s in SEEDS]
        dR = [b - c for b, c in zip(sc, fa)]
        dB = [win(Sc[s]["acc"], R // 2, K // 2) - win(F[s]["acc"], R, K) for s in SEEDS]
        dF = [f1w(Sc[s]) - f1w(F[s]) for s in SEEDS]
        fa_f1 = [f1w(F[s]) for s in SEEDS]; sc_f1 = [f1w(Sc[s]) for s in SEEDS]
        rch = []
        for s in SEEDS:
            tgt = win(F[s]["acc"], R, K)
            rf, rs = reach(F[s]["acc"], tgt), reach(Sc[s]["acc"], tgt)
            rch.append((rf, rs))
        bud = []
        for f in (0.25, 0.5, 0.75, 1.0):
            rf = int(round(f * R)); rs = int(round(f * R / RATIO))
            wf = max(5, int(round(K * rf / R))); ws = max(5, int(round(K * rs / R)))
            bud.append(st.mean(win(Sc[s]["acc"], rs, ws) - win(F[s]["acc"], rf, wf) for s in SEEDS))
        sdlast = st.mean(float(np.std(F[s]["acc"][-K:])) for s in SEEDS)
        C[(opt, a)] = dict(fa=fa, sc=sc, R=tstat(dR), B=tstat(dB), F1=tstat(dF), fa_f1=fa_f1, sc_f1=sc_f1,
                           reach=rch, bud=bud, sdlast=sdlast,
                           curves={al: np.mean([X[s]["acc"] for s in SEEDS], axis=0) for al, X in (("FedAvg", F), ("SCAFFOLD", Sc))},
                           hours={al: [X[s]["h"] for s in SEEDS] for al, X in (("FedAvg", F), ("SCAFFOLD", Sc))})
KEYS = [(o, a) for o in OPTS for a in ALPHAS]
for fld in ("R", "B", "F1"):
    for k_, p_ in zip(KEYS, holm([C[k]["R" if fld == "R" else fld]["p"] for k in KEYS])):
        C[k_][fld]["holm"] = p_

# ------------------------------------------------------------------ partition seed (SGD, seed 42)
PS = {}
for a in ("0.3", "0.1"):
    for ps in (43, 44, 45):
        F, Sc = load(ddir("SGD", a, "FedAvg", ps))[42], load(ddir("SGD", a, "SCAFFOLD", ps))[42]
        PS[(a, ps)] = dict(fa=win(F["acc"], R, K), sc=win(Sc["acc"], R, K),
                           dR=win(Sc["acc"], R, K) - win(F["acc"], R, K),
                           dB=win(Sc["acc"], R // 2, K // 2) - win(F["acc"], R, K))

# ------------------------------------------------------------------ earlier grid (image-level split, seed 42) in the same 8 settings
OLD = {k: M.CELLS[("pv", "pp") + k] for k in KEYS}

# ------------------------------------------------------------------ GPU hours
hrs = 0.0
for d in NEW.glob("PVL_*"):
    for f in d.glob("seed_*.json"): hrs += json.load(open(f)).get("wall_time_sec", 0) / 3600
hrs_core = sum(sum(C[k]["hours"][al]) for k in KEYS for al in ("FedAvg", "SCAFFOLD"))

def pm(t, bold_p=None):
    s = rf"{t['m']:+.2f}$\pm${t['sd']:.2f}"
    return s

# ------------------------------------------------------------------ main table
L = [r"\begin{table*}[t]", r"\centering",
     r"\caption{PlantVillage on the leaf-grouped split, partial participation (10 of 100 participants per round, 1\,000 rounds): "
     r"test accuracy (\%, mean of the last 50 rounds) of FedAvg and SCAFFOLD, mean over seeds 42, 7 and 2024, and SCAFFOLD's margin "
     r"per round ($\Delta_R$) and at an equal communication budget ($\Delta_B$, Eq.~(\ref{eq:budget})), as mean$\pm$standard deviation over the "
     r"three seeds with the 95\% confidence interval ($t$, two degrees of freedom) and the two-sided paired $p$-value, unadjusted and Holm-adjusted over the eight settings. "
     r"$\Delta F_1$ is the margin in macro-$F_1$ over the same window.}", r"\label{tab:pvl}",
     r"\footnotesize", r"\setlength{\tabcolsep}{2.6pt}",
     r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}llrrrrrrrrr@{}}", r"\toprule",
     r" & & & & \multicolumn{3}{c}{Per round, $\Delta_R$} & \multicolumn{3}{c}{Equal budget, $\Delta_B$} & \\",
     r"\cmidrule(lr){5-7}\cmidrule(lr){8-10}",
     r"Opt. & Partition & FedAvg & SCAFFOLD & mean$\pm$sd & 95\% CI & $p$ / Holm & mean$\pm$sd & 95\% CI & $p$ / Holm & $\Delta F_1$ \\", r"\midrule"]
for o in OPTS:
    for i, a in enumerate(ALPHAS):
        c = C[(o, a)]
        def ci(t): return rf"[{t['lo']:+.2f}, {t['hi']:+.2f}]"
        def pp(t): return f"{t['p']:.3f} / {t['holm']:.3f}"
        L.append(" & ".join([o if i == 0 else "", ALAB[a], f"{st.mean(c['fa']):.2f}", f"{st.mean(c['sc']):.2f}",
                             pm(c["R"]), ci(c["R"]), pp(c["R"]), pm(c["B"]), ci(c["B"]), pp(c["B"]), f"{c['F1']['m']:+.2f}"]) + r" \\")
    if o == "Adam": L.append(r"\midrule")
L += [r"\bottomrule", r"\end{tabular*}", r"\end{table*}", ""]
(HERE / "tab_pvl.tex").write_text("\n".join(L))

# ------------------------------------------------------------------ partition-seed table + comparison with the image-level split
L = [r"\begin{table}[t]", r"\centering",
     r"\caption{Robustness of SCAFFOLD's margin on PlantVillage, partial participation. Top: the two SGD settings with the most concentrated labels, "
     r"re-partitioned with seeds 44 and 45 (training seed 42). Bottom: the eight settings on the image-level split used in an earlier version of this "
     r"study (seed 42), next to the leaf-grouped split (seed 42 and the three-seed mean).}", r"\label{tab:pvlrobust}",
     r"\footnotesize", r"\setlength{\tabcolsep}{2.4pt}",
     r"\begin{tabular}{@{}llrrrrrr@{}}", r"\toprule",
     r"\multicolumn{8}{@{}l}{(a) Partition seed, SGD} \\", r"\midrule",
     r" & & \multicolumn{3}{c}{$\Delta_R$} & \multicolumn{3}{c}{$\Delta_B$} \\", r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}",
     r" & & 43 & 44 & 45 & 43 & 44 & 45 \\", r"\midrule"]
for a in ("0.3", "0.1"):
    L.append(" & ".join(["SGD", ALAB[a]] + [f"{PS[(a, p)]['dR']:+.2f}" for p in (43, 44, 45)] + [f"{PS[(a, p)]['dB']:+.2f}" for p in (43, 44, 45)]) + r" \\")
L += [r"\midrule", r"\multicolumn{8}{@{}l}{(b) Image-level vs leaf-grouped split} \\", r"\midrule",
      r" & & \multicolumn{3}{c}{$\Delta_R$} & \multicolumn{3}{c}{$\Delta_B$} \\", r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}",
      r"Opt. & Part. & image & leaf$_{42}$ & leaf$_3$ & image & leaf$_{42}$ & leaf$_3$ \\", r"\midrule"]
for o in OPTS:
    for i, a in enumerate(ALPHAS):
        c, od = C[(o, a)], OLD[(o, a)]
        L.append(" & ".join([o if i == 0 else "", ALAB[a], f"{od['d_sc']:+.2f}", f"{c['R']['v'][0]:+.2f}", f"{c['R']['m']:+.2f}",
                             f"{od['d_bg']:+.2f}", f"{c['B']['v'][0]:+.2f}", f"{c['B']['m']:+.2f}"]) + r" \\")
L += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
(HERE / "tab_pvlrobust.tex").write_text("\n".join(L))

# ------------------------------------------------------------------ traffic-to-target + break-even table (mean of 3 seeds)
c_fa_mb = gb("FedAvg", 1) * 1000
L = [r"\begin{table}[t]", r"\centering",
     r"\caption{PlantVillage, leaf-grouped split, partial participation: rounds and data each method needs to reach FedAvg's own endpoint "
     r"(its last-50 mean in the same seed), counted at the first round where the 20-round moving average reaches it, mean over the seeds in which both "
     r"methods reach it ($n$ of 3). The last two columns give the break-even coordination cost of Eq.~(\ref{eq:breakeven}) in megabytes per round and in multiples "
     r"of one FedAvg round (%.1f\,MB); a dash means SCAFFOLD saved no rounds.}" % c_fa_mb, r"\label{tab:reach}",
     r"\footnotesize", r"\setlength{\tabcolsep}{2.2pt}",
     r"\begin{tabular}{@{}llrrrrrrr@{}}", r"\toprule",
     r" & & & \multicolumn{2}{c}{Rounds} & \multicolumn{2}{c}{GB} & \multicolumn{2}{c}{Break-even} \\",
     r"\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}",
     r"Opt. & Part. & $n$ & FedAvg & SCAF. & FedAvg & SCAF. & MB & rnds \\", r"\midrule"]
REACH = {}
for o in OPTS:
    for i, a in enumerate(ALPHAS):
        rr = [(rf, rs) for rf, rs in C[(o, a)]["reach"] if rf and rs]
        n = len(rr)
        if n == 0:
            L.append(f"{o if i == 0 else ''} & {ALAB[a]} & 0 & \\multicolumn{{6}}{{c}}{{target not reached}} \\\\"); REACH[(o, a)] = None; continue
        mf, ms = st.mean(r[0] for r in rr), st.mean(r[1] for r in rr)
        gf, gs = gb("FedAvg", mf), gb("SCAFFOLD", ms)
        ratios = [gb("SCAFFOLD", r[1]) / gb("FedAvg", r[0]) for r in rr]
        dR, dB = mf - ms, gs - gf
        be = dB * 1000 / dR if dR > 0 else None
        REACH[(o, a)] = dict(n=n, mf=mf, ms=ms, gf=gf, gs=gs, ratio=(min(ratios), max(ratios)), be=be,
                             seeds_sc_first=sum(r[1] < r[0] for r in rr))
        L.append(" & ".join([o if i == 0 else "", ALAB[a], str(n), f"{mf:.0f}", f"{ms:.0f}", f"{gf:.1f}", f"{gs:.1f}",
                             f"{be:.1f}" if be else "--", f"{be / c_fa_mb:.2f}" if be else "--"]) + r" \\")
    if o == "Adam": L.append(r"\midrule")
L += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
(HERE / "tab_reach.tex").write_text("\n".join(L))

# ------------------------------------------------------------------ margin table: CIFAR 16 + PlantVillage by leaf 8
def fmt(v, s=None, pv=None):
    return M.fmt(v, s, pv)
CC = M.CELLS
L = [r"\begin{table*}[t]", r"\centering",
     r"\caption{SCAFFOLD's margin over FedAvg (percentage points), scored per round and at an equal communication budget, in the 16 CIFAR-10 settings "
     r"and the eight PlantVillage settings with partial participation (leaf-grouped split). SCAFFOLD moves %.3f$\times$ the bytes of FedAvg per round, so an equal "
     r"budget buys it half the rounds. Values with $\pm$ are the mean and standard deviation over seeds 7, 42 and 2024 (bold: $p<0.05$, paired $t$-test, unadjusted; "
     r"Table~\ref{tab:pvl} gives the Holm-adjusted values); $\dagger$ marks a single-seed margin. The last column reports whether the two datasets agree in sign "
     r"under each unit (R: per round, B: per byte). PlantVillage was run on the leaf-grouped split under partial participation only, so the full-participation cells are empty (--); the full-participation results on the earlier image-level split are in Appendix~\ref{app:imagegrid}.}" % RATIO, r"\label{tab:transfer}",
     r"\small", r"\setlength{\tabcolsep}{4pt}",
     r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lllrrrrc@{}}", r"\toprule",
     r" & & & \multicolumn{2}{c}{CIFAR-10} & \multicolumn{2}{c}{PlantVillage (leaf split)} & Sign agrees \\",
     r"\cmidrule(lr){4-5}\cmidrule(lr){6-7}",
     r"Participation & Optimizer & Partition & per round & per byte & per round & per byte & R / B \\", r"\midrule"]
sgn = lambda v: v > 0
agree_r = agree_b = 0
for p, plab in (("full", "Full"), ("pp", "Partial")):
    for oi, o in enumerate(OPTS):
        for i, a in enumerate(ALPHAS):
            c = CC[("cifar", p, o, a)]
            row = [plab if (oi == 0 and i == 0) else "", o if i == 0 else "", ALAB[a],
                   fmt(c["d_sc"], c["sd_sc"], c["p_sc"]), fmt(c["d_bg"], c["sd_bg"], c["p_bg"])]
            if p == "pp":
                v = C[(o, a)]
                ar = sgn(c["d_sc"]) == sgn(v["R"]["m"]); ab = sgn(c["d_bg"]) == sgn(v["B"]["m"])
                agree_r += ar; agree_b += ab
                row += [fmt(v["R"]["m"], v["R"]["sd"], v["R"]["p"]), fmt(v["B"]["m"], v["B"]["sd"], v["B"]["p"]),
                        ("yes" if ar else "no") + " / " + ("yes" if ab else "no")]
            else:
                row += ["--", "--", "--"]
            L.append(" & ".join(row) + r" \\")
        if not (p == "pp" and o == "SGD"): L.append(r"\midrule" if o == "SGD" else r"\cmidrule(l){2-8}")
L += [r"\midrule", rf"\multicolumn{{7}}{{@{{}}l}}{{Partial-participation settings in which the two datasets agree in sign}} & {agree_r}/8 / {agree_b}/8 \\",
      r"\bottomrule", r"\end{tabular*}", r"\end{table*}", ""]
(HERE / "tab_transfer.tex").write_text("\n".join(L))

# ------------------------------------------------------------------ figure: margins per round and per byte
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.7), gridspec_kw=dict(width_ratios=[1.25, 1]))
ax = axes[0]; labs, xr, xb = [], [], []
for p in ("full", "pp"):
    for o in OPTS:
        for a in ALPHAS:
            c = CC[("cifar", p, o, a)]
            labs.append(f"{'Full' if p=='full' else 'Partial'}, {o}, " + ('IID' if a == 'iid' else rf'$\alpha$={a}'))
            xr.append(c["d_sc"]); xb.append(c["d_bg"])
yy = np.arange(len(labs))[::-1]
for y_, r_, b_ in zip(yy, xr, xb): ax.plot([r_, b_], [y_, y_], color="#b5b5b5", lw=0.8, zorder=1)
ax.scatter(xr, yy, s=14, color=COL["SCAFFOLD"], label="per round", zorder=2)
ax.scatter(xb, yy, s=14, facecolor="white", edgecolor="#333333", lw=0.8, label="equal budget", zorder=3)
ax.set_yticks(yy); ax.set_yticklabels(labs, fontsize=6); ax.set_title("CIFAR-10")
ax = axes[1]; labs = []
yy2 = np.arange(len(KEYS))[::-1]
for y_, k in zip(yy2, KEYS):
    c = C[k]; labs.append(f"Partial, {k[0]}, " + ('IID' if k[1] == 'iid' else rf'$\alpha$={k[1]}'))
    ax.plot([c["R"]["m"], c["B"]["m"]], [y_, y_], color="#b5b5b5", lw=0.8, zorder=1)
    ax.errorbar(c["R"]["m"], y_, xerr=c["R"]["sd"], fmt="o", ms=3.6, color=COL["SCAFFOLD"], lw=0.7, capsize=1.5, zorder=2)
    ax.errorbar(c["B"]["m"], y_, xerr=c["B"]["sd"], fmt="o", ms=3.6, mfc="white", mec="#333333", ecolor="#333333", lw=0.7, capsize=1.5, zorder=3)
ax.set_yticks(yy2); ax.set_yticklabels(labs, fontsize=6); ax.set_title("PlantVillage, leaf split (mean $\\pm$ sd, 3 seeds)")
for ax in axes:
    ax.axvline(0, color="#333333", lw=0.6); ax.set_xlabel("SCAFFOLD $-$ FedAvg (pp)"); ax.grid(axis="x", lw=0.3, alpha=0.6)
    for s_ in ("top", "right"): ax.spines[s_].set_visible(False)
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, frameon=False, loc="upper center", ncol=2, fontsize=7, bbox_to_anchor=(0.5, 1.04))
fig.tight_layout(); fig.savefig(FIG / "fig_margins.pdf"); plt.close(fig)

# ------------------------------------------------------------------ figure: several budget levels
FR = [0.25, 0.5, 0.75, 1.0]
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6))
ax = axes[0]
for p in ("full", "pp"):
    for o in OPTS:
        for a in ALPHAS:
            ax.plot(FR, M.MB[("cifar", p, o, a)], color="#1f5fa8" if p == "full" else "#16876b", lw=0.8, alpha=0.75,
                    ls="-" if o == "Adam" else "--", marker="o", ms=2.2)
ax.set_title("CIFAR-10")
ax = axes[1]
for o in OPTS:
    for a in ALPHAS:
        ax.plot(FR, C[(o, a)]["bud"], color="#16876b", lw=0.8, alpha=0.75, ls="-" if o == "Adam" else "--", marker="o", ms=2.2)
ax.set_title("PlantVillage, leaf split (3-seed mean)")
for ax in axes:
    ax.axhline(0, color="#333", lw=0.6); ax.set_xticks(FR); ax.set_xticklabels(["25%", "50%", "75%", "100%"])
    ax.set_xlabel("Common traffic budget (share of FedAvg's full run)"); ax.grid(lw=0.3, alpha=0.6)
    for s_ in ("top", "right"): ax.spines[s_].set_visible(False)
axes[0].set_ylabel("SCAFFOLD $-$ FedAvg (pp)")
from matplotlib.lines import Line2D
hl = [Line2D([], [], color="#1f5fa8", lw=1, label="Full"), Line2D([], [], color="#16876b", lw=1, label="Partial"),
      Line2D([], [], color="#555", lw=1, ls="-", label="Adam"), Line2D([], [], color="#555", lw=1, ls="--", label="SGD")]
fig.legend(handles=hl, frameon=False, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.06))
fig.tight_layout(); fig.savefig(FIG / "fig_budgets.pdf"); plt.close(fig)
bud_ahead = [sum(C[k]["bud"][i] > 0 for k in KEYS) for i in range(4)]
cif_ahead = [sum(M.MB[("cifar", p, o, a)][i] > 0 for p in ("full", "pp") for o in OPTS for a in ALPHAS) for i in range(4)]

# ------------------------------------------------------------------ figure: transfer (partial, 8 settings)
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8))
RHO = {}
for ax, (fc, fp, t) in zip(axes, [("d_sc", "R", "Per round"), ("d_bg", "B", "Equal traffic")]):
    xv = [CC[("cifar", "pp") + k][fc] for k in KEYS]; yv = [C[k][fp]["m"] for k in KEYS]; ye = [C[k][fp]["sd"] for k in KEYS]
    RHO[fp] = M.spearman(xv, yv)
    for o, m in (("Adam", "^"), ("SGD", "D")):
        sel = [i for i, k in enumerate(KEYS) if k[0] == o]
        ax.errorbar([xv[i] for i in sel], [yv[i] for i in sel], yerr=[ye[i] for i in sel], fmt=m, ms=4, color="#16876b",
                    mfc="none" if o == "SGD" else "#16876b", lw=0.6, capsize=1.5, label=f"Partial, {o}")
    ax.axhline(0, color="#333", lw=0.6); ax.axvline(0, color="#333", lw=0.6)
    ax.set_title(f"{t} (Spearman $\\rho$ = {RHO[fp]:.2f})")
    ax.set_xlabel("SCAFFOLD $-$ FedAvg on CIFAR-10 (pp)"); ax.set_ylabel("on PlantVillage, leaf split (pp)")
    ax.grid(lw=0.3, alpha=0.6)
    for s_ in ("top", "right"): ax.spines[s_].set_visible(False)
axes[0].legend(frameon=False, fontsize=6.5, loc="lower right")
fig.tight_layout(); fig.savefig(FIG / "fig_transfer.pdf"); plt.close(fig)

# ------------------------------------------------------------------ figure: learning curves (mean of 3 seeds)
fig, axes = plt.subplots(2, 4, figsize=(7.0, 3.6), sharex=True)
for r_, o in enumerate(OPTS):
    for c_, a in enumerate(ALPHAS):
        ax = axes[r_, c_]
        for al in ("FedAvg", "SCAFFOLD"):
            y = C[(o, a)]["curves"][al]; ys = np.convolve(y, np.ones(20) / 20, mode="valid")
            ax.plot(np.arange(20, len(y) + 1), ys, color=COL[al], lw=0.9, label=al)
        ax.set_ylim(80, 100); ax.grid(lw=0.3, alpha=0.6)
        ax.set_title(f"{o}, " + ("IID" if a == "iid" else rf"$\alpha={a}$"))
        for s_ in ("top", "right"): ax.spines[s_].set_visible(False)
        if r_ == 1: ax.set_xlabel("Round")
    axes[r_, 0].set_ylabel("Accuracy (%), 20-rnd mean")
h, l = axes[0, 0].get_legend_handles_labels()
fig.legend(h, l, frameon=False, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.04))
fig.tight_layout(); fig.savefig(FIG / "fig_pv_curves.pdf"); plt.close(fig)

# ------------------------------------------------------------------ figure: accuracy against GB, two settings
pick = [("SGD", "0.3", "SGD, $\\alpha=0.3$"), ("Adam", "0.1", "Adam, $\\alpha=0.1$")]
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.4))
for ax, (o, a, title) in zip(axes, pick):
    for al in ("FedAvg", "SCAFFOLD"):
        y = C[(o, a)]["curves"][al]; w = 20; ys = np.convolve(y, np.ones(w) / w, mode="valid")
        ax.plot([gb(al, r) for r in range(w, len(y) + 1)], ys, color=COL[al], lw=1.0, label=al)
    ax.axvline(gb("FedAvg", R), color="#333333", lw=0.7, ls=":")
    ax.set_ylim(85, 100); ax.set_title(title); ax.set_xlabel("Data communicated (GB, both directions)"); ax.grid(lw=0.3, alpha=0.6)
    for s_ in ("top", "right"): ax.spines[s_].set_visible(False)
axes[0].set_ylabel("Test accuracy (%), 20-round mean"); axes[0].legend(frameon=False, loc="lower right")
fig.tight_layout(); fig.savefig(FIG / "fig_pv_bytes.pdf"); plt.close(fig)

# ------------------------------------------------------------------ partition of the training set split by leaf
import sys
sys.path.insert(0, str(M.ROOT))
from src.data import build_partitions
y = np.load(HERE / "pvl_ytrain.npy"); yl = y.reshape(-1).astype(int)
PART = {}; CNT = {}
for a in ALPHAS:
    cfg = {"scheme": "iid", "seed": 43} if a == "iid" else {"scheme": "dirichlet", "seed": 43, "alpha": float(a)}
    parts = build_partitions(y, cfg, 100, 43)
    sizes = [len(p) for p in parts]; cls = [len(np.unique(yl[p])) for p in parts]
    top = [np.bincount(yl[p], minlength=38).max() / len(p) for p in parts]
    PART[a] = dict(size=[int(np.median(sizes)), min(sizes), max(sizes)], cls=[int(np.median(cls)), min(cls), max(cls)],
                   top=round(100 * float(np.median(top))))
    CNT[a] = [np.bincount(yl[p], minlength=38).tolist() for p in parts[:20]]
json.dump(CNT, open(HERE / "pvl_partition_counts.json", "w"))
from matplotlib.colors import LogNorm
fig, axes = plt.subplots(1, 4, figsize=(7.0, 2.5), sharey=True)
vmax = max(max(max(r) for r in m) for m in CNT.values())
for ax, a in zip(axes, ALPHAS):
    m = np.array(CNT[a]).T
    im = ax.imshow(np.where(m > 0, m, np.nan), aspect="auto", cmap="YlGn", norm=LogNorm(vmin=1, vmax=vmax))
    ax.set_facecolor("#f4f4f4"); ax.set_title({"iid": "IID"}.get(a, rf"$\alpha={a}$"))
    ax.set_xlabel("Participant"); ax.set_xticks([0, 9, 19]); ax.set_xticklabels(["1", "10", "20"])
axes[0].set_ylabel("Class (38)"); axes[0].set_yticks([0, 10, 20, 30, 37]); axes[0].set_yticklabels(["1", "11", "21", "31", "38"])
cb = fig.colorbar(im, ax=axes, fraction=0.02, pad=0.01); cb.set_label("Images (log scale; grey = none)", fontsize=7)
fig.savefig(FIG / "fig_pv_partition.pdf"); plt.close(fig)
cnt_cls = np.bincount(yl, minlength=38)

# ------------------------------------------------------------------ numbers used in the text
cif = [CC[("cifar", p, o, a)] for p in ("full", "pp") for o in OPTS for a in ALPHAS]
pvl = [C[k] for k in KEYS]
def flips(pairs, thr=0.0): return sum(r > thr and b < -thr for r, b in pairs)
cp = [(c["d_sc"], c["d_bg"]) for c in cif]; vp = [(c["R"]["m"], c["B"]["m"]) for c in pvl]
cpp = [(CC[("cifar", "pp") + k]["d_sc"], CC[("cifar", "pp") + k]["d_bg"]) for k in KEYS]
base = lambda xs: sum(x > 0 for x in xs)
cR = base([CC[("cifar", "pp") + k]["d_sc"] for k in KEYS]); vR = base([C[k]["R"]["m"] for k in KEYS])
cB = base([CC[("cifar", "pp") + k]["d_bg"] for k in KEYS]); vB = base([C[k]["B"]["m"] for k in KEYS])
chance = lambda x, y_, n=8: n * ((x / n) * (y_ / n) + (1 - x / n) * (1 - y_ / n))
sgdk = [k for k in KEYS if k[0] == "SGD"]
T = dict(
    hours_all=hrs, hours_core=hrs_core,
    split=dict(train=int(len(yl)), cls_min=int(cnt_cls.min()), cls_max=int(cnt_cls.max()), cls_max_share=float(cnt_cls.max() / len(yl))),
    part=PART,
    pvl_acc_range=[min(min(c["fa"] + c["sc"]) for c in pvl), max(max(c["fa"] + c["sc"]) for c in pvl)],
    pvl_meanacc_range=[min(min(st.mean(c["fa"]), st.mean(c["sc"])) for c in pvl), max(max(st.mean(c["fa"]), st.mean(c["sc"])) for c in pvl)],
    pvl_R={f"{k[0]}|{k[1]}": C[k]["R"] for k in KEYS}, pvl_B={f"{k[0]}|{k[1]}": C[k]["B"] for k in KEYS},
    pvl_F1={f"{k[0]}|{k[1]}": C[k]["F1"] for k in KEYS},
    pvl_sdlast={f"{k[0]}|{k[1]}": C[k]["sdlast"] for k in KEYS},
    pvl_R_pos=vR, pvl_R_gt05=sum(abs(C[k]["R"]["m"]) > 0.5 for k in KEYS), pvl_B_neg=8 - vB,
    pvl_B_lt05=sum(C[k]["B"]["m"] < -0.5 for k in KEYS),
    pvl_B_seedpairs_neg=sum(v < 0 for k in KEYS for v in C[k]["B"]["v"]),
    pvl_R_seedpairs_pos=sum(v > 0 for k in KEYS for v in C[k]["R"]["v"]),
    flips=dict(cifar=flips(cp), pvl=flips(vp), cifar_05=flips(cp, .5), pvl_05=flips(vp, .5)),
    fedavg_ge_budget=dict(cifar=sum(b <= 0 for _, b in cp), pvl=sum(b <= 0 for _, b in vp)),
    sgd=dict(cifar_flips=flips([cp[i] for i in range(16) if (i // 4) % 2 == 1]),
             cifar_ge=sum(cp[i][1] <= 0 for i in range(16) if (i // 4) % 2 == 1),
             pvl_flips=flips([(C[k]["R"]["m"], C[k]["B"]["m"]) for k in sgdk]),
             pvl_ge=sum(C[k]["B"]["m"] <= 0 for k in sgdk)),
    budgets=dict(cifar_sc_ahead=cif_ahead, pvl_sc_ahead=bud_ahead),
    transfer=dict(agree_r=agree_r, agree_b=agree_b, cifar_R_pos=cR, pvl_R_pos=vR, cifar_B_pos=cB, pvl_B_pos=vB,
                  chance_r=chance(cR, vR), chance_b=chance(cB, vB), rho=RHO,
                  adam_agree_r=sum((CC[("cifar", "pp") + k]["d_sc"] > 0) == (C[k]["R"]["m"] > 0) for k in KEYS if k[0] == "Adam")),
    reach={f"{k[0]}|{k[1]}": REACH[k] for k in KEYS}, fedavg_round_mb=c_fa_mb,
    partition_seed={f"{a}|{p}": PS[(a, p)] for a, p in PS},
    old_vs_new={f"{k[0]}|{k[1]}": dict(old_R=OLD[k]["d_sc"], old_B=OLD[k]["d_bg"], old_fa=OLD[k]["acc"]["FedAvg"],
                                       new_fa=st.mean(C[k]["fa"])) for k in KEYS},
    hours_ratio={f"{k[0]}|{k[1]}": st.mean(C[k]["hours"]["SCAFFOLD"]) / st.mean(C[k]["hours"]["FedAvg"]) for k in KEYS},
    hours_per_run={al: st.mean(h for k in KEYS for h in C[k]["hours"][al]) for al in ("FedAvg", "SCAFFOLD")},
)
json.dump(T, open(HERE / "pvl_numbers.json", "w"), indent=1, default=float)
print(json.dumps({k: v for k, v in T.items() if k not in ("pvl_R", "pvl_B", "pvl_F1")}, indent=1, default=lambda x: round(float(x), 3)))

# ------------------------------------------------------------------ cost table and figure: CIFAR-10 (full grid) + PlantVillage split by leaf
ALG3 = M.ALGOS
L = [r"\begin{table}[t]", r"\centering",
     r"\caption{Cost of one run. CIFAR-10 (reference grid, Appendix~\ref{app:cifar}): mean over the eight cells (four partitions, two optimizers) of each block, seed 42. "
     r"PlantVillage: leaf-grouped split, mean over the 24 runs (eight settings, three seeds) of each algorithm. "
     r"Hours are wall-clock on one GPU; gigabytes count both directions in float32 from Eqs.~(\ref{eq:costavg})--(\ref{eq:costsc}).}",
     r"\label{tab:cost}", r"\footnotesize", r"\setlength{\tabcolsep}{2pt}",
     r"\begin{tabular*}{\columnwidth}{@{\extracolsep{\fill}}lllrr@{}}", r"\toprule",
     r"Dataset & Participation & Algorithm & h/run & GB/run \\", r"\midrule"]
COST = []
for p, (Rc, kc, Sc_) in M.DS["cifar"]["parts"].items():
    for j, al in enumerate(ALG3):
        h_ = st.mean(M.CELLS[("cifar", p, o, a)]["hours"][al] for o in OPTS for a in ALPHAS)
        COST.append(("cifar", p, al, h_, M.gb("cifar", al, Rc, Sc_)))
        L.append(f"{'CIFAR-10' if (p == 'full' and j == 0) else ''} & {(f'Full, {Rc} rounds' if p == 'full' else f'Partial, {Rc} rounds') if j == 0 else ''} & {al} & {h_:.2f} & {M.gb('cifar', al, Rc, Sc_):.1f} \\\\")
L.append(r"\midrule")
for j, al in enumerate(("FedAvg", "SCAFFOLD")):
    h_ = T["hours_per_run"][al]; COST.append(("pv", "pp", al, h_, gb(al, R)))
    L.append(f"{'PlantVillage' if j == 0 else ''} & {'Partial, 1000 rounds' if j == 0 else ''} & {al} & {h_:.2f} & {gb(al, R):.1f} \\\\")
L += [r"\bottomrule", r"\end{tabular*}", r"\end{table}", ""]
(HERE / "tab_cost.tex").write_text("\n".join(L))
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.3))
groups = [("cifar", "full", "CIFAR-10\nfull"), ("cifar", "pp", "CIFAR-10\npartial"), ("pv", "pp", "PlantVillage\npartial (leaf split)")]
xs = np.arange(len(groups)); wbar = 0.26
for j, al in enumerate(ALG3):
    for gi, (ds, p, _) in enumerate(groups):
        row = [c for c in COST if c[0] == ds and c[1] == p and c[2] == al]
        if not row: continue
        axes[0].bar(xs[gi] + (j - 1) * wbar, row[0][4], wbar, color=COL[al], label=al if gi == 0 else None)
        axes[1].bar(xs[gi] + (j - 1) * wbar, row[0][3], wbar, color=COL[al], label=al if gi == 0 else None)
axes[0].set_ylabel("Traffic per run (GB)"); axes[1].set_ylabel("Training time per run (h)")
for ax in axes:
    ax.set_xticks(xs); ax.set_xticklabels([g[2] for g in groups], fontsize=6.5); ax.grid(axis="y", lw=0.3, alpha=0.6)
    for s_ in ("top", "right"): ax.spines[s_].set_visible(False)
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, frameon=False, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.07))
fig.tight_layout(); fig.savefig(FIG / "fig_cost.pdf"); plt.close(fig)
print("cost", [(c[0], c[1], c[2], round(c[3], 2)) for c in COST])
