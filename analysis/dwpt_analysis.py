"""Analysis of the pretrained DeepWeeds branch (Kaggle), reads json only, does not train.
Keeps the definitions of the manuscript: Eq. costavg/costsc (bytes), tab:reach (reaching FedAvg's target), Eq. breakeven."""
import json, numpy as np
from pathlib import Path
from scipy import stats
H = Path(__file__).resolve().parent.parent
SEEDS = [42, 7, 2024]
# MobileNetV2 (alpha 1, include_top=False, pooling avg) 2,257,984 parameters, 2,223,872 trainable (Keras docs) + Dense 1280->9
D = 2_257_984 + 1280 * 9 + 9          # d: all weights sent
DC = 2_223_872 + 1280 * 9 + 9         # d_c: control variates on the trainable parameters
RATIO = 1 + DC / D
CELLS = {"FULL": dict(S=4, W=10, MA=4), "PP": dict(S=2, W=25, MA=10)}   # MA = 0.4 x W as in the manuscript (20/50)
def mb_round(alg, S): return 2 * S * D * (RATIO if alg == "scaffold" else 1) * 4 / 1e6
def load(c, a, s): return json.load(open(H / f"out_core_{s}/results/DWPT_{c}_ADAM_{a}/seed_{s}.json"))
def reach(y, tgt, w):
    m = np.convolve(y, np.ones(w) / w, mode="valid"); i = np.flatnonzero(m >= tgt)
    return int(i[0] + w) if len(i) else None
def holm(ps):
    o = np.argsort(ps); adj = np.empty(len(ps)); run = 0
    for k, i in enumerate(o): run = max(run, (len(ps) - k) * ps[i]); adj[i] = min(1, run)
    return adj
out = {"d": D, "d_c": DC, "ratio": RATIO, "cells": {}}
for c, P in CELLS.items():
    acc = {}; sec = {}; rch = []
    for a in ("fedavg", "scaffold"):
        acc[a] = []; acc[a + "_B"] = []; sec[a] = []
        for s in SEEDS:
            r = load(c, a, s)["rounds"]; y = np.array([x["accuracy"] for x in r]); R = len(y)
            acc[a].append(y[-P["W"]:].mean())
            acc[a + "_B"].append(y[R // 2 - P["W"]:R // 2].mean() if a == "scaffold" else y[-P["W"]:].mean())
            sec[a].append(np.median([x["sec"] for x in r]))
    for s_i, s in enumerate(SEEDS):
        tgt = acc["fedavg"][s_i]
        yf = np.array([x["accuracy"] for x in load(c, "fedavg", s)["rounds"]])
        ys = np.array([x["accuracy"] for x in load(c, "scaffold", s)["rounds"]])
        rch.append((reach(yf, tgt, P["MA"]), reach(ys, tgt, P["MA"])))
    cell = {"S": P["S"], "mb_round": {a: mb_round(a, P["S"]) for a in ("fedavg", "scaffold")},
            "acc": {k: [float(v) for v in vs] for k, vs in acc.items()},
            "sec_round_median": {a: float(np.mean(v)) for a, v in sec.items()}, "reach": rch}
    for lab, k in (("round", ""), ("byte", "_B")):
        d = np.array(acc["scaffold" + k]) - np.array(acc["fedavg" + k])
        se = d.std(ddof=1) / np.sqrt(3); t = stats.t.ppf(.975, 2)
        cell["d_" + lab] = dict(mean=float(d.mean()), lo=float(d.mean() - t * se), hi=float(d.mean() + t * se),
                                p=float(stats.ttest_rel(acc["scaffold" + k], acc["fedavg" + k]).pvalue))
    # traffic to target + break-even, only seeds where both reach the target
    both = [(f, s_) for f, s_ in rch if f and s_]
    if both:
        Rf, Rs = np.mean([b[0] for b in both]), np.mean([b[1] for b in both])
        Bf, Bs = Rf * cell["mb_round"]["fedavg"], Rs * cell["mb_round"]["scaffold"]
        cell["reach_mean"] = dict(n=len(both), R_fa=Rf, R_sc=Rs, MB_fa=Bf, MB_sc=Bs,
                                  breakeven_MB_per_round=(Bs - Bf) / (Rf - Rs) if Rf > Rs else None)
        # break-even bandwidth in time: clients in parallel, compute = sec/S, symmetric link B (Mbit/s)
        tf = cell["sec_round_median"]["fedavg"] / P["S"]; ts = cell["sec_round_median"]["scaffold"] / P["S"]
        kf = cell["mb_round"]["fedavg"] / P["S"] * 8; ks = cell["mb_round"]["scaffold"] / P["S"] * 8   # Mbit per client
        num, den = Rs * ks - Rf * kf, Rf * tf - Rs * ts
        cell["reach_mean"]["breakeven_Mbps"] = num / den if (Rf > Rs and den > 0) else None
    out["cells"][c] = cell
for lab in ("round", "byte"):
    ps = [out["cells"][c]["d_" + lab]["p"] for c in CELLS]
    for c, pa in zip(CELLS, holm(np.array(ps))): out["cells"][c]["d_" + lab]["p_holm"] = float(pa)
json.dump(out, open(H / "analysis/dwpt_numbers.json", "w"), indent=1)
print(json.dumps(out, indent=1, default=str)[:4000])
