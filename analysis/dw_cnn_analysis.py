"""Analysis of the DeepWeeds small-network branch, reads json only. Same definitions as dwpt_analysis.py."""
import json, numpy as np
from pathlib import Path
from scipy import stats
H = Path(__file__).resolve().parent
SEEDS = [42, 7, 2024]
D = 286560 + 1792 + (128 * 9 + 9)      # cnn_bn3, 9 classes (same formula as make_assets.py)
DC = 286560 + 896 + (128 * 9 + 9)
RATIO = 1 + DC / D
CELLS = {(p, o): dict(S=4 if p == "FULL" else 2, W=20 if p == "FULL" else 50, MA=8 if p == "FULL" else 20)
         for p in ("FULL", "PP") for o in ("ADAM", "SGD")}
def mb(alg, S): return 2 * S * D * (RATIO if alg == "scaffold" else 1) * 4 / 1e6
def load(p, o, a, s): return json.load(open(H / f"DW_{p}_{o}_{a}/seed_{s}.json"))
def curve(p, o, a, s): return np.array([r["accuracy"] for r in load(p, o, a, s)["rounds"] if r["round"] > 0])
def reach(y, t, w):
    m = np.convolve(y, np.ones(w) / w, mode="valid"); i = np.flatnonzero(m >= t)
    return int(i[0] + w) if len(i) else None
def holm(ps):
    o = np.argsort(ps); adj = np.empty(len(ps)); run = 0
    for k, i in enumerate(o): run = max(run, (len(ps) - k) * ps[i]); adj[i] = min(1, run)
    return adj
out = {"d": D, "d_c": DC, "ratio": RATIO, "cells": {}}
for (p, o), P in CELLS.items():
    acc = {k: [] for k in ("fedavg", "scaffold", "scaffold_B")}; f1 = {"fedavg": [], "scaffold": []}; rch = []; sec = {"fedavg": [], "scaffold": []}
    for s in SEEDS:
        for a in ("fedavg", "scaffold"):
            y = curve(p, o, a, s); R = len(y); j = load(p, o, a, s)
            acc[a].append(y[-P["W"]:].mean()); f1[a].append(j["final_test"]["macro_f1"])
            sec[a].append(np.median([r["sec"] for r in j["rounds"] if r["round"] > 0]))
            if a == "scaffold": acc["scaffold_B"].append(y[R // 2 - P["W"]:R // 2].mean())
        t = acc["fedavg"][-1]
        rch.append((reach(curve(p, o, "fedavg", s), t, P["MA"]), reach(curve(p, o, "scaffold", s), t, P["MA"])))
    c = {"acc": {k: [float(x) for x in v] for k, v in acc.items()}, "f1": {k: [float(x) for x in v] for k, v in f1.items()},
         "mb_round": {a: mb(a, P["S"]) for a in ("fedavg", "scaffold")}, "reach": rch,
         "sec": {a: float(np.mean(v)) for a, v in sec.items()}}
    for lab, k in (("round", "scaffold"), ("byte", "scaffold_B")):
        d = np.array(acc[k]) - np.array(acc["fedavg"]); se = d.std(ddof=1) / np.sqrt(3); tq = stats.t.ppf(.975, 2)
        c["d_" + lab] = dict(mean=float(d.mean()), lo=float(d.mean() - tq * se), hi=float(d.mean() + tq * se),
                             p=float(stats.ttest_rel(acc[k], acc["fedavg"]).pvalue), per_seed=[float(x) for x in d])
    both = [(f, s_) for f, s_ in rch if f and s_]
    if both:
        Rf, Rs = np.mean([b[0] for b in both]), np.mean([b[1] for b in both])
        Bf, Bs = Rf * c["mb_round"]["fedavg"], Rs * c["mb_round"]["scaffold"]
        r = dict(n=len(both), R_fa=Rf, R_sc=Rs, MB_fa=Bf, MB_sc=Bs)
        if Rf > Rs and Bs > Bf:
            r["breakeven_MB_per_round"] = (Bs - Bf) / (Rf - Rs)
            tf, ts = c["sec"]["fedavg"] / P["S"], c["sec"]["scaffold"] / P["S"]
            kf, ks = c["mb_round"]["fedavg"] / P["S"] * 8, c["mb_round"]["scaffold"] / P["S"] * 8
            den = Rf * tf - Rs * ts
            r["breakeven_Mbps"] = (Rs * ks - Rf * kf) / den if den > 0 else None
        r["dominant"] = "scaffold" if (Rs <= Rf and Bs <= Bf) else "fedavg" if (Rf <= Rs and Bf <= Bs) else "tradeoff"
        c["reach_mean"] = r
    out["cells"][f"{p}_{o}"] = c
for lab in ("round", "byte"):
    ks = list(out["cells"]); ps = np.array([out["cells"][k]["d_" + lab]["p"] for k in ks])
    for k, pa in zip(ks, holm(ps)): out["cells"][k]["d_" + lab]["p_holm"] = float(pa)
json.dump(out, open(H / "dw_cnn_numbers.json", "w"), indent=1)
print(f"ratio {RATIO:.3f}")
for k, c in out["cells"].items():
    fa, sc = np.array(c["acc"]["fedavg"]), np.array(c["acc"]["scaffold"])
    print(f"\n{k}: FedAvg {fa.mean():.3f}±{fa.std(ddof=1):.3f}  SCAFFOLD {sc.mean():.3f}±{sc.std(ddof=1):.3f}  F1 {np.mean(c['f1']['fedavg']):.3f}/{np.mean(c['f1']['scaffold']):.3f}")
    for lab in ("round", "byte"):
        d = c["d_" + lab]; print(f"  {lab:5s} {d['mean']:+.3f} [{d['lo']:+.3f},{d['hi']:+.3f}] p={d['p']:.3f} Holm={d['p_holm']:.3f} seeds {np.round(d['per_seed'],3)}")
    print("  reach", c["reach"], {k2: (round(v, 1) if isinstance(v, float) else v) for k2, v in c.get("reach_mean", {}).items()})
