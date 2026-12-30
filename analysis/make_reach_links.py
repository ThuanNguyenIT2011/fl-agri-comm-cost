"""Sensitivity checks (01/12/2026), reads json only:
(a) traffic to target with a common target below FedAvg's target (99% and 98% of it), PlantVillage + DeepWeeds;
(b) figure of the SCAFFOLD/FedAvg ratio of time to target against uplink bandwidth (Eq. tround), GPU device and slow device
    (slow factor from the median and interquartile range of 42 CPU rounds).
Writes reach_sens.json, figs/fig_links.pdf."""
import json, re
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "font.family": "serif",
                     "font.serif": ["Times New Roman", "DejaVu Serif"], "font.size": 8,
                     "axes.labelsize": 8, "axes.titlesize": 8, "legend.fontsize": 6.5,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.linewidth": 0.6})
H = Path(__file__).resolve().parent; ROOT = H.parent
SEEDS = (42, 7, 2024)
LN = json.load(open(H / "links_numbers.json"))

def curve(path):
    h = json.load(open(path)); return np.array([r["accuracy"] * 100 for r in h["rounds"] if r["round"] > 0 and "accuracy" in r])
def reach(y, tgt, w):
    m = np.convolve(y, np.ones(w) / w, mode="valid"); i = np.flatnonzero(m >= tgt)
    return int(i[0] + w) if len(i) else None

# ---------------------------------------------------------------- (a) common target
def pv_path(opt, a, algo, s):
    t = "iid" if a == "iid" else f"a{a}"; o = "SGD_" if opt == "SGD" else ""
    return H / f"results_pvl/PVL_PP_{o}n100_{t}_{algo}/seed_{s}.json"
CASES = []
for opt in ("Adam", "SGD"):
    for a in ("iid", "0.5", "0.3", "0.1"):
        CASES.append(("pv", f"{opt}|{a}", lambda al, s, o=opt, a=a: pv_path(o, a, al, s), 1000, 50, 20, 2.0 * 10 * 293254 * 4 / 1e9))
for p, o in (("FULL", "ADAM"), ("FULL", "SGD"), ("PP", "ADAM"), ("PP", "SGD")):
    T, L = (100, 20) if p == "FULL" else (200, 50); S = 4 if p == "FULL" else 2
    CASES.append(("dwcnn", f"{p}|{o}", lambda al, s, p=p, o=o: ROOT / f"results_dw_win/DW_{p}_{o}_{al}{'_lr1' if (o, al) == ('SGD', 'scaffold') else ''}/seed_{s}.json", T, L, 20, 2.0 * S * 289513 * 4 / 1e9))
for p in ("FULL", "PP"):
    T, L = (50, 10) if p == "FULL" else (100, 25); S = 4 if p == "FULL" else 2
    CASES.append(("dwmn", f"{p}|ADAM", lambda al, s, p=p: ROOT / f"kaggle/dw_pt/out_core_{s}/results/DWPT_{p}_ADAM_{al}/seed_{s}.json", T, L, 10, 2.0 * S * 2269513 * 4 / 1e9))
RATIO = {"pv": 1 + 292358 / 293254, "dwcnn": 1 + 288617 / 289513, "dwmn": 1 + 2235401 / 2269513}
SENS = {}
for ds, key, path, T, L, MA, gb_fa in CASES:
    row = {}
    for frac in (1.0, 0.99, 0.98):
        rf, rs = [], []
        for s in SEEDS:
            yf, ys = curve(path("fedavg", s)), curve(path("scaffold", s))
            tgt = frac * yf[-L:].mean()
            rf.append(reach(yf, tgt, MA)); rs.append(reach(ys, tgt, MA))
        both = [(f, z) for f, z in zip(rf, rs) if f and z]
        row[str(frac)] = dict(n_sc=sum(z is not None for z in rs),
                              ratio=[z * RATIO[ds] / f for f, z in both],          # SCAFFOLD/FedAvg traffic
                              rounds_saved=[f - z for f, z in both])
    SENS[f"{ds}|{key}"] = row
json.dump(SENS, open(H / "reach_sens.json", "w"), indent=1)
for k, r in SENS.items():
    print(k, {f: (r[f]["n_sc"], np.round(r[f]["ratio"], 2).tolist()) for f in r})

# ---------------------------------------------------------------- (b) figure of b*
cpu = [float(x) for x in re.findall(r"\[round\s+\d+\] .*?\(([\d.]+)s\)", open(ROOT / "kaggle/dw_cnn/out_test/logs/DW_FULL_ADAM_fedavg_2024.log", errors="ignore").read())][1:]
gpu = float(np.median([r["sec"] for r in json.load(open(ROOT / "results_dw_win/DW_FULL_ADAM_fedavg/seed_2024.json"))["rounds"] if r["round"] > 0]))
slow_q = np.percentile(np.array(cpu) / gpu, [25, 50, 75])
PV = json.load(open(H / "pvl_numbers.json"))
tc = LN["tc"]
def mb(ds, al): return {"pv": 293254, "dwmn": 2269513}[ds] * 4 / 1e6 * (RATIO[ds] if al == "SC" else 1)
def ratio_time(ds, Rf, Rs, bup, slow):
    t = lambda al, R: R * (tc[ds][al] * slow + mb(ds, al) * 8 * (1 / (7 * bup) + 1 / bup))
    return t("SC", Rs) / t("FA", Rf)
b = np.logspace(-1, 2.5, 200)
def plab(k):
    o, a = k.split("|"); return f"PlantVillage, {o}, " + ("IID" if a == "iid" else rf"$\alpha={a}$")
SET = [(plab(k), "pv", r["mf"], r["ms"]) for k, r in PV["reach"].items() if r["be"] is not None]
DW = json.load(open(H / "dw_numbers.json")); c = DW["mnv2_FULL_ADAM"]
SET.append(("DeepWeeds, MobileNetV2, full", "dwmn", c["reach_R"][0], c["reach_R"][1]))
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6), sharey=True)
cols = plt.rcParams["axes.prop_cycle"].by_key()["color"]
for ax, slow, title in ((axes[0], 1.0, "Participants with a GPU"), (axes[1], slow_q[1], f"Participants {slow_q[1]:.0f} times slower (no GPU)")):
    for i, (lab, ds, Rf, Rs) in enumerate(SET):
        ax.plot(b, [ratio_time(ds, Rf, Rs, x, slow) for x in b], color=cols[i % len(cols)], lw=0.9, label=lab)
        if slow != 1.0:
            lo = [ratio_time(ds, Rf, Rs, x, slow_q[0]) for x in b]; hi = [ratio_time(ds, Rf, Rs, x, slow_q[2]) for x in b]
            ax.fill_between(b, lo, hi, color=cols[i % len(cols)], alpha=0.12, lw=0)
    ax.axhline(1, color="#333333", lw=0.6)
    for x, t_ in ((1, "4G edge"), (7, "4G average")):
        ax.axvline(x, color="#777777", lw=0.6, ls=":"); ax.text(x * 1.05, 2.25, t_, fontsize=6.5, color="#555555")
    ax.set_xscale("log"); ax.set_xlabel("Uplink bandwidth (Mbit/s, downlink 7 times faster)"); ax.set_title(title)
    ax.set_ylim(0.4, 2.4); ax.grid(lw=0.3, alpha=0.6)
    for s_ in ("top", "right"): ax.spines[s_].set_visible(False)
axes[0].set_ylabel("Time to target, SCAFFOLD / FedAvg")
h_, l_ = axes[0].get_legend_handles_labels()
fig.legend(h_, l_, frameon=False, loc="lower center", ncol=4)
fig.tight_layout(rect=(0, 0.13, 1, 1)); fig.savefig(H / "figs/fig_links.pdf"); plt.close(fig)
json.dump(dict(slow_q=slow_q.tolist(), n_cpu=len(cpu)), open(H / "slow_factor.json", "w"))
print("slow quartiles", slow_q)
