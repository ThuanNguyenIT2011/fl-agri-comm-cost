"""Communication cost on rural links, 01/12/2026. Analysis only, no extra runs.
Reads pvl_numbers.json, dw_numbers.json and the round times measured in the logs. Writes tab_links.tex, links_numbers.json.

Link profiles (sources cited in the manuscript):
  4G, Australian national average: down 50, up 7 Mbit/s (Opensignal, 10/2025: 4G download 40-59, upload 6.9-8.8 Mbit/s by operator).
  4G, edge of coverage: down 5, up 1 Mbit/s (illustrative scenario, 1/7 of the average uplink).
  LoRaWAN DR5 (SF7, 125 kHz): 5.47 kbit/s both ways, maximum frame 242 bytes (LoRa Alliance RP002-1.0.3); EU868 adds a 1% duty cycle.
Mobile data prices (cable.co.uk, 2023 survey, >5,600 plans): Viet Nam 0.29, Australia 0.44, world average 2.59 USD/GB.
"""
import json
from pathlib import Path
import numpy as np

H = Path(__file__).resolve().parent
ROOT = H.parent
PV = json.load(open(H / "pvl_numbers.json")); DW = json.load(open(H / "dw_numbers.json"))
LINKS = {"4G, national average": (50.0, 7.0), "4G, cell edge": (5.0, 1.0), "LoRaWAN, DR5": (0.00547, 0.00547)}
PRICE = {"Viet Nam": 0.29, "Australia": 0.44, "World average": 2.59}

# model size (bytes each way) for FedAvg; SCAFFOLD multiplies by (1 + d_c/d)
MODELS = {
    "pv": dict(name="PlantVillage, CNN", d=293254, dc=292358, N=100, S=10, T=1000),
    "dwcnn": dict(name="DeepWeeds, CNN", d=DW["params"]["cnn"]["d"], dc=DW["params"]["cnn"]["dc"], N=4, S=4, T=100),
    "dwmn": dict(name="DeepWeeds, MobileNetV2", d=DW["params"]["mnv2"]["d"], dc=DW["params"]["mnv2"]["dc"], N=4, S=4, T=50),
}
def mb_dir(m, algo):  # MB each way per participant per round
    k = MODELS[m]; return k["d"] * 4 / 1e6 * ((1 + k["dc"] / k["d"]) if algo == "SC" else 1)

# compute time per participant per round, measured on the GPU (s)
def med_sec(path):
    h = json.load(open(path)); return float(np.median([r["sec"] for r in h["rounds"] if r.get("round", 0) > 0]))
tc = {
    "pv": {"FA": PV["hours_per_run"]["FedAvg"] * 3600 / 1000 / 10, "SC": PV["hours_per_run"]["SCAFFOLD"] * 3600 / 1000 / 10},
    "dwcnn": {a: np.mean([med_sec(ROOT / f"results_dw_win/DW_FULL_ADAM_{al}/seed_{s}.json") for s in (42, 7, 2024)]) / 4
              for a, al in (("FA", "fedavg"), ("SC", "scaffold"))},
    "dwmn": {a: np.mean([med_sec(ROOT / f"kaggle/dw_pt/out_core_{s}/results/DWPT_FULL_ADAM_{al}/seed_{s}.json") for s in (42, 7, 2024)]) / 4
             for a, al in (("FA", "fedavg"), ("SC", "scaffold"))},
}
# slow-device factor: the same DeepWeeds CNN full Adam FedAvg seed 2024 run on a Kaggle CPU (kernel log stopped at round 42)
import re
cpu = [float(x) for x in re.findall(r"\[round\s+\d+\] .*?\(([\d.]+)s\)", open(ROOT / "kaggle/dw_cnn/out_test/logs/DW_FULL_ADAM_fedavg_2024.log", errors="ignore").read())]
gpu = med_sec(ROOT / "results_dw_win/DW_FULL_ADAM_fedavg/seed_2024.json")
SLOW = float(np.median(cpu[1:]) / gpu)

def t_comm(m, algo, link):
    dn, up = LINKS[link]; x = mb_dir(m, algo) * 8
    return x / dn + x / up

OUT = {"slow_factor": SLOW, "cpu_rounds": len(cpu), "tc": tc, "per_round": {}, "money": {}, "breakeven": {}}
for m in MODELS:
    for link in LINKS:
        OUT["per_round"][f"{m}|{link}"] = {a: t_comm(m, a, link) for a in ("FA", "SC")}
    k = MODELS[m]
    gb_part = {a: 2 * mb_dir(m, a) * k["T"] * k["S"] / k["N"] / 1e3 for a in ("FA", "SC")}   # GB per participant per run (expected)
    OUT["money"][m] = {"GB": gb_part, **{c: {a: gb_part[a] * p for a in gb_part} for c, p in PRICE.items()}}

# break-even uplink bandwidth for the time to target (down = 7 x up): SCAFFOLD is faster if B_up > B*
def bstar(m, Rf, Rs, slow=1.0):
    x = {a: mb_dir(m, a) * 8 * (1 + 1 / 7) for a in ("FA", "SC")}       # Mbit chia cho B_up
    t = {a: tc[m][a] * slow for a in ("FA", "SC")}
    num, den = Rs * x["SC"] - Rf * x["FA"], Rf * t["FA"] - Rs * t["SC"]
    if Rs >= Rf: return None                                            # SCAFFOLD saves no rounds
    if num <= 0: return 0.0                                             # faster at every bandwidth
    return num / den if den > 0 else float("inf")
rows = []
for key, r in PV["reach"].items():
    if r["be"] is None: continue
    rows.append(("pv", key.replace("|", ", ").replace("iid", "IID"), r["mf"], r["ms"]))
c = DW["mnv2_FULL_ADAM"]; rows.append(("dwmn", "MobileNetV2, full", c["reach_R"][0], c["reach_R"][1]))
for m, lab, Rf, Rs in rows:
    OUT["breakeven"][f"{m}|{lab}"] = dict(Rf=Rf, Rs=Rs, gpu=bstar(m, Rf, Rs), slow=bstar(m, Rf, Rs, SLOW))

# ---------------------------------------------------------------- table
def fs(x):
    if x < 60: return f"{x:.1f}\\,s"
    if x < 3600: return f"{x / 60:.1f}\\,min"
    return f"{x / 3600:.1f}\\,h"
L = [r"\begin{table*}[t]", r"\centering",
     r"\caption{Communication on rural links. Top: time one participant needs to download and upload its share of one round, from the model sizes of Section~\ref{sec:method}, "
     r"next to its measured computation per round on a GPU. Middle: data each participant sends and receives over one run, averaged over participants, and its price at the average mobile data prices of 2023. "
     r"Link profiles and prices are described in Section~\ref{sec:links}, and the break-even bandwidths in Fig.~\ref{fig:links}.}",
     r"\label{tab:links}", r"\footnotesize", r"\setlength{\tabcolsep}{3pt}",
     r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lrrrrrr@{}}", r"\toprule",
     r" & \multicolumn{2}{c}{PlantVillage, CNN} & \multicolumn{2}{c}{DeepWeeds, CNN} & \multicolumn{2}{c}{DeepWeeds, MobileNetV2} \\",
     r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}",
     r" & FedAvg & SCAFFOLD & FedAvg & SCAFFOLD & FedAvg & SCAFFOLD \\", r"\midrule",
     r"\multicolumn{7}{@{}l}{\emph{Time per round and participant}} \\",
     " & ".join(["Model, MB each way"] + [f"{mb_dir(m, a):.2f}" for m in MODELS for a in ("FA", "SC")]) + r" \\",
     " & ".join(["Computation (GPU)"] + [fs(tc[m][a]) for m in MODELS for a in ("FA", "SC")]) + r" \\"]
for link in LINKS:
    L.append(" & ".join([link] + [fs(OUT["per_round"][f"{m}|{link}"][a]) for m in MODELS for a in ("FA", "SC")]) + r" \\")
L += [r"\midrule", r"\multicolumn{7}{@{}l}{\emph{Data and price per participant and run}} \\",
      " & ".join(["GB"] + [f"{OUT['money'][m]['GB'][a]:.2f}" for m in MODELS for a in ("FA", "SC")]) + r" \\"]
for cc in PRICE:
    L.append(" & ".join([f"USD, {cc} ({PRICE[cc]:.2f}/GB)"] + [f"{OUT['money'][m][cc][a]:.2f}" for m in MODELS for a in ("FA", "SC")]) + r" \\")
L += [r"\bottomrule", r"\end{tabular*}", r"\end{table*}", ""]
(H / "tab_links.tex").write_text("\n".join(L))
json.dump(OUT, open(H / "links_numbers.json", "w"), indent=1, default=float)
print(json.dumps(OUT, indent=1, default=float)[:3500])
