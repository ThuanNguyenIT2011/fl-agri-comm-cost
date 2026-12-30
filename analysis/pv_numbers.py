"""Numbers of the 48-cell PlantVillage grid (image-level split, 10/10/2026). Reads results/PV_*/seed_42.json directly."""
import json, statistics as st
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parent.parent
ALPHAS = ["iid", "0.5", "0.3", "0.1"]
ALGOS = ["FedAvg", "FedProx", "SCAFFOLD"]
OPTS = ["Adam", "SGD"]
PARTS = {"full": (200, 20, 100), "pp": (1000, 50, 10)}   # rounds, window, clients/round
# cnn_bn3, 38 classes: conv 286,560 + BN 1,792 (896 trainable) + dense 128*38+38
PARAMS = 286560 + 1792 + 128 * 38 + 38
TRAIN = 286560 + 896 + 128 * 38 + 38
RATIO = (PARAMS + TRAIN) / PARAMS
COST = {"FedAvg": 1.0, "FedProx": 1.0, "SCAFFOLD": RATIO}

def cdir(a, algo, p, opt):
    s = "SGD_" if opt == "SGD" else ""
    t = "iid" if a == "iid" else f"a{a}"
    return f"PV_F100_{s}{t}_{algo.lower()}" if p == "full" else f"PV_PP_{s}n100_{t}_{algo.lower()}"

def load(a, algo, p, opt):
    h = json.load(open(ROOT / "results" / cdir(a, algo, p, opt) / "seed_42.json"))
    y = np.array([r["accuracy"] * 100 for r in h["rounds"] if "accuracy" in r and r["round"] > 0])
    assert len(y) == PARTS[p][0], (cdir(a, algo, p, opt), len(y))
    return y, h

def gb(algo, rounds, S):
    return 2 * PARAMS * COST[algo] * rounds * S * 4 / 1e9

def win(y, end, k): return float(np.mean(y[max(0, end - k):end]))

if __name__ == "__main__":
    out = {"params": PARAMS, "trainable": TRAIN, "ratio": RATIO, "cells": {}}
    for p, (R, k, S) in PARTS.items():
        for opt in OPTS:
            for a in ALPHAS:
                ys = {al: load(a, al, p, opt) for al in ALGOS}
                acc = {al: win(ys[al][0], R, k) for al in ALGOS}
                fa = ys["FedAvg"][0]
                sc = ys["SCAFFOLD"][0]
                bgt = win(sc, R // 2, max(5, k // 2)) - acc["FedAvg"]
                tgt = acc["FedAvg"]
                ma = lambda y: np.convolve(y, np.ones(20) / 20, mode="valid")
                def reach(y):
                    m = ma(y); i = np.flatnonzero(m >= tgt)
                    return int(i[0] + 20) if len(i) else None
                rf, rs = reach(fa), reach(sc)
                hrs = {al: ys[al][1]["wall_time_sec"] / 3600 for al in ALGOS}
                sizes = ys["FedAvg"][1]["client_sizes"]
                out["cells"][f"{p}|{opt}|{a}"] = dict(
                    acc=acc, d_prox=acc["FedProx"] - acc["FedAvg"], d_sc=acc["SCAFFOLD"] - acc["FedAvg"],
                    d_sc_bgt=bgt, sd_last_fedavg=float(np.std(fa[-k:])),
                    reach_rounds=(rf, rs), reach_gb=(gb("FedAvg", rf, S) if rf else None, gb("SCAFFOLD", rs, S) if rs else None),
                    hours=hrs, gb_run={al: gb(al, R, S) for al in ALGOS},
                    sizes=(min(sizes), int(np.median(sizes)), max(sizes)))
    json.dump(out, open(Path(__file__).parent / "pv_numbers.json", "w"), indent=1)
    print("params", PARAMS, TRAIN, round(RATIO, 4))
    for key, c in out["cells"].items():
        a = c["acc"]
        print(f"{key:16s} Avg {a['FedAvg']:6.2f} Prox {a['FedProx']:6.2f} SC {a['SCAFFOLD']:6.2f} | dP {c['d_prox']:+.2f} dS {c['d_sc']:+.2f} bgt {c['d_sc_bgt']:+.2f} sd {c['sd_last_fedavg']:.2f} | reach {c['reach_rounds']} gb {tuple(None if v is None else round(v,1) for v in c['reach_gb'])} | h {c['hours']['FedAvg']:.2f}/{c['hours']['FedProx']:.2f}/{c['hours']['SCAFFOLD']:.2f} | sizes {c['sizes']}")
