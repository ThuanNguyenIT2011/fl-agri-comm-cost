"""Analysis of PlantVillage split by leaf.
Reads results_pvl/ and results/PV_PP_* (earlier image-level grid). No pass/fail gate."""
import json, statistics as st
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; ROOT = HERE.parent
NEW = HERE / "results_pvl"

def load(d):
    out = {}
    for f in sorted(d.glob("seed_*.json")):
        h = json.load(open(f)); r = [x for x in h["rounds"] if x["round"] > 0]
        out[h["seed"]] = dict(acc=np.array([x["accuracy"] * 100 for x in r]),
                              f1=np.array([x.get("macro_f1", np.nan) * 100 for x in r]),
                              rnd=np.array([x["round"] for x in r]), h=h.get("wall_time_sec", 0) / 3600)
    return out

def win(y, end, k): return float(np.mean(y[max(0, end - k):end]))

print("=== Bước 1: dò lr trên validation (TB accuracy round 81–100) ===")
for algo in ("fedavg", "scaffold"):
    for opt, grid in (("adam", ["0.001", "0.003", "0.01"]), ("sgd", ["0.05", "0.2", "0.5"])):
        v = {lr: win(load(NEW / f"PVL_LR_{algo}_{opt}{lr}")[42]["acc"], 100, 20) for lr in grid}
        best = max(grid, key=lambda lr: (round(v[lr], 6), -float(lr)))
        edge = " (BIÊN LƯỚI)" if best in (grid[0], grid[-1]) else ""
        print(f"{algo:9s} {opt:4s} " + "  ".join(f"{lr}:{v[lr]:6.2f}" for lr in grid) + f"  -> chọn {best}{edge}")

print("\n=== Bước 2 (dở dang): seed 42, partial 10/100, 1000 round, TB 50 round cuối ===")
R, k = 1000, 50
hdr = f"{'opt':4s} {'chia':4s} | {'FA acc':>6s} {'SC acc':>6s} {'Δacc':>6s} {'ΔF1':>6s} {'Δbyte':>6s} | {'cũ FA':>6s} {'cũ Δ':>6s} {'cũ Δbyte':>8s} | {'FA−cũ':>6s}"
print(hdr); print("-" * len(hdr))
for opt in ("Adam", "SGD"):
    s = "SGD_" if opt == "SGD" else ""
    for a in ("iid", "0.5", "0.3", "0.1"):
        t = "iid" if a == "iid" else f"a{a}"
        fa, sc = NEW / f"PVL_PP_{s}n100_{t}_fedavg", NEW / f"PVL_PP_{s}n100_{t}_scaffold"
        if not (list(fa.glob("seed_42.json")) and list(sc.glob("seed_42.json"))):
            print(f"{opt:4s} {a:4s} | chưa xong"); continue
        F, S = load(fa)[42], load(sc)[42]
        d = win(S["acc"], R, k) - win(F["acc"], R, k)
        # macro-F1 is logged every 10 rounds: take rounds > 950
        f1 = lambda X: float(np.nanmean(X["f1"][X["rnd"] > R - k]))
        df1 = f1(S) - f1(F)
        db = win(S["acc"], R // 2, k // 2) - win(F["acc"], R, k)
        oF = load(ROOT / "results" / f"PV_PP_{s}n100_{t}_fedavg")[42]["acc"]
        oS = load(ROOT / "results" / f"PV_PP_{s}n100_{t}_scaffold")[42]["acc"]
        od, ob = win(oS, R, k) - win(oF, R, k), win(oS, R // 2, k // 2) - win(oF, R, k)
        print(f"{opt:4s} {a:4s} | {win(F['acc'],R,k):6.2f} {win(S['acc'],R,k):6.2f} {d:+6.2f} {df1:+6.2f} {db:+6.2f} | "
              f"{win(oF,R,k):6.2f} {od:+6.2f} {ob:+8.2f} | {win(F['acc'],R,k)-win(oF,R,k):+6.2f}")
