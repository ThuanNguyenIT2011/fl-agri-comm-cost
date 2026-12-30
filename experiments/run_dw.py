"""DeepWeeds in the field, natural clients = 4 camera units (28/11/2026).
The design was written down before the runs.

    python run_dw.py [--cell-rest 3]

Three steps; runs that already have seed_<s>.json are skipped:
  1. sweep : learning-rate selection on VALIDATION, partial 2/4, 100 rounds, seed 42; FedAvg and SCAFFOLD;
             Adam {0.001, 0.003, 0.01}, SGD {0.05, 0.2, 0.5}. Choose the learning rate with the highest mean validation
             accuracy over rounds 81-100, separately for each (algorithm, optimizer); ties go to the smaller rate. Writes logs/dw_lr_choice.json.
  2. core  : TEST, {full 4/4 x 100 rounds, partial 2/4 x 200 rounds} x {Adam, SGD} x {FedAvg, SCAFFOLD}
             x seed {42, 7, 2024}.
  3. central: all training images in 1 client, Adam at the learning rate chosen for FedAvg, 100 rounds x 5 epochs, 3 seeds.
"""
import json
import os
import statistics as st
import subprocess
import sys
import time
from datetime import datetime

NPZ_VAL = r"data/deepweeds64_val.npz"
NPZ_TEST = r"data/deepweeds64_test.npz"
LR_GRID = {"adam": ["0.001", "0.003", "0.01"], "sgd": ["0.05", "0.2", "0.5"]}
ALGOS = ["fedavg", "scaffold"]
STATUS = "logs/dw_status.log"
CFG = {"full": "configs/dw_full.yaml", "pp": "configs/dw_pp.yaml"}


def say(msg):
    os.makedirs("logs", exist_ok=True)
    with open(STATUS, "a", encoding="utf-8") as f:
        f.write(f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {msg}\n")
    print(msg, flush=True)


def opt_args(opt, lr):
    if opt == "sgd":
        return ["--set", "client_training.optimizer=sgd", "--set", "client_training.momentum=0.0",
                "--set", "client_training.nesterov=false", "--set", f"client_training.learning_rate={lr}"]
    return ["--set", f"client_training.learning_rate={lr}"]


def algo_args(algo):
    return ["--set", "strategy.name=SCAFFOLD"] if algo == "scaffold" else []


def run(cfg, name, seed, extra, cell_rest):
    if os.path.exists(f"results/{name}/seed_{seed}.json"):
        say(f"BO QUA {name} seed {seed}")
        return
    cmd = [sys.executable, "-u", "run.py", "--config", cfg, "--name", name, "--seeds", str(seed),
           "--engine", "simple"] + extra
    say(f"bat dau {name} seed {seed} | " + " ".join(cmd[3:]))
    with open(f"logs/dw_{name}_{seed}.log", "w", encoding="utf-8") as lf:
        subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT)
    ok = os.path.exists(f"results/{name}/seed_{seed}.json")
    say(f"{'XONG' if ok else 'THAT BAI'} {name} seed {seed}")
    if cell_rest > 0:
        time.sleep(cell_rest * 60)


def val_score(name):
    h = json.load(open(f"results/{name}/seed_42.json", encoding="utf-8"))
    acc = [r["accuracy"] for r in h["rounds"] if r["round"] > 0]
    return st.mean(acc[80:100])


def main():
    a = sys.argv
    cell_rest = float(a[a.index("--cell-rest") + 1]) if "--cell-rest" in a else 0.0
    for f in (NPZ_VAL, NPZ_TEST):
        if not os.path.exists(f):
            say(f"THIEU {f} - chay prep_deepweeds.py truoc")
            return

    say("BUOC 1: do lr tren validation")
    for opt, grid in LR_GRID.items():
        for algo in ALGOS:
            for lr in grid:
                run(CFG["pp"], f"DW_LR_{algo}_{opt}{lr}", 42,
                    ["--set", f"data.npz_path={NPZ_VAL}", "--set", "server.num_rounds=100"]
                    + opt_args(opt, lr) + algo_args(algo), cell_rest)
    choice, table = {}, {}
    for opt, grid in LR_GRID.items():
        for algo in ALGOS:
            sc = {lr: val_score(f"DW_LR_{algo}_{opt}{lr}") for lr in grid
                  if os.path.exists(f"results/DW_LR_{algo}_{opt}{lr}/seed_42.json")}
            if len(sc) != len(grid):
                say(f"THIEU ket qua do lr {algo} {opt}: {sc} - dung")
                return
            best = max(grid, key=lambda lr: (round(sc[lr], 6), -float(lr)))
            choice[f"{algo}_{opt}"] = best
            table[f"{algo}_{opt}"] = sc
    json.dump({"choice": choice, "val_acc_r81_100": table}, open("logs/dw_lr_choice.json", "w"), indent=1)
    say(f"lr chon: {choice}")

    say("BUOC 2: loi, 3 seed")
    for seed in (42, 7, 2024):
        for part in ("full", "pp"):
            for opt in ("adam", "sgd"):
                for algo in ALGOS:
                    run(CFG[part], f"DW_{part.upper()}_{opt.upper()}_{algo}", seed,
                        ["--set", f"data.npz_path={NPZ_TEST}"] + opt_args(opt, choice[f"{algo}_{opt}"])
                        + algo_args(algo), cell_rest)

    say("BUOC 3: tap trung (1 client), Adam")
    for seed in (42, 7, 2024):
        run(CFG["full"], "DW_CENTRAL_ADAM", seed,
            ["--set", f"data.npz_path={NPZ_TEST}", "--set", "clients.num_clients=1",
             "--set", "strategy.min_available_clients=1", "--set", "strategy.min_fit_clients=1",
             "--set", "partition.merge_all=true"] + opt_args("adam", choice["fedavg_adam"]), cell_rest)
    say("HOAN TAT DW")


if __name__ == "__main__":
    main()
