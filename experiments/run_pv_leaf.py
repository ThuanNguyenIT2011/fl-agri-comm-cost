"""PlantVillage split by leaf (11/10/2026).
The design was written down before the runs.

    python run_pv_leaf.py [--wait-file logs/cic_seeds.log --wait-text "KET THUC"] [--cell-rest 5]

Three steps; each skips runs that already have seed_<s>.json:
  1. sweep : learning-rate selection on VALIDATION (plantvillage_leaf_val.npz), partial 10/100, alpha 0.3, seed 42, 100 rounds;
             FedAvg and SCAFFOLD; Adam {0.001, 0.003, 0.01}, SGD {0.05, 0.2, 0.5}.
             Choice: the learning rate with the highest mean validation accuracy over rounds 81-100, separately for each
             (algorithm, optimizer); ties go to the smaller rate. Writes logs/pvl_lr_choice.json.
  2. core  : TEST (plantvillage_leaf_test.npz), partial 10/100, 1,000 rounds, partition seed 43,
             {IID, alpha 0.5, 0.3, 0.1} x {Adam, SGD} x {FedAvg, SCAFFOLD} x seed {42, 7, 2024}.
  3. pseed : partition seeds 44 and 45, alpha {0.1, 0.3}, SGD, FedAvg and SCAFFOLD, seed 42.
"""
import json
import os
import statistics as st
import subprocess
import sys
import time
from datetime import datetime

PP_CFG = "configs/pv_pp.yaml"
NPZ_VAL = r"data/plantvillage_leaf_val.npz"
NPZ_TEST = r"data/plantvillage_leaf_test.npz"
LR_GRID = {"adam": ["0.001", "0.003", "0.01"], "sgd": ["0.05", "0.2", "0.5"]}
ALGOS = ["fedavg", "scaffold"]
STATUS = "logs/pvl_status.log"


def say(msg):
    os.makedirs("logs", exist_ok=True)
    with open(STATUS, "a", encoding="utf-8") as f:
        f.write(f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {msg}\n")
    print(msg, flush=True)


def tag(a):
    return "iid" if a == "iid" else f"a{a}"


def part_args(a, pseed=43):
    base = ["--set", f"partition.seed={pseed}"]
    return base + (["--set", "partition.scheme=iid"] if a == "iid" else
                   ["--set", "partition.scheme=dirichlet", "--set", f"partition.alpha={a}"])


def opt_args(opt, lr):
    if opt == "sgd":
        return ["--set", "client_training.optimizer=sgd", "--set", "client_training.momentum=0.0",
                "--set", "client_training.nesterov=false", "--set", f"client_training.learning_rate={lr}"]
    return ["--set", f"client_training.learning_rate={lr}"]


def algo_args(algo):
    return ["--set", "strategy.name=SCAFFOLD"] if algo == "scaffold" else []


def run(name, seed, extra, cell_rest):
    if os.path.exists(f"results/{name}/seed_{seed}.json"):
        say(f"BO QUA {name} seed {seed}")
        return
    cmd = [sys.executable, "-u", "run.py", "--config", PP_CFG, "--name", name, "--seeds", str(seed),
           "--engine", "simple", "--set", "evaluation.macro_f1=true"] + extra
    say(f"bat dau {name} seed {seed} | " + " ".join(cmd[3:]))
    with open(f"logs/pvl_{name}_{seed}.log", "w", encoding="utf-8") as lf:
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
    if "--wait-file" in a:
        wf, wt = a[a.index("--wait-file") + 1], a[a.index("--wait-text") + 1]
        say(f"doi {wf} ghi '{wt}'")
        while not (os.path.exists(wf) and wt in open(wf, encoding="utf-8", errors="replace").read()):
            time.sleep(120)
        say(f"{wf} da ghi '{wt}', nghi 10 phut roi bat dau")
        time.sleep(600)
    for f in (NPZ_VAL, NPZ_TEST):
        if not os.path.exists(f):
            say(f"THIEU {f} - chay prep_plantvillage_leaf.py truoc")
            return

    # 1. learning-rate selection on validation
    say("BUOC 1: do lr tren validation")
    for opt, grid in LR_GRID.items():
        for algo in ALGOS:
            for lr in grid:
                run(f"PVL_LR_{algo}_{opt}{lr}", 42,
                    ["--set", f"data.npz_path={NPZ_VAL}", "--set", "server.num_rounds=100"]
                    + part_args("0.3") + opt_args(opt, lr) + algo_args(algo), cell_rest)
    choice, table = {}, {}
    for opt, grid in LR_GRID.items():
        for algo in ALGOS:
            sc = {lr: val_score(f"PVL_LR_{algo}_{opt}{lr}") for lr in grid
                  if os.path.exists(f"results/PVL_LR_{algo}_{opt}{lr}/seed_42.json")}
            if len(sc) != len(grid):
                say(f"THIEU ket qua do lr {algo} {opt}: {sc} - dung")
                return
            best = max(grid, key=lambda lr: (round(sc[lr], 6), -float(lr)))
            choice[f"{algo}_{opt}"] = best
            table[f"{algo}_{opt}"] = sc
    json.dump({"choice": choice, "val_acc_r81_100": table}, open("logs/pvl_lr_choice.json", "w"), indent=1)
    say(f"lr chon: {choice}")

    # 2. core: test, 3 seeds
    say("BUOC 2: loi, 3 seed")
    for seed in (42, 7, 2024):
        for a_ in ("iid", "0.5", "0.3", "0.1"):
            for opt in ("adam", "sgd"):
                for algo in ALGOS:
                    s = "SGD_" if opt == "sgd" else ""
                    run(f"PVL_PP_{s}n100_{tag(a_)}_{algo}", seed,
                        ["--set", f"data.npz_path={NPZ_TEST}"] + part_args(a_)
                        + opt_args(opt, choice[f"{algo}_{opt}"]) + algo_args(algo), cell_rest)

    # 3. partition seed
    say("BUOC 3: partition seed 44, 45")
    for ps in (44, 45):
        for a_ in ("0.1", "0.3"):
            for algo in ALGOS:
                run(f"PVL_PS{ps}_PP_SGD_n100_{tag(a_)}_{algo}", 42,
                    ["--set", f"data.npz_path={NPZ_TEST}"] + part_args(a_, ps)
                    + opt_args("sgd", choice[f"{algo}_sgd"]) + algo_args(algo), cell_rest)
    say("HOAN TAT PVL")


if __name__ == "__main__":
    main()
