"""PlantVillage (image-level split): run ONE batch of the 48-cell grid, then stop. Copy of run_batch.py with only
the dataset (plantvillage_32.npz, 38 classes), the result-folder names (prefix PV_) and the log changed.

    python run_batch_pv.py <batch 1-12> [--after <status log that must contain HOAN TAT before starting>]

Grid: data {IID, alpha 0.5, 0.3, 0.1} x {FedAvg, FedProx, SCAFFOLD} x {100 clients, all 100 taking part,
100 rounds; 100 clients, 10 chosen per round, 500 rounds} x {Adam, SGD}. Folder names:
F100_[SGD_]<iid|aX>_<algo>, PP_[SGD_]n100_<iid|aX>_<algo>.

Calls run.py through subprocess (avoids the = and | pitfalls of cmd). Skips cells that already have seed_42.json.
"""
import json
import os
import statistics as st
import subprocess
import sys
import time
from datetime import datetime

SGD = ["--set", "client_training.optimizer=sgd", "--set", "client_training.momentum=0.0",
       "--set", "client_training.nesterov=false", "--set", "client_training.learning_rate=0.2"]   # selected on PlantVillage: 83.24 against 73.27 at 0.05
FULL_CFG = "configs/pv_full.yaml"                   # 100 clients, all 100 taking part, IID, Adam, 100 rounds
PP_CFG = "configs/pv_pp.yaml"                       # 100 client, 10/round, 500 round
MU_CANDS = {"SGD_P100_mu0.0001": "0.0001", "SGD_P100_mu0.001": "0.001", "SGD_P100_mu0.01": "0.01"}

# batch -> [(participation, data, optimizer, [algorithms])]
ALL = ["fedavg", "fedprox", "scaffold"]
BATCHES = {
    1: [("pp", "iid", "adam", ALL), ("pp", "iid", "sgd", ALL)],
    2: [("full", "iid", "sgd", ALL)],
    3: [("full", "iid", "adam", ALL)],
    4: [("pp", "0.5", "adam", ALL), ("pp", "0.5", "sgd", ALL)],
    5: [("full", "0.5", "adam", ALL)],
    6: [("full", "0.5", "sgd", ALL)],
    7: [("pp", "0.3", "adam", ALL), ("pp", "0.3", "sgd", ALL)],
    8: [("full", "0.3", "adam", ALL)],
    9: [("full", "0.3", "sgd", ALL)],
    10: [("pp", "0.1", "sgd", ALL), ("pp", "0.1", "adam", ALL)],
    11: [("full", "0.1", "adam", ALL)],
    12: [("full", "0.1", "sgd", ALL)],
}


def tag(a):
    return "iid" if a == "iid" else f"a{a}"


def part_args(a):
    return ["--set", "partition.scheme=iid"] if a == "iid" else \
        ["--set", "partition.scheme=dirichlet", "--set", f"partition.alpha={a}"]


def mu_sgd():
    """FedProx mu with SGD: the mu with the highest mean of the last 20 rounds on seed 42 in the mu-selection run (3 clients)."""
    best, score = None, None
    for n, mu in MU_CANDS.items():
        p = f"results/{n}/seed_42.json"
        if os.path.exists(p):
            h = json.load(open(p, encoding="utf-8"))
            s = st.mean([r["accuracy"] for r in h["rounds"] if r["round"] > 0][-20:])
            if score is None or s > score:
                best, score = mu, s
    return best or "0.0001"


def jobs(n):
    out = []
    mu = "0.001"   # reuse the mu of the CIFAR-10 grid; not reselected for PlantVillage
    for p, a, opt, algos in BATCHES[n]:
        s = "SGD_" if opt == "sgd" else ""
        for algo in algos:
            if p == "full":
                name, cfg = f"PV_F100_{s}{tag(a)}_{algo}", FULL_CFG
            else:
                name, cfg = f"PV_PP_{s}n100_{tag(a)}_{algo}", PP_CFG
            extra = part_args(a) + (SGD if opt == "sgd" else [])
            if algo == "fedprox":
                extra += ["--set", f"strategy.proximal_mu={mu if opt == 'sgd' else '0.0001'}"]
            elif algo == "scaffold":
                extra += ["--set", "strategy.name=SCAFFOLD"]
            out.append((name, cfg, extra))
    return out


def main():
    n = int(sys.argv[1])
    after = sys.argv[sys.argv.index("--after") + 1] if "--after" in sys.argv else None
    status = f"logs/pv_lo{n}_status.log"
    os.makedirs("logs", exist_ok=True)

    def say(msg):
        with open(status, "a", encoding="utf-8") as f:
            f.write(f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {msg}\n")
        print(msg, flush=True)

    say(f"BAT DAU lo PV {n}")
    # --wait-lo K: wait until batch K writes "HOAN TAT lo K"; --rest M: then rest M minutes before running.
    wait_lo = sys.argv[sys.argv.index("--wait-lo") + 1] if "--wait-lo" in sys.argv else None
    rest = float(sys.argv[sys.argv.index("--rest") + 1]) if "--rest" in sys.argv else 0.0
    # --cell-rest M: nghi M phut sau moi o trong lo
    cell_rest = float(sys.argv[sys.argv.index("--cell-rest") + 1]) if "--cell-rest" in sys.argv else 0.0
    if wait_lo:
        wf = f"logs/pv_lo{wait_lo}_status.log"
        say(f"doi lo {wait_lo} xong ({wf} ghi 'HOAN TAT lo {wait_lo}')")
        while True:
            txt = open(wf, encoding="utf-8", errors="replace").read() if os.path.exists(wf) else ""
            if f"HOAN TAT lo {wait_lo}" in txt:
                break
            time.sleep(120)
        say(f"lo {wait_lo} da xong")
    if rest > 0:
        say(f"may nghi {rest:g} phut")
        time.sleep(rest * 60)
        say("het gio nghi")
    if after:
        say(f"doi {after} ghi HOAN TAT")
        while True:
            txt = open(after, encoding="utf-8", errors="replace").read() if os.path.exists(after) else ""
            if any(line.rstrip().endswith("] HOAN TAT") or line.rstrip().endswith("HOAN TAT ")
                   or line.strip().endswith(" HOAN TAT") for line in txt.splitlines()
                   if "seeds9 da" not in line):
                break
            time.sleep(120)
        say(f"{after} da HOAN TAT")
    J = jobs(n)
    say(f"{len(J)} viec: " + ", ".join(j[0] for j in J) + f" | mu FedProx SGD = {mu_sgd()}")
    for name, cfg, extra in J:
        if os.path.exists(f"results/{name}/seed_42.json"):
            say(f"BO QUA {name} - da co seed_42.json")
            continue
        cmd = [sys.executable, "-u", "run.py", "--config", cfg, "--name", name, "--seeds", "42",
               "--engine", "simple"] + extra
        say(f"bat dau {name} | " + " ".join(cmd[3:]))
        with open(f"logs/lo{n}_{name}_42.log", "w", encoding="utf-8") as lf:
            subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT)
        say(f"{'XONG' if os.path.exists(f'results/{name}/seed_42.json') else 'THAT BAI'} {name}")
        # nghi giua cac o: luoi nay chay ca tuan, khong de GPU chay lien 18 tieng
        if cell_rest > 0 and (name, cfg, extra) != J[-1]:
            say(f"may nghi {cell_rest:g} phut truoc o tiep theo")
            time.sleep(cell_rest * 60)
    say(f"HOAN TAT lo {n} - may nghi, cho lenh chay lo tiep")


if __name__ == "__main__":
    main()
