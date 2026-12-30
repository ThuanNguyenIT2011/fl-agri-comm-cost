"""DeepWeeds small network: rerun SCAFFOLD with SGD at learning rate 1.0 (01/12/2026).
Reason: the extended learning-rate grid on validation gave SGD 1.0 = 68.92% > 0.5 = 68.65%, so the rule "choose the highest" selects 1.0.
Runs: {full 4/4 x 100 rounds, partial 2/4 x 200 rounds} x seeds {42, 7, 2024}, TEST. Engine simple, as in the main runs.
Names: DW_FULL_SGD_scaffold_lr1, DW_PP_SGD_scaffold_lr1. Existing runs are skipped. Status: logs/dw_sgd1_status.log."""
import os, subprocess, sys, time
from datetime import datetime
NPZ_TEST = r"data/deepweeds64_test.npz"
ST = "logs/dw_sgd1_status.log"
def say(m):
    os.makedirs("logs", exist_ok=True)
    open(ST, "a", encoding="utf-8").write(f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {m}\n"); print(m, flush=True)
SGD = ["--set", "client_training.optimizer=sgd", "--set", "client_training.momentum=0.0",
       "--set", "client_training.nesterov=false", "--set", "client_training.learning_rate=1.0"]
say("BAT DAU SCAFFOLD SGD lr 1.0")
for seed in (42, 7, 2024):
    for cfg, name in (("configs/dw_full.yaml", "DW_FULL_SGD_scaffold_lr1"), ("configs/dw_pp.yaml", "DW_PP_SGD_scaffold_lr1")):
        if os.path.exists(f"results/{name}/seed_{seed}.json"):
            say(f"BO QUA {name} {seed}"); continue
        cmd = [sys.executable, "-u", "run.py", "--config", cfg, "--name", name, "--seeds", str(seed), "--engine", "simple",
               "--set", f"data.npz_path={NPZ_TEST}", "--set", "strategy.name=SCAFFOLD"] + SGD
        say(f"bat dau {name} seed {seed}")
        with open(f"logs/dw_{name}_{seed}.log", "w", encoding="utf-8") as lf:
            subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT)
        say(f"{'XONG' if os.path.exists(f'results/{name}/seed_{seed}.json') else 'THAT BAI'} {name} {seed}")
        time.sleep(60)
say("HOAN TAT SGD1")
