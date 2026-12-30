"""SCAFFOLD checks on the DeepWeeds small network (01/12/2026), run after the main runs.
  1. DW_DIAG_SCZERO   : SCAFFOLD with the correction c - c_i set to 0, full 4/4, Adam 0.003, seed 42, test.
                        Must be close to DW_FULL_ADAM_fedavg seed 42 if the hand-written loop is correct.
  2. DW_DIAG_SCDEBUG  : actual SCAFFOLD, full 4/4, Adam 0.01 (selected rate), seed 42, test, FL_SCAFFOLD_DEBUG=1
                        to log |c - c_i| and |c_i+| for each client in each round.
  3-4. DW_LR_scaffold_adam0.03, DW_LR_scaffold_sgd1.0 : extend SCAFFOLD's learning-rate grid on VALIDATION,
                        partial 2/4, 100 rounds, seed 42 (same design as step 1 of run_dw.py).
Runs that already have seed_<s>.json are skipped. Status: logs/dw_diag_status.log."""
import os, subprocess, sys, time
from datetime import datetime
NPZ_VAL, NPZ_TEST = r"data/deepweeds64_val.npz", r"data/deepweeds64_test.npz"
ST = "logs/dw_diag_status.log"
def say(m):
    os.makedirs("logs", exist_ok=True)
    open(ST, "a", encoding="utf-8").write(f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {m}\n"); print(m, flush=True)
SGD = lambda lr: ["--set", "client_training.optimizer=sgd", "--set", "client_training.momentum=0.0",
                  "--set", "client_training.nesterov=false", "--set", f"client_training.learning_rate={lr}"]
ADAM = lambda lr: ["--set", f"client_training.learning_rate={lr}"]
SC = ["--set", "strategy.name=SCAFFOLD"]
RUNS = [
    ("configs/dw_full.yaml", "DW_DIAG_SCZERO", ["--set", f"data.npz_path={NPZ_TEST}"] + ADAM("0.003") + SC, {"FL_SCAFFOLD_ZERO": "1"}),
    ("configs/dw_full.yaml", "DW_DIAG_SCDEBUG", ["--set", f"data.npz_path={NPZ_TEST}"] + ADAM("0.01") + SC, {"FL_SCAFFOLD_DEBUG": "1"}),
    ("configs/dw_pp.yaml", "DW_LR_scaffold_adam0.03", ["--set", f"data.npz_path={NPZ_VAL}", "--set", "server.num_rounds=100"] + ADAM("0.03") + SC, {}),
    ("configs/dw_pp.yaml", "DW_LR_scaffold_sgd1.0", ["--set", f"data.npz_path={NPZ_VAL}", "--set", "server.num_rounds=100"] + SGD("1.0") + SC, {}),
]
say("BAT DAU chan doan SCAFFOLD")
for cfg, name, extra, env in RUNS:
    if os.path.exists(f"results/{name}/seed_42.json"):
        say(f"BO QUA {name}"); continue
    cmd = [sys.executable, "-u", "run.py", "--config", cfg, "--name", name, "--seeds", "42", "--engine", "simple"] + extra
    say(f"bat dau {name} | {env} | " + " ".join(cmd[3:]))
    with open(f"logs/dw_{name}_42.log", "w", encoding="utf-8") as lf:
        subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, env={**os.environ, **env})
    say(f"{'XONG' if os.path.exists(f'results/{name}/seed_42.json') else 'THAT BAI'} {name}")
    time.sleep(120)
say("HOAN TAT DIAG")
