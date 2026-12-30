"""DeepWeeds + MobileNetV2 pretrained on ImageNet, run on Kaggle (28/11/2026).
The design was written down before the runs.

Uses EXACTLY the split of the small-network branch (deepweeds_manifest.csv: client = camera unit, grouped by minute);
the only differences are 128x128 images and MobileNetV2 initialised from ImageNet. STEP is set at the top of the file for each kernel:
  "sweep"  : learning-rate selection on validation, partial 2/4, 50 rounds, seed 42; Adam {1e-4, 3e-4, 1e-3}, SGD {0.01, 0.03, 0.1};
             choose the learning rate with the highest mean validation accuracy over rounds 41-50; ties go to the smaller rate.
  "core:<seeds>" : test, {full 4/4 x 50 rounds, partial 2/4 x 100 rounds} x {Adam, SGD} x {FedAvg, SCAFFOLD}
             with the learning rates in LR_CHOICE (filled in after the sweep).
"""
STEP = "central:42,7,2024"
LR_CHOICE = {"fedavg_adam": "0.0001", "scaffold_adam": "0.0001"}   # from the learning-rate sweep, 29/11

import csv
import io
import json
import os
import shutil
import statistics as st
import subprocess
import sys
import time
import zipfile

os.environ["TF_USE_LEGACY_KERAS"] = "1"       # the engine is written for Keras 2 (tf.keras of TF 2.10)
W = os.environ.get("FL_W", "/kaggle/working")      # Colab: folder on Drive that keeps the results
CODE = f"{W}/code"
DATA = os.environ.get("FL_DATA", f"{W}/data")
import glob
IN = os.environ.get("FL_DW_IN") or sorted(glob.glob("/kaggle/input/**/deepweeds_manifest.csv", recursive=True))[0].rsplit("/", 1)[0]
S = 128


def sh(cmd):
    print("$", cmd, flush=True)
    return subprocess.run(cmd, shell=True, check=False)


def setup():
    shutil.copytree(f"{IN}/code", CODE, dirs_exist_ok=True)
    try:
        import tf_keras  # noqa: F401
    except ImportError:
        import tensorflow as tf
        mm = ".".join(tf.__version__.split(".")[:2])
        sh(f"pip install -q 'tf-keras~={mm}.0'")
    sh("pip install -q gdown")
    os.makedirs(DATA, exist_ok=True)
    if not os.path.exists(f"{DATA}/images.zip"):
        sh(f"gdown 1xnK3B6K6KekDI55vwJ0vnc2IGoDga9cj -O {DATA}/images.zip")
    build_npz()


def build_npz():
    import numpy as np
    from PIL import Image
    if os.path.exists(f"{DATA}/dw{S}_test.npz"):
        return
    man = list(csv.DictReader(open(f"{IN}/deepweeds_manifest.csv", encoding="utf-8")))
    zf = zipfile.ZipFile(f"{DATA}/images.zip")
    names = {n.split("/")[-1]: n for n in zf.namelist() if n.lower().endswith(".jpg")}
    d = {"train": ([], [], []), "val": ([], [], []), "test": ([], [], [])}
    for r in man:                                  # manifest order = order used in the small-network branch
        im = Image.open(io.BytesIO(zf.read(names[r["filename"]]))).convert("RGB").resize((S, S), Image.BILINEAR)
        X, Y, C = d[r["split"]]
        X.append(np.asarray(im, dtype=np.uint8)); Y.append(int(r["label"])); C.append(int(r["client"]))
    a = {k: (np.stack(v[0]), np.array(v[1], np.int64), np.array(v[2], np.int64)) for k, v in d.items()}
    xtr, ytr, ctr = a["train"]
    for k in ("val", "test"):
        np.savez(f"{DATA}/dw{S}_{k}.npz", x_train=xtr, y_train=ytr, x_test=a[k][0], y_test=a[k][1],
                 c_train=ctr, c_test=a[k][2])
    np.save(f"{DATA}/dw{S}_clients_train.npy", ctr)
    print({k: len(v[1]) for k, v in a.items()}, "train per client", np.bincount(ctr), flush=True)


def write_cfgs():
    import yaml
    b = yaml.safe_load(open(f"{CODE}/configs/dw_full.yaml"))
    b["data"]["npz_path"] = f"{DATA}/dw{S}_test.npz"
    b["partition"]["client_file"] = f"{DATA}/dw{S}_clients_train.npy"
    b["model"].update({"name": "mobilenet_v2_imnet", "input_shape": [S, S, 3], "num_classes": 9, "dropout_rate": 0.2})
    b["augmentation"]["pad_crop"] = 16
    full = json.loads(json.dumps(b)); full["server"]["num_rounds"] = 50
    pp = json.loads(json.dumps(b)); pp["server"]["num_rounds"] = 100
    pp["strategy"].update({"fraction_fit": 0.5, "min_fit_clients": 2})
    yaml.safe_dump(full, open(f"{CODE}/configs/dwpt_full.yaml", "w"), sort_keys=False)
    yaml.safe_dump(pp, open(f"{CODE}/configs/dwpt_pp.yaml", "w"), sort_keys=False)


def opt_args(opt, lr):
    if opt == "sgd":
        return ["--set", "client_training.optimizer=sgd", "--set", "client_training.momentum=0.0",
                "--set", "client_training.nesterov=false", "--set", f"client_training.learning_rate={lr}"]
    return ["--set", f"client_training.learning_rate={lr}"]


def run(cfg, name, seed, extra):
    out = f"{W}/results/{name}/seed_{seed}.json"
    if os.path.exists(out):
        return
    cmd = [sys.executable, "-u", "run.py", "--config", cfg, "--name", name, "--seeds", str(seed), "--engine", "simple",
           "--results-dir", f"{W}/results"] + extra
    t = time.time()
    os.makedirs(f"{W}/logs", exist_ok=True)
    with open(f"{W}/logs/{name}_{seed}.log", "w") as lf:
        subprocess.run(cmd, cwd=CODE, stdout=lf, stderr=subprocess.STDOUT, env={**os.environ, "TF_CPP_MIN_LOG_LEVEL": "2"})
    ok = os.path.exists(out)
    print(f"{'XONG' if ok else 'THAT BAI'} {name} seed {seed} {time.time() - t:.0f}s", flush=True)
    if not ok:
        print(open(f"{W}/logs/{name}_{seed}.log").read()[-3000:], flush=True)
        raise SystemExit(f"{name} seed {seed} that bai: dung kernel de khong phi quota")


def main():
    setup(); write_cfgs()
    algo = {"fedavg": [], "scaffold": ["--set", "strategy.name=SCAFFOLD"]}
    if STEP == "sweep":
        grid = {"adam": ["0.0001", "0.0003", "0.001"]}   # Adam only: Kaggle GPU quota
        for opt, lrs in grid.items():
            for al in algo:
                for lr in lrs:
                    run("configs/dwpt_pp.yaml", f"DWPT_LR_{al}_{opt}{lr}", 42,
                        ["--set", f"data.npz_path={DATA}/dw{S}_val.npz", "--set", "server.num_rounds=50"]
                        + opt_args(opt, lr) + algo[al])
        choice, table = {}, {}
        for opt, lrs in grid.items():
            for al in algo:
                sc = {}
                for lr in lrs:
                    f = f"{W}/results/DWPT_LR_{al}_{opt}{lr}/seed_42.json"
                    if os.path.exists(f):
                        acc = [r["accuracy"] for r in json.load(open(f))["rounds"] if r["round"] > 0]
                        sc[lr] = st.mean(acc[40:50])
                table[f"{al}_{opt}"] = sc
                if len(sc) == len(lrs):
                    choice[f"{al}_{opt}"] = max(lrs, key=lambda lr: (round(sc[lr], 6), -float(lr)))
        json.dump({"choice": choice, "val_acc_r41_50": table}, open(f"{W}/dwpt_lr_choice.json", "w"), indent=1)
        print("LR_CHOICE =", choice, flush=True)
    elif STEP.startswith("central:"):           # centralised MobileNetV2 reference (01/12/2026, added after the main runs): all training images in 1 client,
        for seed in [int(s) for s in STEP.split(":")[1].split(",")]:   # Adam at the learning rate chosen for FedAvg, 50 rounds x 5 epochs
            run("configs/dwpt_full.yaml", "DWPT_CENTRAL_ADAM", seed,
                ["--set", "clients.num_clients=1", "--set", "strategy.min_available_clients=1",
                 "--set", "strategy.min_fit_clients=1", "--set", "partition.merge_all=true"]
                + opt_args("adam", LR_CHOICE["fedavg_adam"]))
    else:
        seeds = [int(s) for s in STEP.split(":")[1].split(",")]
        for seed in seeds:
            for part in ("full", "pp"):
                for opt in ("adam",):
                    for al in algo:
                        run(f"configs/dwpt_{part}.yaml", f"DWPT_{part.upper()}_{opt.upper()}_{al}", seed,
                            opt_args(opt, LR_CHOICE[f"{al}_{opt}"]) + algo[al])
    shutil.rmtree(DATA, ignore_errors=True)       # do not copy the images to the output
    shutil.rmtree(CODE, ignore_errors=True)


if __name__ == "__main__":
    main()
