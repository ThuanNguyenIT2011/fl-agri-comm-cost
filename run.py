#!/usr/bin/env python
"""Run a federated learning experiment locally.

Examples:
    python run.py                                   # use configs/base.yaml
    python run.py --seeds 1 2 3 4 5                 # override the list of seeds
    python run.py --set model.name=mlp --name mlp_run
    python run.py --set partition.scheme=dirichlet --set partition.alpha=0.1 \
                  --name noniid_a01
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import warnings
from datetime import datetime
from pathlib import Path

warnings.filterwarnings("ignore")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import yaml

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))


def apply_override(cfg: dict, expr: str) -> None:
    """--set a.b.c=value; the value is parsed with YAML syntax."""
    key, _, raw = expr.partition("=")
    if not _:
        raise ValueError(f"--set cần dạng khoa.gia_tri, nhận {expr!r}")
    node = cfg
    parts = key.split(".")
    for p in parts[:-1]:
        node = node.setdefault(p, {})
    node[parts[-1]] = yaml.safe_load(raw)


def main() -> int:
    ap = argparse.ArgumentParser(description="Thực nghiệm FL trên CIFAR-10 (cục bộ)")
    ap.add_argument("--config", default="configs/base.yaml")
    ap.add_argument("--name", help="ghi đè experiment.name")
    ap.add_argument("--seeds", type=int, nargs="+", help="ghi đè experiment.seeds")
    ap.add_argument("--rounds", type=int, help="ghi đè server.num_rounds")
    ap.add_argument("--epochs", type=int, help="ghi đè client_training.epochs")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="ghi đè bất kỳ khoá nào, lặp lại được")
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--engine", choices=["flower", "simple"],
                    help="flower = mô phỏng bằng Ray; simple = FedAvg thuần Python")
    ap.add_argument("--force", action="store_true",
                    help="chạy lại cả seed đã có kết quả")
    args = ap.parse_args()

    cfg_path = (ROOT / args.config) if not Path(args.config).is_absolute() else Path(args.config)
    config = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))

    if args.name:
        config.setdefault("experiment", {})["name"] = args.name
    if args.seeds:
        config.setdefault("experiment", {})["seeds"] = args.seeds
    if args.rounds:
        config["server"]["num_rounds"] = args.rounds
    if args.epochs:
        config["client_training"]["epochs"] = args.epochs
    if args.engine:
        config.setdefault("simulation", {})["engine"] = args.engine
    for expr in args.set:
        apply_override(config, expr)

    # data paths are resolved from the project root so the script runs from any folder.
    # tar_path = CIFAR-10, npz_path = a preprocessed dataset (PlantVillage, DeepWeeds).
    for key in ("tar_path", "npz_path"):
        if config["data"].get(key):
            q = Path(config["data"][key])
            config["data"][key] = str(q if q.is_absolute() else ROOT / q)
    if not (config["data"].get("tar_path") or config["data"].get("npz_path")):
        raise SystemExit("config thiếu data.tar_path hoặc data.npz_path")

    exp_name = config["experiment"]["name"]
    seeds = config["experiment"]["seeds"]
    out_dir = Path(args.results_dir)
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir
    out_dir = out_dir / exp_name
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.yaml").write_text(
        yaml.safe_dump(config, allow_unicode=True, sort_keys=False), encoding="utf-8")

    # engine "simple" = FedAvg in plain Python, without Flower/Ray.
    # Required on Windows: GPU support needs TF<=2.10 (protobuf 3), Flower needs protobuf 4.
    engine = config.get("simulation", {}).get("engine", "flower")
    if engine == "simple":
        from src.simple_fl import run_simulation
    else:
        from src.fl_core import run_simulation

    print("=" * 70)
    print(f"THỰC NGHIỆM: {exp_name}")
    print(f"  mô hình      : {config['model']['name']}")
    print(f"  client       : {config['clients']['num_clients']} "
          f"({config['partition']['scheme']})")
    print(f"  round x epoch: {config['server']['num_rounds']} x "
          f"{config['client_training']['epochs']}")
    print(f"  engine       : {config.get('simulation', {}).get('engine', 'flower')}")
    print(f"  seeds        : {seeds}")
    print(f"  kết quả      : {out_dir}")
    print("=" * 70, flush=True)

    for i, seed in enumerate(seeds, 1):
        dest = out_dir / f"seed_{seed}.json"
        if dest.exists() and not args.force:
            print(f"\n[{i}/{len(seeds)}] seed={seed} — đã có {dest.name}, bỏ qua "
                  "(dùng --force để chạy lại)")
            continue

        print(f"\n[{i}/{len(seeds)}] seed={seed}  bắt đầu {datetime.now():%H:%M:%S}",
              flush=True)
        history = run_simulation(config, seed)
        dest.write_text(json.dumps(history, indent=2, ensure_ascii=False),
                        encoding="utf-8")

        accs = [r["accuracy"] for r in history["rounds"] if "accuracy" in r]
        best = max(accs) if accs else float("nan")
        print(f"      xong sau {history['wall_time_sec']/60:.1f} phút | "
              f"cuối={accs[-1]:.4f} tốt nhất={best:.4f} | -> {dest.name}", flush=True)

    print(f"\nXong. Tổng hợp kết quả:\n  python aggregate.py --name {exp_name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
