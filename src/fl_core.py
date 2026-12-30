"""Federated learning simulation with Flower, run locally on one machine."""
from __future__ import annotations

import math
import os
import platform
import time
import warnings

import numpy as np

from .data import (apply_channel_norm, array_md5, build_partitions, channel_stats,
                   describe_partitions, load_cifar10, preprocess)
from .models import build_model
from .seeding import enable_determinism, set_global_seed


def _versions() -> dict:
    import flwr
    import ray
    import tensorflow as tf
    return {
        "python": platform.python_version(),
        "platform": f"{platform.system()} {platform.machine()}",
        "tensorflow": tf.__version__,
        "keras": tf.keras.__version__,
        "flower": flwr.__version__,
        "ray": ray.__version__,
        "numpy": np.__version__,
    }


class CIFARClient:
    """Wrapped in a function to defer importing flwr until it is actually needed."""




_THREADS_LIMITED = False


def limit_actor_threads(num_cpus: int) -> None:
    """Limit the number of TensorFlow threads in each Ray actor.

    By default TF uses every core for intra-op work, so 3 actors x 12 cores = 36 threads
    compete for 12 physical cores. We measured a load average of 36-50 and kernel_task
    above 100% CPU (a sign of thermal throttling). Limiting by client_resources makes the
    total number of threads match the number of cores.
    """
    global _THREADS_LIMITED
    if _THREADS_LIMITED:
        return
    import tensorflow as tf
    try:
        tf.config.threading.set_intra_op_parallelism_threads(max(1, num_cpus))
        tf.config.threading.set_inter_op_parallelism_threads(max(1, num_cpus // 2))
    except RuntimeError:
        pass          # TF is already initialised; this can no longer be changed
    _THREADS_LIMITED = True


def make_train_dataset(x, y, batch_size: int, seed: int, aug_cfg: dict | None):
    """Return the tf.data.Dataset for local training.

    Without augmentation, return None so that model.fit() receives the numpy arrays
    directly as before, which keeps the original behaviour and the baseline results unchanged.
    """
    import tensorflow as tf

    aug_cfg = aug_cfg or {}
    if not aug_cfg.get("enabled", False):
        return None

    pad = int(aug_cfg.get("pad_crop", 4))
    flip = bool(aug_cfg.get("random_flip", True))
    autotune = tf.data.AUTOTUNE

    cut = int(aug_cfg.get("cutout", 0))
    H, W = int(x.shape[1]), int(x.shape[2])   # 32 for CIFAR/PlantVillage, 64 for DeepWeeds (28/11/2026)

    def _augment(img, label):
        if flip:
            img = tf.image.random_flip_left_right(img)
        if pad > 0:
            img = tf.image.resize_with_crop_or_pad(img, H + 2 * pad, W + 2 * pad)
            img = tf.image.random_crop(img, size=[H, W, 3])
        if cut > 0:
            # Cutout: erase a random square. With data standardised per
            # channel, the value 0 is the mean pixel of the training set.
            cy = tf.random.uniform([], 0, H, dtype=tf.int32)
            cx = tf.random.uniform([], 0, W, dtype=tf.int32)
            half = cut // 2
            yy = tf.range(H)[:, None]
            xx = tf.range(W)[None, :]
            hole = ((yy >= cy - half) & (yy < cy + half) &
                    (xx >= cx - half) & (xx < cx + half))
            img = img * tf.cast(~hole, img.dtype)[:, :, None]
        return img, label

    ds = tf.data.Dataset.from_tensor_slices((x, y))
    ds = ds.shuffle(min(len(x), 10_000), seed=seed, reshuffle_each_iteration=True)
    ds = ds.map(_augment, num_parallel_calls=autotune)
    return ds.batch(batch_size).prefetch(autotune)


def _make_client_class():
    import flwr as fl

    class _Client(fl.client.NumPyClient):
        def __init__(self, cid, model, train_data, test_data, aug_cfg=None, seed=0):
            self.cid = cid
            self.model = model
            self.train_data = train_data
            self.test_data = test_data
            self.aug_cfg = aug_cfg
            self.seed = seed

        def get_parameters(self, config):
            return self.model.get_weights()

        def fit(self, parameters, config):
            self.model.set_weights(parameters)
            x, y = self.train_data
            batch_size = config.get("batch_size", 32)
            if config.get("lr") is not None:
                self.model.optimizer.learning_rate.assign(float(config["lr"]))
            ds = make_train_dataset(x, y, batch_size, self.seed, self.aug_cfg)

            if ds is None:
                self.model.fit(x, y, epochs=config.get("epochs", 1),
                               batch_size=batch_size,
                               verbose=config.get("verbose", 0), shuffle=True)
            else:
                self.model.fit(ds, epochs=config.get("epochs", 1),
                               verbose=config.get("verbose", 0))
            return self.model.get_weights(), len(x), {}

        def evaluate(self, parameters, config):
            self.model.set_weights(parameters)
            x, y = self.test_data
            loss, acc = self.model.evaluate(x, y, verbose=0)
            return float(loss), len(x), {"accuracy": float(acc)}

    return _Client


def lr_for_round(server_round: int, train_cfg: dict, total_rounds: int) -> float:
    """Learning rate of the current round.

    Cosine decay over federated rounds, not over local epochs: the server sets the
    learning rate and sends it with the training instruction, and the client applies it.
    This leaves FedAvg and its aggregation formula unchanged.
    """
    base = float(train_cfg.get("learning_rate", 1e-3))
    sch = train_cfg.get("lr_schedule") or {}
    if not sch.get("enabled", False):
        return base
    floor = float(sch.get("min_lr_ratio", 0.05))
    t = (server_round - 1) / max(1, total_rounds - 1)
    return base * (floor + (1.0 - floor) * 0.5 * (1.0 + math.cos(math.pi * t)))


def local_epochs_for_round(server_round: int, train_cfg: dict) -> int:
    dyn = train_cfg.get("dynamic_epochs", {}) or {}
    if dyn.get("enabled", False):
        return (dyn["initial_epochs"] if server_round < dyn["switch_round"]
                else dyn["final_epochs"])
    return train_cfg.get("epochs", 1)


def run_simulation(config: dict, seed: int, verbose: bool = True) -> dict:
    """Run one complete FL experiment with one seed. Return the history as a dict."""
    warnings.filterwarnings("ignore")
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

    exp_cfg = config.get("experiment", {})
    if exp_cfg.get("deterministic", False):
        enable_determinism()
    set_global_seed(seed)

    import flwr as fl
    import tensorflow as tf

    # ---------------------------------------------------------------- data
    data_cfg = config["data"]
    (x_tr_raw, y_tr_raw), (x_te_raw, y_te_raw) = load_cifar10(
        data_cfg["tar_path"],
        verify_md5=data_cfg.get("verify_md5", True),
        expected_md5=data_cfg.get("expected_md5"),
    )
    fingerprint = {
        "x_train": array_md5(x_tr_raw), "y_train": array_md5(y_tr_raw),
        "x_test": array_md5(x_te_raw), "y_test": array_md5(y_te_raw),
    }

    num_classes = config["model"].get("num_classes", 10)
    x_train, y_train = preprocess(x_tr_raw, y_tr_raw, num_classes)
    x_test, y_test = preprocess(x_te_raw, y_te_raw, num_classes)

    if data_cfg.get("normalization", "scale01") == "per_channel":
        stats = channel_stats(x_train)
        x_train = apply_channel_norm(x_train, stats)
        x_test = apply_channel_norm(x_test, stats)
        if verbose:
            print(f"  chuẩn hoá theo kênh: mean={stats[0].round(4)} std={stats[1].round(4)}")

    num_clients = config["clients"]["num_clients"]
    partitions = build_partitions(y_train, config.get("partition", {}), num_clients, seed)
    client_data = [(x_train[idx], y_train[idx]) for idx in partitions]

    if verbose:
        print(f"  fingerprint x_train = {fingerprint['x_train']}")
        print(describe_partitions(partitions, y_train))

    # ---------------------------------------------------------------- model
    train_cfg = config["client_training"]

    set_global_seed(seed)
    global_model = build_model(config["model"], train_cfg)
    initial_weights = global_model.get_weights()

    # ------------------------------------------------------------- client / FL
    ClientCls = _make_client_class()

    def client_fn(cid: str):
        limit_actor_threads(
            (config.get("simulation", {}).get("client_resources") or {}).get("num_cpus", 4))
        set_global_seed(seed + 1000 * int(cid))
        model = build_model(config["model"], train_cfg)
        return ClientCls(cid, model, client_data[int(cid)], (x_test, y_test),
                         aug_cfg=config.get("augmentation"),
                         seed=seed + int(cid)).to_client()

    total_rounds = config["server"]["num_rounds"]

    def fit_config(server_round: int):
        return {
            "epochs": local_epochs_for_round(server_round, train_cfg),
            "batch_size": train_cfg.get("batch_size", 64),
            "verbose": train_cfg.get("verbose", 0),
            "lr": lr_for_round(server_round, train_cfg, total_rounds),
        }

    def weighted_average(metrics):
        total = sum(n for n, _ in metrics)
        return {"accuracy": sum(n * m["accuracy"] for n, m in metrics) / total}

    rounds_log: dict[int, dict] = {}

    def evaluate_fn(server_round, parameters, cfg):
        """Centralised evaluation: once on the global model, instead of having all
        3 clients evaluate on the same test set (three identical evaluations)."""
        global_model.set_weights(parameters)
        loss, acc = global_model.evaluate(x_test, y_test, verbose=0)
        rounds_log.setdefault(server_round, {}).update(
            {"round": server_round, "loss": float(loss), "accuracy": float(acc)})
        if verbose:
            tag = "khởi tạo" if server_round == 0 else f"round {server_round:3d}"
            print(f"  [{tag}] loss={loss:.4f}  accuracy={acc:.4f}", flush=True)
        return float(loss), {"accuracy": float(acc)}

    strat_cfg = config["strategy"]
    eval_cfg = config.get("evaluation", {})
    server_side_eval = eval_cfg.get("server_side", True)
    distributed_eval = eval_cfg.get("distributed", False)
    fraction_evaluate = strat_cfg.get("fraction_evaluate", 1.0) if distributed_eval else 0.0

    strategy = fl.server.strategy.FedAvg(
        fraction_fit=strat_cfg.get("fraction_fit", 1.0),
        fraction_evaluate=fraction_evaluate,
        min_fit_clients=strat_cfg.get("min_fit_clients", num_clients),
        min_evaluate_clients=strat_cfg.get("min_evaluate_clients", num_clients),
        min_available_clients=strat_cfg.get("min_available_clients", num_clients),
        on_fit_config_fn=fit_config,
        evaluate_metrics_aggregation_fn=weighted_average,
        evaluate_fn=evaluate_fn if server_side_eval else None,
        initial_parameters=fl.common.ndarrays_to_parameters(initial_weights),
    )

    sim_cfg = config.get("simulation", {})
    ray_args = {"include_dashboard": False, "log_to_driver": verbose}
    if sim_cfg.get("ray_num_cpus"):
        ray_args["num_cpus"] = sim_cfg["ray_num_cpus"]

    t0 = time.time()
    hist = fl.simulation.start_simulation(
        client_fn=client_fn,
        num_clients=num_clients,
        config=fl.server.ServerConfig(num_rounds=config["server"]["num_rounds"]),
        strategy=strategy,
        client_resources=sim_cfg.get("client_resources", {"num_cpus": 1, "num_gpus": 0}),
        ray_init_args=ray_args,
    )
    wall = time.time() - t0

    for rnd, acc in hist.metrics_distributed.get("accuracy", []):
        rounds_log.setdefault(rnd, {"round": rnd}).update({"distributed_accuracy": acc})
    for rnd, loss in hist.losses_distributed:
        rounds_log.setdefault(rnd, {"round": rnd}).update({"distributed_loss": loss})

    return {
        "seed": seed,
        "wall_time_sec": wall,
        "data_fingerprint": fingerprint,
        "client_sizes": [len(p) for p in partitions],
        "rounds": [rounds_log[k] for k in sorted(rounds_log)],
        "config": config,
        "versions": _versions(),
    }
