"""FedAvg loop in plain Python, without Flower/Ray.

Why: on Windows, the GPU works only with TensorFlow <= 2.10, which requires
protobuf 3.19, while Flower 1.11 requires protobuf 4. Changing versions cannot
resolve this conflict.

FedAvg is a weighted average by sample count:

    w_{t+1} = sum_k (n_k / n) * w_k

so writing it directly gives a mathematically equivalent result. Clients run
sequentially instead of in parallel, which is what we want on a 4 GB GPU: three
TensorFlow processes at once would run out of memory.

Three algorithms, selected by the ``strategy`` configuration:

- FedAvg   (default).
- FedProx  (``proximal_mu > 0``).
- SCAFFOLD (``name: SCAFFOLD``).

Random client selection in each round (partial participation): ``fraction_fit < 1``.
Clients per round = max(floor(fraction_fit * N), min_fit_clients), as in Flower.
With ``fraction_fit = 1`` all clients take part in the original order and no random
number is drawn, so earlier runs are reproduced exactly.

The returned history has the same format as fl_core, so every reporting tool can be
reused without changes.
"""
from __future__ import annotations

import os
import platform
import time
import warnings

import numpy as np

from .data import (apply_channel_norm, array_md5, build_partitions,
                   channel_stats, describe_partitions, load_dataset, preprocess)
from .models import build_model
from .seeding import enable_determinism, set_global_seed


def _versions() -> dict:
    import tensorflow as tf
    v = {"python": platform.python_version(),
         "platform": f"{platform.system()} {platform.machine()}",
         "tensorflow": tf.__version__,
         # tf.keras through tf-keras (Kaggle, TF_USE_LEGACY_KERAS=1) has no __version__
         "keras": getattr(tf.keras, "__version__", None) or getattr(__import__("tf_keras"), "__version__", "?")
         if not hasattr(tf.keras, "__version__") else tf.keras.__version__,
         "numpy": np.__version__, "engine": "simple_fl"}
    for name, mod in (("flower", "flwr"), ("ray", "ray")):
        try:
            v[name] = __import__(mod).__version__
        except Exception:
            v[name] = "không dùng"
    return v


def fedavg(weight_list, counts):
    """Weighted average by sample count, which is the FedAvg formula."""
    total = float(sum(counts))
    out = []
    for layer in zip(*weight_list):
        acc = np.zeros_like(layer[0], dtype=np.float64)
        for w, n in zip(layer, counts):
            acc += np.asarray(w, dtype=np.float64) * (n / total)
        out.append(acc.astype(layer[0].dtype))
    return out


def cpu_dataset(x, y, batch_size: int, seed: int, shuffle: bool = True):
    """tf.data pipeline that keeps the data on the CPU and moves one batch at a time to the GPU.

    Passing numpy arrays directly to fit()/evaluate() makes TensorFlow create a constant
    tensor for the WHOLE array on the GPU, 205 MB per client, repeated every round.
    A 4 GB GTX 1650 fills up after about 7 rounds and reports "Dst tensor is not initialized".

    The shuffle buffer equals the number of samples, to match shuffle=True in
    model.fit(), i.e. a full permutation rather than a windowed shuffle.
    """
    import tensorflow as tf
    with tf.device("/CPU:0"):
        ds = tf.data.Dataset.from_tensor_slices((x, y))
        if shuffle:
            ds = ds.shuffle(len(x), seed=seed, reshuffle_each_iteration=True)
        return ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)


def reset_optimizer_state(opt) -> None:
    """Reset the optimizer to its freshly initialised state without allocating new memory.

    Needed because the Flower version builds a new model for each client in each round,
    so Adam's moments always start from 0. If the state were kept, Adam would be warm-started
    and would converge artificially faster.

    The API differs between the two Keras generations: Keras 3 (TF 2.16) uses the
    ``variables`` attribute, Keras 2 (TF 2.10, the last version with GPU support on Windows)
    uses the ``variables()`` method or ``get_weights()``.
    """
    import tensorflow as tf
    vs = getattr(opt, "variables", None)
    if callable(vs):
        vs = vs()
    if vs:
        for v in vs:
            v.assign(tf.zeros_like(v))
        return
    if hasattr(opt, "get_weights"):
        ws = opt.get_weights()
        if ws:
            opt.set_weights([np.zeros_like(w) for w in ws])


def clients_per_round(scfg: dict, num_clients: int) -> int:
    """Number of clients taking part in each round, following Flower's rule."""
    frac = float(scfg.get("fraction_fit", 1.0) or 1.0)
    if frac >= 1.0:
        return num_clients
    k = max(int(frac * num_clients), int(scfg.get("min_fit_clients", 1) or 1))
    return min(num_clients, max(1, k))


def run_simulation(config: dict, seed: int, verbose: bool = True) -> dict:
    warnings.filterwarnings("ignore")
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

    from .fl_core import local_epochs_for_round, lr_for_round, make_train_dataset

    if config.get("experiment", {}).get("deterministic", False):
        enable_determinism()
    set_global_seed(seed)

    scfg = config.get("strategy", {}) or {}
    # mu > 0 -> FedProx (Li et al. 2020); mu = 0 -> plain FedAvg
    mu = float(scfg.get("proximal_mu", 0.0) or 0.0)
    scaffold = str(scfg.get("name", "FedAvg")).lower() == "scaffold"
    if scaffold and mu > 0:
        raise ValueError("SCAFFOLD và FedProx (proximal_mu > 0) không dùng cùng lúc")
    # FedAvgM (Hsu et al. 2019): momentum AT THE SERVER on the aggregated update.
    #   u = w_avg - w_cu;  v <- beta*v + u;  w_moi = w_cu + v
    # beta = 0 gives FedAvg back. It costs no extra byte of communication,
    # because clients send exactly what they send for FedAvg.
    server_momentum = float(scfg.get("server_momentum", 0.0) or 0.0)
    if server_momentum and (scaffold or mu > 0):
        raise ValueError("server_momentum chỉ dùng với FedAvg (FedAvgM)")
    if not 0.0 <= server_momentum < 1.0:
        raise ValueError(f"server_momentum phải trong [0, 1), nhận {server_momentum}")
    momentum_buf = None
    trainable_mask = None

    import tensorflow as tf
    for g in tf.config.list_physical_devices("GPU"):
        try:
            tf.config.experimental.set_memory_growth(g, True)
        except RuntimeError:
            pass

    # ------------------------------------------------------------------ data
    dcfg = config["data"]
    (xtr, ytr), (xte, yte) = load_dataset(dcfg)
    fingerprint = {"x_train": array_md5(xtr), "y_train": array_md5(ytr),
                   "x_test": array_md5(xte), "y_test": array_md5(yte)}

    ncls = config["model"].get("num_classes", 10)
    x_train, y_train = preprocess(xtr, ytr, ncls)
    x_test, y_test = preprocess(xte, yte, ncls)
    if dcfg.get("normalization", "scale01") == "per_channel":
        st = channel_stats(x_train)
        x_train = apply_channel_norm(x_train, st)
        x_test = apply_channel_norm(x_test, st)

    num_clients = config["clients"]["num_clients"]
    parts = build_partitions(y_train, config.get("partition", {}), num_clients, seed)
    client_data = [(x_train[i], y_train[i]) for i in parts]
    per_round = clients_per_round(scfg, num_clients)
    # Separate generator for client selection: it does not touch the global RNG, which
    # set_global_seed reseeds before each client.
    sel_rng = np.random.default_rng([seed, 20260913])
    if verbose:
        algo = (f"SCAFFOLD (option {str(scfg.get('scaffold_option', 'II')).upper()})"
                if scaffold else
                f"FedProx (mu={mu})" if mu > 0 else "FedAvg")
        print(f"  thuật toán: {algo}")
        print(f"  client mỗi round: {per_round}/{num_clients}")
        print(f"  fingerprint x_train = {fingerprint['x_train']}")
        print(f"  thiết bị: {tf.config.list_physical_devices('GPU') or 'CPU'}")
        if num_clients <= 10:
            print(describe_partitions(parts, y_train))

    # ------------------------------------------------------------------ model
    tcfg = config["client_training"]
    acfg = config.get("augmentation")
    sim_cfg = config.get("simulation", {}) or {}
    total_rounds = config["server"]["num_rounds"]

    set_global_seed(seed)
    global_model = build_model(config["model"], tcfg)
    weights = global_model.get_weights()

    # One model graph is reused for all clients to save GPU memory, but the optimizer
    # MUST be reset before each training pass. The Flower version builds a new
    # model for each client in each round, so the Adam state always restarts
    # from 0. If the optimizer were kept, Adam's moments would accumulate across
    # all clients and all rounds; Adam would be warm-started and converge
    # artificially faster. Measured: round 4 was 1.96 percentage points above the Flower version.
    client_model = build_model(config["model"], tcfg)

    # Reset the optimizer state in place for each client in each round. compile() is
    # not called again: each compile creates a new set of optimizer variables on the GPU while the old
    # set is not released, and a 4 GB GTX 1650 fills up after a few rounds.

    sc = (ScaffoldState(client_model, [len(p) for p in parts],
                        str(scfg.get("scaffold_option", "II")).upper())
          if scaffold else None)

    test_ds = cpu_dataset(x_test, y_test, 256, seed, shuffle=False)
    ecfg_f1 = bool((config.get("evaluation", {}) or {}).get("macro_f1", False))
    y_true_test = y_test.argmax(1) if ecfg_f1 else None

    rounds_log = []
    t0 = time.time()
    loss, acc = global_model.evaluate(test_ds, verbose=0)
    if verbose:
        print(f"  [khởi tạo] loss={loss:.4f}  accuracy={acc:.4f}", flush=True)

    for rnd in range(1, total_rounds + 1):
        tr = time.time()
        epochs = local_epochs_for_round(rnd, tcfg)
        lr = lr_for_round(rnd, tcfg, total_rounds)
        bs = tcfg.get("batch_size", 64)

        if per_round >= num_clients:
            selected = list(range(num_clients))
        else:
            selected = sorted(sel_rng.choice(num_clients, size=per_round,
                                             replace=False).tolist())

        new_weights, counts = [], []
        for cid in selected:
            xc, yc = client_data[cid]
            # seed_per_round=False reproduces the seeding of fl_core exactly:
            # its client_fn receives seed + 1000*cid, WITHOUT the round number, so in every
            # round a client repeats exactly the same shuffling order and dropout masks.
            rnd_term = rnd if sim_cfg.get("seed_per_round", True) else 0
            set_global_seed(seed + 1000 * cid + rnd_term)
            client_model.set_weights(weights)
            reset_optimizer_state(client_model.optimizer)
            client_model.optimizer.learning_rate.assign(float(lr))
            ds = make_train_dataset(xc, yc, bs, seed + cid, acfg)
            if ds is None:
                ds = cpu_dataset(xc, yc, bs, seed + 1000 * cid + rnd_term)

            if scaffold:
                sc.train_client(client_model, cid, ds, epochs, weights,
                                tcfg.get("verbose", 0))
            elif mu > 0:
                train_local_fedprox(client_model, ds, epochs, mu,
                                    tcfg.get("verbose", 0))
            else:
                client_model.fit(ds, epochs=epochs, verbose=tcfg.get("verbose", 0))
            new_weights.append(client_model.get_weights())
            counts.append(len(xc))

        agg = fedavg(new_weights, counts)
        if server_momentum:
            # Momentum is applied ONLY to trainable variables. BatchNorm statistics
            # (moving_mean/variance) are mixed as in FedAvg: multiplying them by the
            # momentum factor makes the variance negative and the model collapses to chance level.
            if trainable_mask is None:
                trainable_mask = [bool(getattr(w, "trainable", True))
                                  for w in global_model.weights]
            u = [n - o for n, o in zip(agg, weights)]
            if momentum_buf is None:
                momentum_buf = u
            else:
                momentum_buf = [server_momentum * v + d
                                for v, d in zip(momentum_buf, u)]
            weights = [o + v if t else a_
                       for o, v, a_, t in zip(weights, momentum_buf, agg, trainable_mask)]
        else:
            weights = agg
        if scaffold:
            sc.finish_round()
        global_model.set_weights(weights)
        loss, acc = global_model.evaluate(test_ds, verbose=0)
        entry = {"round": rnd, "loss": float(loss), "accuracy": float(acc),
                 "sec": round(time.time() - tr, 2)}
        # macro-F1 (enabled by evaluation.macro_f1): every 10 rounds and in the last 50 rounds, to keep the extra cost small
        if ecfg_f1 and (rnd % 10 == 0 or rnd > total_rounds - 50):
            pred = global_model.predict(test_ds, verbose=0).argmax(1)
            entry["macro_f1"] = _macro_f1(y_true_test, pred, ncls)
        if per_round < num_clients:
            entry["clients"] = selected
        rounds_log.append(entry)
        if verbose:
            print(f"  [round {rnd:3d}] loss={loss:.4f}  accuracy={acc:.4f}  "
                  f"({time.time() - tr:.1f}s)", flush=True)

    out = {"seed": seed, "wall_time_sec": time.time() - t0,
           "data_fingerprint": fingerprint,
           "client_sizes": [len(p) for p in parts],
           "rounds": rounds_log, "config": config, "versions": _versions()}
    # Enabled by evaluation.save_predictions: store the test-image probabilities of the final model and per-client metrics
    # (per-sample predictions + per-client results). Test client ids are read from the c_test key in the npz.
    if (config.get("evaluation", {}) or {}).get("save_predictions", False):
        prob = global_model.predict(test_ds, verbose=0)
        yt = y_test.argmax(1); yp = prob.argmax(1)
        out["predictions"] = {"y_true": yt.tolist(), "y_prob": np.round(prob, 5).tolist()}
        if dcfg.get("npz_path"):
            z = np.load(dcfg["npz_path"])
            if "c_test" in z.files:
                ct = z["c_test"]
                out["predictions"]["client"] = ct.tolist()
                out["per_client_test"] = {
                    str(k): {"n": int((ct == k).sum()),
                             "accuracy": float((yp[ct == k] == yt[ct == k]).mean()),
                             "macro_f1": _macro_f1(yt[ct == k], yp[ct == k], ncls)}
                    for k in sorted(set(ct.tolist()))}
        out["final_test"] = {"accuracy": float((yp == yt).mean()), "macro_f1": _macro_f1(yt, yp, ncls)}
    return out


def _macro_f1(y_true, y_pred, ncls: int) -> float:
    """Macro-F1 over the classes present in y_true (absent classes are not counted)."""
    f1 = []
    for c in range(ncls):
        tp = int(((y_pred == c) & (y_true == c)).sum())
        fp = int(((y_pred == c) & (y_true != c)).sum())
        fn = int(((y_pred != c) & (y_true == c)).sum())
        if tp + fn == 0:
            continue
        f1.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f1))


_PROX_CACHE = {}


def train_local_fedprox(model, ds, epochs: int, mu: float, verbose: int = 0):
    """Local training with FedProx (Li et al. 2020, MLSys).

    Differs from FedAvg by one term: (mu/2)*||w - w_global||^2 is added to the loss.
    This term penalises a client model that moves far from the global model, which limits
    client drift when the data of the clients differ (non-IID).

    With mu = 0 it reduces exactly to FedAvg.

    The global weights must be loaded into the model BEFORE this function is called; the
    function records them as the anchor. Only trainable variables are anchored; BatchNorm
    running statistics are not part of the optimisation and are not penalised.

    The step function is compiled once per model and reused; the anchor and mu are
    variables reassigned at each call. Before 14/09 the function was redefined at each call,
    so TensorFlow retraced it for every client in every round and FedProx ran twice as slow as
    FedAvg with 100 clients. The results did not change (the regression test matched digit for digit).
    """
    import tensorflow as tf

    st = _PROX_CACHE.get(id(model))
    if st is None:
        tv = model.trainable_variables
        anchor = [tf.Variable(tf.zeros_like(v), trainable=False) for v in tv]
        mu_v = tf.Variable(0.0, trainable=False, dtype=tf.float32)
        loss_fn = tf.keras.losses.CategoricalCrossentropy()
        opt = model.optimizer

        @tf.function
        def step(x, y):
            with tf.GradientTape() as tape:
                loss = loss_fn(y, model(x, training=True))
                prox = tf.add_n([tf.reduce_sum(tf.square(v - a))
                                 for v, a in zip(tv, anchor)])
                total = loss + 0.5 * mu_v * prox
            grads = tape.gradient(total, tv)
            opt.apply_gradients(zip(grads, tv))
            return loss

        st = _PROX_CACHE[id(model)] = (anchor, mu_v, step)
    anchor, mu_v, step = st
    for a, v in zip(anchor, model.trainable_variables):
        a.assign(v)
    mu_v.assign(float(mu))

    for e in range(epochs):
        last = 0.0
        for x, y in ds:
            last = step(x, y)
        if verbose:
            print(f"      epoch {e+1}/{epochs} loss={float(last):.4f}", flush=True)


class ScaffoldState:
    """SCAFFOLD (Karimireddy et al. 2020, ICML): corrects client drift with
    control variates.

    Each client keeps c_i and the server keeps c. Each local step uses the corrected
    gradient g - c_i + c: it removes the client's "own" direction and adds the common one,
    so the client does not drift towards the minimum of its local data.

    c_i is updated in one of the two ways of the original paper (``strategy.scaffold_option``):

    - **II (default):** c_i+ = c_i - c + (x - y_i)/(K*lr). With plain SGD the right-hand side
      equals the mean RAW (uncorrected) gradient along the K local steps; here that mean is
      computed directly. It coincides with Option II under SGD, costs no extra pass, and is
      defined for any optimizer.
    - **I:** the mean gradient over all local data at x, which costs one extra
      forward/backward pass. Measured on this machine (13/09): it diverges at alpha = 0.1 with 3
      clients, with both Adam and SGD. c_i is taken at the starting point, when the local gradient
      is still large, while along the ~390 steps of each epoch the local gradient fades quickly;
      the fixed correction term therefore dominates and pushes the model away.

    c is the sample-weighted mean of all c_i, with the same weights as FedAvg's model
    averaging; with equal clients it coincides with the original formula
    c <- c + (|S|/N) * mean(delta c_i). A client never selected has c_i = 0.
    Applied only to trainable variables; BatchNorm statistics are still mixed as in FedAvg.

    Set the environment variable FL_SCAFFOLD_DEBUG=1 to print the norms |c - c_i| and |c_i+|.
    """

    def __init__(self, model, client_sizes, option: str = "II"):
        import tensorflow as tf
        if option not in ("I", "II"):
            raise ValueError(f"scaffold_option phải là I hoặc II, nhận {option!r}")
        self.option = option
        self.shapes = [tuple(v.shape) for v in model.trainable_variables]
        self.c = [np.zeros(s, np.float32) for s in self.shapes]
        self.ci = [None] * len(client_sizes)       # None means c_i = 0
        self.w = np.asarray(client_sizes, np.float64) / float(sum(client_sizes))
        self.pending = {}
        # Shared TF variables, reassigned for each client -> tf.function is not retraced.
        self.corr = [tf.Variable(tf.zeros(s), trainable=False) for s in self.shapes]
        self.acc = [tf.Variable(tf.zeros(s), trainable=False) for s in self.shapes]
        self._step = self._step_acc = self._grad = None

    def _build(self, model):
        import tensorflow as tf
        loss_fn = tf.keras.losses.CategoricalCrossentropy()
        opt = model.optimizer
        tv = model.trainable_variables
        corr, acc = self.corr, self.acc

        @tf.function
        def step(x, y):
            with tf.GradientTape() as tape:
                loss = loss_fn(y, model(x, training=True))
            grads = tape.gradient(loss, tv)
            opt.apply_gradients([(g + d, v) for g, d, v in zip(grads, corr, tv)])
            return loss

        @tf.function
        def step_acc(x, y):
            with tf.GradientTape() as tape:
                loss = loss_fn(y, model(x, training=True))
            grads = tape.gradient(loss, tv)
            for a, g in zip(acc, grads):
                a.assign_add(g)
            opt.apply_gradients([(g + d, v) for g, d, v in zip(grads, corr, tv)])
            return loss

        @tf.function
        def grad_acc(x, y):
            with tf.GradientTape() as tape:
                loss = loss_fn(y, model(x, training=True))
            grads = tape.gradient(loss, tv)
            n = tf.cast(tf.shape(x)[0], tf.float32)
            for a, g in zip(acc, grads):
                a.assign_add(g * n)
            return n

        self._step, self._step_acc, self._grad = step, step_acc, grad_acc

    def train_client(self, model, cid, ds, epochs, weights, verbose=0):
        import tensorflow as tf
        if self._step is None:
            self._build(model)
        ci = (self.ci[cid] if self.ci[cid] is not None
              else [np.zeros(s, np.float32) for s in self.shapes])
        for a in self.acc:
            a.assign(tf.zeros_like(a))

        if self.option == "I":
            # Mean gradient of the local data at x. This pass runs BatchNorm
            # in training mode, which shifts the moving mean/var; x is reloaded afterwards.
            n = 0.0
            for x, y in ds:
                n += float(self._grad(x, y))
            ci_new = [a.numpy() / n for a in self.acc]
            model.set_weights(weights)

        # Local training with the correction c - c_i, using the OLD c_i as in the original algorithm.
        for d, cv, cc in zip(self.corr, self.c, ci):
            d.assign(cv - cc)
        if os.environ.get("FL_SCAFFOLD_ZERO"):
            # Diagnostic (01/12/2026): drop the correction c - c_i; the hand-written loop must then reproduce FedAvg.
            for d in self.corr:
                d.assign(tf.zeros_like(d))
        step = self._step if self.option == "I" else self._step_acc
        k = 0
        for e in range(epochs):
            last = 0.0
            for x, y in ds:
                last = step(x, y)
                k += 1
            if verbose:
                print(f"      epoch {e+1}/{epochs} loss={float(last):.4f}", flush=True)

        if self.option == "II":
            ci_new = [a.numpy() / k for a in self.acc]
        if os.environ.get("FL_SCAFFOLD_DEBUG"):
            nrm = lambda vs: float(np.sqrt(sum(float(np.sum(np.square(v))) for v in vs)))
            print(f"      scaffold client {cid}: |c - c_i| = "
                  f"{nrm([cv - cc for cv, cc in zip(self.c, ci)]):.4f}  "
                  f"|c_i+| = {nrm(ci_new):.4f}  K = {k}", flush=True)

        self.pending[cid] = [a - b for a, b in zip(ci_new, ci)]
        self.ci[cid] = ci_new

    def finish_round(self):
        """c <- c + sum_{i in S} (n_i/n) * (c_i+ - c_i): keeps c equal to the
        weighted mean of all c_i, including the clients not selected in this round."""
        for cid, dci in self.pending.items():
            for c, d in zip(self.c, dci):
                c += (self.w[cid] * d).astype(np.float32)
        self.pending = {}
