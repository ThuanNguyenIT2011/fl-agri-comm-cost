"""Load and partition CIFAR-10 from a local cifar-10-python.tar.gz file.

No network download and no Keras cache. The md5 is checked so that an incomplete
or corrupted download is detected at the start instead of silently producing wrong results.
"""
from __future__ import annotations

import hashlib
import pickle
import tarfile
from pathlib import Path

import numpy as np

CIFAR10_TAR_MD5 = "c58f30108f718f92721af3b95e74349a"
CLASS_NAMES = ["airplane", "automobile", "bird", "cat", "deer",
               "dog", "frog", "horse", "ship", "truck"]


def file_md5(path: str | Path, chunk_size: int = 1 << 20) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk_size), b""):
            h.update(block)
    return h.hexdigest()


def array_md5(a: np.ndarray) -> str:
    return hashlib.md5(np.ascontiguousarray(a)).hexdigest()


def load_cifar10(tar_path: str | Path, verify_md5: bool = True,
                 expected_md5: str = CIFAR10_TAR_MD5):
    """Return (x_train, y_train), (x_test, y_test) as uint8, not normalised."""
    tar_path = Path(tar_path)
    if not tar_path.exists():
        raise FileNotFoundError(
            f"Không tìm thấy {tar_path}. Tải tại "
            "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz"
        )

    if verify_md5:
        actual = file_md5(tar_path)
        if actual != expected_md5:
            raise ValueError(
                f"md5 của {tar_path.name} là {actual}, không khớp {expected_md5}. "
                "File hỏng hoặc tải thiếu — tải lại trước khi chạy thực nghiệm."
            )

    with tarfile.open(tar_path, "r:gz") as tar:
        train_x, train_y = [], []
        for i in range(1, 6):
            d = pickle.load(tar.extractfile(f"cifar-10-batches-py/data_batch_{i}"),
                            encoding="bytes")
            train_x.append(d[b"data"])
            train_y.extend(d[b"labels"])
        d = pickle.load(tar.extractfile("cifar-10-batches-py/test_batch"),
                        encoding="bytes")
        test_x, test_y = d[b"data"], d[b"labels"]

    x_train = np.concatenate(train_x).reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
    y_train = np.array(train_y, dtype=np.uint8).reshape(-1, 1)
    x_test = np.asarray(test_x).reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
    y_test = np.array(test_y, dtype=np.uint8).reshape(-1, 1)
    return (x_train, y_train), (x_test, y_test)


def load_npz(npz_path: str | Path, verify_md5: bool = True,
             expected_md5: str | None = None):
    """Load a preprocessed dataset (PlantVillage, DeepWeeds) in the CIFAR-10 format.

    The npz file must contain x_train, y_train, x_test, y_test; images uint8 in NHWC,
    labels uint8 of shape (N, 1).
    """
    npz_path = Path(npz_path)
    if not npz_path.exists():
        raise FileNotFoundError(f"Không tìm thấy {npz_path}. Chạy prep_plantvillage.py trước.")
    if verify_md5 and expected_md5:
        actual = file_md5(npz_path)
        if actual != expected_md5:
            raise ValueError(
                f"md5 của {npz_path.name} là {actual}, không khớp {expected_md5}."
            )
    d = np.load(npz_path)
    need = ("x_train", "y_train", "x_test", "y_test")
    missing = [k for k in need if k not in d]
    if missing:
        raise ValueError(f"{npz_path.name} thiếu mảng: {missing}")
    return (d["x_train"], d["y_train"]), (d["x_test"], d["y_test"])


def load_dataset(dcfg: dict):
    """Choose the loader from the configuration: npz_path (preprocessed) or tar_path (CIFAR-10)."""
    if dcfg.get("npz_path"):
        return load_npz(dcfg["npz_path"], dcfg.get("verify_md5", True),
                        dcfg.get("expected_md5"))
    return load_cifar10(dcfg["tar_path"], dcfg.get("verify_md5", True),
                        dcfg.get("expected_md5", CIFAR10_TAR_MD5))


def preprocess(x: np.ndarray, y: np.ndarray, num_classes: int = 10):
    """Scale to [0, 1] and one-hot encode the labels.

    Guarded against dividing by 255 twice, a classic error when a notebook cell
    is rerun, which lowers accuracy sharply without raising any error.
    """
    if x.dtype != np.uint8:
        raise ValueError(
            f"preprocess() cần mảng uint8 trong [0, 255], nhận {x.dtype} "
            f"với dải [{x.min()}, {x.max()}]. Có vẻ dữ liệu đã được chuẩn hoá rồi."
        )
    x = x.astype("float32") / 255.0
    y = np.eye(num_classes, dtype="float32")[y.reshape(-1)]
    return x, y


def channel_stats(x_float: np.ndarray):
    """Per-channel mean and standard deviation, computed on the training set."""
    return (x_float.mean(axis=(0, 1, 2)), x_float.std(axis=(0, 1, 2)))


def apply_channel_norm(x: np.ndarray, stats) -> np.ndarray:
    """Standardise each channel to mean 0 and standard deviation 1.

    Used instead of dividing by 255. The statistics are always taken from the
    training set and applied to the test set as well, so no test information leaks.
    """
    mean, std = stats
    return ((x - mean) / (std + 1e-7)).astype("float32")


# ------------------------------------------------------------------ partitioning
def partition_iid(n: int, num_clients: int, rng: np.random.Generator):
    idx = rng.permutation(n)
    return [np.sort(part) for part in np.array_split(idx, num_clients)]


def partition_quantity_skew(n: int, num_clients: int, proportions,
                            rng: np.random.Generator):
    """Quantity skew: each client holds a different share of the data."""
    proportions = np.asarray(proportions, dtype=float)
    if len(proportions) != num_clients:
        raise ValueError("len(proportions) phải bằng num_clients")
    if not np.isclose(proportions.sum(), 1.0):
        raise ValueError(f"Tổng proportions phải bằng 1.0, đang là {proportions.sum()}")

    idx = rng.permutation(n)
    cuts = np.cumsum((proportions * n).astype(int))[:-1]
    return [np.sort(part) for part in np.split(idx, cuts)]


def partition_dirichlet(labels: np.ndarray, num_clients: int, alpha: float,
                        rng: np.random.Generator, min_size: int = 10):
    """Label skew (Hsu et al. 2019): the class distributions of the clients differ.

    small alpha -> strong skew (alpha=0.1 gives each client only a few classes),
    large alpha -> close to IID.
    """
    labels = labels.reshape(-1)
    for _ in range(100):
        parts = [[] for _ in range(num_clients)]
        for c in np.unique(labels):
            idx_c = np.where(labels == c)[0]
            rng.shuffle(idx_c)
            p = rng.dirichlet(np.repeat(alpha, num_clients))
            cuts = (np.cumsum(p) * len(idx_c)).astype(int)[:-1]
            for i, chunk in enumerate(np.split(idx_c, cuts)):
                parts[i].extend(chunk.tolist())
        if min(len(p) for p in parts) >= min_size:
            return [np.sort(np.array(p)) for p in parts]
    raise RuntimeError(f"Không chia được với alpha={alpha}: có client rỗng. Tăng alpha.")


def build_partitions(y_train: np.ndarray, cfg: dict, num_clients: int, seed: int):
    """Return the list of sample indices of each client, following the partition configuration."""
    scheme = cfg.get("scheme", "iid").lower()
    rng = np.random.default_rng(cfg.get("seed", seed))
    n = len(y_train)

    if scheme == "iid":
        return partition_iid(n, num_clients, rng)
    if scheme == "quantity_skew":
        return partition_quantity_skew(n, num_clients, cfg["proportions"], rng)
    if scheme == "dirichlet":
        labels = y_train.argmax(1) if y_train.ndim > 1 and y_train.shape[1] > 1 else y_train
        return partition_dirichlet(labels, num_clients, cfg.get("alpha", 0.5), rng)
    if scheme == "precomputed":
        # Natural clients given in advance (e.g. DeepWeeds: camera unit). The .npy file holds the client id of each training image.
        cid = np.load(cfg["client_file"])
        if len(cid) != n:
            raise ValueError(f"client_file có {len(cid)} dòng, train có {n} ảnh")
        if cfg.get("merge_all", False):          # centralised reference: all images in one client
            return [np.arange(n)]
        ids = sorted(set(cid.tolist()))
        if len(ids) != num_clients:
            raise ValueError(f"client_file có {len(ids)} client, cấu hình num_clients={num_clients}")
        return [np.where(cid == k)[0] for k in ids]
    raise ValueError(f"scheme không hợp lệ: {scheme!r} "
                     "(chọn iid | quantity_skew | dirichlet | precomputed)")


def describe_partitions(partitions, y_train: np.ndarray) -> str:
    labels = y_train.argmax(1) if y_train.ndim > 1 and y_train.shape[1] > 1 else y_train.reshape(-1)
    lines = []
    for i, idx in enumerate(partitions):
        dist = np.bincount(labels[idx], minlength=10)
        lines.append(f"  client {i}: {len(idx):6d} mẫu  phân bố lớp={dist}")
    return "\n".join(lines)
