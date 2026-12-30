"""Preprocess PlantVillage into one .npz file in the CIFAR-10 format (image-level split).

Source: spMohanty/PlantVillage-Dataset, folder raw/color (54,305 images, 38 classes,
14 crops). The script reads the unpacked folder and does not download anything.

Output `plantvillage_32.npz`: x_train / x_test uint8 of shape (N, 32, 32, 3),
y_train / y_test uint8 of shape (N, 1), with class_names. Stratified 80/20 train/test
split per class with a fixed seed, so every run gives the same sets.

Run:
  python data_prep/prep_plantvillage.py ^
      --src <datasets>/PlantVillage-Dataset-master/raw/color --out data/plantvillage_32.npz
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np
from PIL import Image

SIZE = 32
TEST_FRACTION = 0.2
SPLIT_SEED = 43          # same convention as the partition seed of CIFAR-10


def build(src: Path, out: Path, size: int = SIZE):
    classes = sorted([d.name for d in src.iterdir() if d.is_dir()])
    if not classes:
        raise SystemExit(f"Không thấy thư mục lớp nào trong {src}")
    print(f"{len(classes)} classes in {src}", flush=True)

    rng = np.random.default_rng(SPLIT_SEED)
    xs_tr, ys_tr, xs_te, ys_te = [], [], [], []

    for ci, cname in enumerate(classes):
        files = sorted(p for p in (src / cname).iterdir()
                       if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
        arr = np.zeros((len(files), size, size, 3), dtype=np.uint8)
        for i, f in enumerate(files):
            with Image.open(f) as im:
                arr[i] = np.asarray(im.convert("RGB").resize((size, size), Image.BILINEAR))
        idx = rng.permutation(len(files))
        n_te = int(round(len(files) * TEST_FRACTION))
        te, tr = idx[:n_te], idx[n_te:]
        xs_te.append(arr[te]); ys_te.append(np.full((len(te), 1), ci, dtype=np.uint8))
        xs_tr.append(arr[tr]); ys_tr.append(np.full((len(tr), 1), ci, dtype=np.uint8))
        print(f"  [{ci:2d}] {cname:55s} {len(files):5d} images -> train {len(tr):5d} / test {len(te):5d}",
              flush=True)

    x_train = np.concatenate(xs_tr); y_train = np.concatenate(ys_tr)
    x_test = np.concatenate(xs_te); y_test = np.concatenate(ys_te)

    # shuffle once so the order does not follow the classes; the client partition is done later
    p_tr = rng.permutation(len(x_train)); p_te = rng.permutation(len(x_test))
    x_train, y_train = x_train[p_tr], y_train[p_tr]
    x_test, y_test = x_test[p_te], y_test[p_te]

    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, x_train=x_train, y_train=y_train,
                        x_test=x_test, y_test=y_test,
                        class_names=np.array(classes))
    md5 = hashlib.md5(out.read_bytes()).hexdigest()
    print(f"\nwrote {out}")
    print(f"  train {x_train.shape}  test {x_test.shape}  classes {len(classes)}")
    print(f"  md5 {md5}")
    print(f"  x_train md5 {hashlib.md5(np.ascontiguousarray(x_train)).hexdigest()}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="thư mục raw/color đã giải nén")
    ap.add_argument("--out", required=True)
    ap.add_argument("--size", type=int, default=SIZE)
    a = ap.parse_args()
    build(Path(a.src), Path(a.out), a.size)
