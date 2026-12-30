"""PlantVillage split BY LEAF into train/validation/test 70/10/20 (11/10/2026).

Fixes prep_plantvillage.py (split by image: 8,194 of 8,228 test images had their leaf in the training set).

- Group = leaf id in leaf_grouping/leaf-map.json (key: the part of the file name after "___", lower case;
  value "<class>:::<leaf id>"). An image without a leaf id forms a group of one.
- Within each class, shuffle the groups (seed 43) and assign them in turn to test, validation and train until
  about 20% and 10% of the class's IMAGES are reached; the rest is train. All images of a leaf are in the same split.
- Near-duplicate check for images without a leaf id: for each test/validation image, the mean L1 distance
  (0-255 scale, 32x32 images) to the nearest training image of the same class. Reported only; no image is removed.

Output (same format as prep_plantvillage.py, 32x32 uint8 images):
  plantvillage_leaf_val.npz   x_train/y_train = train, x_test/y_test = VALIDATION  (learning-rate selection)
  plantvillage_leaf_test.npz  x_train/y_train = train, x_test/y_test = TEST        (reported results)
  plantvillage_leaf_manifest.csv  file, class, leaf id, split
  plantvillage_leaf_report.txt    image counts, leaf counts, cross-check, near-duplicate check

Run:
  python data_prep/prep_plantvillage_leaf.py ^
      --src <datasets>/PlantVillage-Dataset-master --out data
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

SIZE = 32
FRAC_TEST, FRAC_VAL = 0.2, 0.1
SPLIT_SEED = 43


def build(root: Path, out: Path):
    src = root / "raw" / "color"
    lm = json.load(open(root / "leaf_grouping" / "leaf-map.json", encoding="utf-8"))
    classes = sorted(d.name for d in src.iterdir() if d.is_dir())
    rng = np.random.default_rng(SPLIT_SEED)
    X = {"train": [], "val": [], "test": []}
    Y = {"train": [], "val": [], "test": []}
    manifest, report = [], []
    nd_rows = []
    for ci, c in enumerate(classes):
        files = sorted(p for p in (src / c).iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
        groups = {}
        for f in files:
            key = f.stem.split("___", 1)[-1].lower()
            v = lm.get(key)
            gid = None
            if v:
                v = [x for x in v if x.split(":::")[0] == c] or v
                gid = v[0]
            groups.setdefault(gid if gid else f"__single__{f.name}", []).append(f)
        gkeys = sorted(groups)
        order = [gkeys[i] for i in rng.permutation(len(gkeys))]
        n = len(files)
        want = {"test": FRAC_TEST * n, "val": FRAC_VAL * n}
        got = {"test": 0, "val": 0, "train": 0}
        assign = {}
        for g in order:
            k = len(groups[g])
            if got["test"] + k / 2 <= want["test"]:
                s = "test"
            elif got["val"] + k / 2 <= want["val"]:
                s = "val"
            else:
                s = "train"
            assign[g] = s
            got[s] += k
        arrs = {"train": [], "val": [], "test": []}
        for g in gkeys:
            s = assign[g]
            for f in groups[g]:
                with Image.open(f) as im:
                    arrs[s].append(np.asarray(im.convert("RGB").resize((SIZE, SIZE), Image.BILINEAR)))
                manifest.append((f"{c}/{f.name}", c, "" if g.startswith("__single__") else g, s))
        for s in arrs:
            if arrs[s]:
                X[s].append(np.stack(arrs[s]))
                Y[s].append(np.full((len(arrs[s]), 1), ci, dtype=np.uint8))
        n_leaf = sum(1 for g in gkeys if not g.startswith("__single__"))
        n_single = len(gkeys) - n_leaf
        report.append(f"[{ci:2d}] {c:55s} anh {n:5d} la {n_leaf:4d} anh_khong_ma {n_single:5d} "
                      f"train {got['train']:5d} val {got['val']:4d} test {got['test']:4d}")
        # near-duplicate check for classes with images without a leaf id
        if n_single and arrs["train"]:
            tr = np.stack(arrs["train"]).reshape(len(arrs["train"]), -1).astype(np.int16)
            for s in ("val", "test"):
                if not arrs[s]:
                    continue
                q = np.stack(arrs[s]).reshape(len(arrs[s]), -1).astype(np.int16)
                dmin = np.array([np.abs(tr - qi).mean(1).min() for qi in q])
                nd_rows.append((c, s, len(q), int((dmin < 2).sum()), int((dmin < 5).sum()), float(np.median(dmin))))
        print(report[-1], flush=True)

    out.mkdir(parents=True, exist_ok=True)
    cat = {s: (np.concatenate(X[s]), np.concatenate(Y[s])) for s in X}
    for s in cat:   # shuffle the order once, fixed
        p = rng.permutation(len(cat[s][0]))
        cat[s] = (cat[s][0][p], cat[s][1][p])
    for tag, held in (("val", "val"), ("test", "test")):
        f = out / f"plantvillage_leaf_{tag}.npz"
        np.savez_compressed(f, x_train=cat["train"][0], y_train=cat["train"][1],
                            x_test=cat[held][0], y_test=cat[held][1], class_names=np.array(classes))
        report.append(f"wrote {f.name} md5 {hashlib.md5(f.read_bytes()).hexdigest()} "
                      f"x_train md5 {hashlib.md5(np.ascontiguousarray(cat['train'][0])).hexdigest()}")
    with open(out / "plantvillage_leaf_manifest.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["file", "class", "leaf_id", "split"])
        w.writerows(manifest)
    # cross-check: no leaf appears in two splits
    seen = {}
    clash = 0
    for _, c, g, s in manifest:
        if g:
            if seen.setdefault((c, g), s) != s:
                clash += 1
    report.append(f"tong: train {len(cat['train'][0])} val {len(cat['val'][0])} test {len(cat['test'][0])} | "
                  f"anh co la nam o 2 tap: {clash}")
    report.append("kiem trung gan dung (lop co anh khong ma la): lop, tap, so anh, L1<2, L1<5, trung vi L1")
    for r in nd_rows:
        report.append(f"  {r[0]:55s} {r[1]:4s} {r[2]:5d} {r[3]:5d} {r[4]:5d} {r[5]:7.2f}")
    (out / "plantvillage_leaf_report.txt").write_text("\n".join(report) + "\n", encoding="utf-8")
    print("\n".join(report[-(len(nd_rows) + 4):]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="thư mục PlantVillage-Dataset-master")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    build(Path(a.src), Path(a.out))
