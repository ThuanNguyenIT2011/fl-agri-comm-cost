"""DeepWeeds (Olsen et al., Sci. Rep. 2019): weed images taken in the field in Queensland, 9 classes (8 species + Negative).

Field dataset of the study, 28/11/2026. The design was written down before the runs.

Natural clients = camera units (file-name suffix, 0..3). Each unit visited its own sites at its own times, so the
species distributions really differ and are not a simulated partition. Unit 4 has only 27 images: dropped, noted in the report.

Leakage control: consecutive images from the same unit within the same minute usually show the same plant, so images
are grouped by (unit, YYYYMMDD-HHMM) and split into train/val/test by GROUP, within each (client, class): test ~20%, val ~10%.

    python prep_deepweeds.py --zip <datasets>/deepweeds/images.zip --labels <datasets>/deepweeds/labels.csv --size 64

Output: data/deepweeds64_val.npz, data/deepweeds64_test.npz (identical x_train; x_test is validation or
test), deepweeds64_clients_train.npy, deepweeds64_manifest.csv, deepweeds64_report.txt.
"""
import argparse
import csv
import hashlib
import io
import zipfile
from collections import Counter, defaultdict

import numpy as np
from PIL import Image

CLIENTS = ["0", "1", "2", "3"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--size", type=int, default=64)
    ap.add_argument("--seed", type=int, default=43)
    ap.add_argument("--out", default="data")
    a = ap.parse_args()
    S = a.size
    tag = f"deepweeds{S}"

    rows = list(csv.DictReader(open(a.labels, encoding="utf-8")))
    species = {int(r["Label"]): r["Species"] for r in rows}
    dropped = [r for r in rows if r["Filename"][16] not in CLIENTS]
    rows = [r for r in rows if r["Filename"][16] in CLIENTS]

    # leakage-control groups
    groups = defaultdict(list)
    for r in rows:
        fn = r["Filename"]
        groups[(fn[16], fn[:13])].append(r)          # (unit, YYYYMMDD-HHMM)

    rng = np.random.default_rng(a.seed)
    split = {}
    for cid in CLIENTS:
        for lab in sorted(species):
            gs = [g for g, rs in groups.items() if g[0] == cid and int(rs[0]["Label"]) == lab]
            # a group may mix classes: the group is assigned to the class of its first image, and all its images go to the same split
            if not gs:
                continue
            gs = [gs[i] for i in rng.permutation(len(gs))]
            n = sum(len(groups[g]) for g in gs)
            acc = 0
            for g in gs:
                if acc < 0.2 * n:
                    split[g] = "test"
                elif acc < 0.3 * n:
                    split[g] = "val"
                else:
                    split[g] = "train"
                acc += len(groups[g])
    # a group whose first image is of this class but which contains other classes is still assigned above, because the key follows the first image
    for g in groups:
        split.setdefault(g, "train")

    zf = zipfile.ZipFile(a.zip)
    names = {n.split("/")[-1]: n for n in zf.namelist() if n.lower().endswith(".jpg")}

    data = {"train": ([], [], []), "val": ([], [], []), "test": ([], [], [])}
    man = []
    for r in sorted(rows, key=lambda r: r["Filename"]):
        fn = r["Filename"]
        g = (fn[16], fn[:13])
        sp = split[g]
        im = Image.open(io.BytesIO(zf.read(names[fn]))).convert("RGB").resize((S, S), Image.BILINEAR)
        X, Y, C = data[sp]
        X.append(np.asarray(im, dtype=np.uint8)); Y.append(int(r["Label"])); C.append(int(fn[16]))
        man.append((fn, r["Label"], r["Species"], fn[16], fn[:13], sp))

    arr = {k: (np.stack(v[0]), np.array(v[1], np.int64), np.array(v[2], np.int64)) for k, v in data.items()}
    xtr, ytr, ctr = arr["train"]
    for name, key in [("val", "val"), ("test", "test")]:
        xe, ye, ce = arr[key]
        np.savez(fr"{a.out}\{tag}_{name}.npz", x_train=xtr, y_train=ytr, x_test=xe, y_test=ye,
                 c_train=ctr, c_test=ce)
    np.save(fr"{a.out}\{tag}_clients_train.npy", ctr)
    with open(fr"{a.out}\{tag}_manifest.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["filename", "label", "species", "client", "group", "split"]); w.writerows(man)

    # report
    L = [f"DeepWeeds {S}x{S}, seed chia {a.seed}", f"bỏ {len(dropped)} ảnh của thiết bị ngoài {CLIENTS}"]
    for sp in ["train", "val", "test"]:
        L.append(f"{sp}: {len(arr[sp][1])} ảnh")
    gsplit = defaultdict(set)
    for g, s in split.items():
        gsplit[g].add(s)
    L.append(f"nhóm nằm ở >1 tập: {sum(len(v) > 1 for v in gsplit.values())} (phải bằng 0)")
    L.append("ảnh train theo client x lớp:")
    L.append("client\t" + "\t".join(species[k][:8] for k in sorted(species)) + "\ttổng")
    for cid in CLIENTS:
        m = ctr == int(cid)
        cnt = Counter(ytr[m].tolist())
        L.append(cid + "\t" + "\t".join(str(cnt.get(k, 0)) for k in sorted(species)) + f"\t{m.sum()}")
    L.append("ảnh test theo client: " + str(Counter(arr['test'][2].tolist())))
    L.append("md5 x_train " + hashlib.md5(xtr.tobytes()).hexdigest())
    open(fr"{a.out}\{tag}_report.txt", "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
