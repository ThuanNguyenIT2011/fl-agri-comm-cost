"""DeepWeeds figure: (a) one training image per class, (b) training-image counts per participant (camera) x class, in the style of
fig_pv_partition (YlGn, log scale). Images taken from <datasets>/deepweeds/images.zip (01/12/2026), stored in dw_samples/."""
import csv, glob
from collections import Counter
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from PIL import Image

plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "font.family": "serif",
                     "font.serif": ["Times New Roman", "DejaVu Serif"], "font.size": 7})
H = Path(__file__).resolve().parent; D = H / "dw_samples"
man = list(csv.DictReader(open(D / "deepweeds64_manifest.csv", encoding="utf-8")))
tr = [r for r in man if r["split"] == "train"]
cnt = Counter((r["client"], r["label"]) for r in tr); tot = Counter(r["client"] for r in tr)
species = {r["label"]: r["species"] for r in man}; labels = sorted(species, key=int)
M = np.array([[cnt.get((c, l), 0) for l in labels] for c in "0123"])

fig = plt.figure(figsize=(7.2, 2.35))
gs = fig.add_gridspec(2, 9, height_ratios=[0.78, 1.0], hspace=0.12, wspace=0.04)
for j, l in enumerate(labels):
    c = max("0123", key=lambda c: cnt.get((c, l), 0))      # image from the participant with the most images of this class
    ax = fig.add_subplot(gs[0, j]); ax.set_xticks([]); ax.set_yticks([])
    ax.imshow(Image.open(glob.glob(str(D / f"c{c}_l{l}_*.jpg"))[0]).convert("RGB").resize((160, 160)))
    ax.set_title(species[l], fontsize=6.5, pad=2)
    for s_ in ax.spines.values(): s_.set_linewidth(0.4)
ax = fig.add_subplot(gs[1, :])
im = ax.imshow(np.where(M > 0, M, np.nan), aspect="auto", cmap="YlGn", norm=LogNorm(vmin=1, vmax=M.max()))
ax.set_facecolor("white")
for i in range(4):
    for j in range(9):
        v = M[i, j]; ax.text(j, i, f"{v:,}".replace(",", "\u2009"), ha="center", va="center", fontsize=6.5,
                             color="white" if v > 1000 else "black")
ax.set_xticks(range(9)); ax.set_xticklabels([species[l] for l in labels], fontsize=6.5)
ax.set_yticks(range(4)); ax.set_yticklabels([f"Participant {i + 1} ({tot[c]:,})".replace(",", "\u2009") for i, c in enumerate("0123")], fontsize=6.5)
ax.tick_params(length=0)
cb = fig.colorbar(im, ax=ax, fraction=0.02, pad=0.01); cb.set_label("Training images (log)", fontsize=6.5); cb.ax.tick_params(labelsize=6)
fig.savefig(H / "figs/fig_dw_samples.pdf", bbox_inches="tight", dpi=300); plt.close(fig)
print(M)
