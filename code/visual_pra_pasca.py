"""Contoh citra sebelum dan sesudah pemrosesan."""
import os, sys, json
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
P1 = os.path.join(HERE, "input", "part1-data-duplikat-split-pustaka")
sys.path[:0] = [HERE, P1]
import usg_torch as T, usg_plus as X

OUT = os.path.join(HERE, "output", "visual"); os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.size": 11})
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def com(v, nd=2): return f"{v:.{nd}f}".replace(".", ",")


# 1. pra-pemrosesan
b = np.load(os.path.join(P1, "data", "busi_256.npz"))
idx = [3, 120, 455]
imgs, masks = b["imgs"][idx], b["masks"][idx]
cl = X.clahe_batch(imgs)
torch.manual_seed(3)
xs = torch.from_numpy(imgs).permute(0, 3, 1, 2).float().div(255); ys = torch.from_numpy(masks).unsqueeze(1).float()
aug = [X.augment_plus(xs, ys) for _ in range(2)]
fig, ax = plt.subplots(len(idx), 4, figsize=(7.65, 5.85))
for r in range(len(idx)):
    panels = [(imgs[r], masks[r]), (cl[r], masks[r])] + [(a[0][r].permute(1, 2, 0).clamp(0, 1).numpy(), a[1][r, 0].numpy()) for a in aug]
    for c, (im, mk) in enumerate(panels):
        ax[r, c].imshow(im); ax[r, c].contour(mk, [0.5], colors="r", linewidths=0.8); ax[r, c].axis("off")
for c, t in enumerate(["Asli", "CLAHE (P6b)", "Augmentasi P6a #1", "Augmentasi P6a #2"]):
    ax[0, c].set_title(t, fontsize=11)
plt.subplots_adjust(wspace=0.03, hspace=0.03, left=0.01, right=0.99, top=0.95, bottom=0.01)
plt.savefig(os.path.join(OUT, "fig_slide_pra.png"), dpi=200); plt.close()
print("pra selesai")

# 2. pasca-pemrosesan
bb = np.load(os.path.join(P1, "data", "busbra_256.npz"))
IMB, MKB = bb["imgs"], bb["masks"].astype(np.uint8)
net = T.build_model("unext")
net.load_state_dict(torch.load(os.path.join(HERE, "input", "part3-skenario-b-protokol-bersih", "B", "ckpt", "B_unext_s41_best.pt"),
                               map_location="cpu"))
net.to(dev).eval()
p0, p1 = X.predict_prob(net, IMB, dev, amp=(dev.type == "cuda"))
before = X.binarize(p0, 0.5, None)
after = X.binarize(p1, 0.5, "mass")
mb, ma = X.metrics_fast(before, MKB), X.metrics_fast(after, MKB)
summ = dict(model="UNeXt B seed 41", n=len(IMB), dice_before=100 * mb.dice.mean(), dice_after=100 * ma.dice.mean(),
            hd_before=mb.hd95.mean(), hd_after=ma.hd95.mean(),
            fail_before=100 * (mb.dice < 0.1).mean(), fail_after=100 * (ma.dice < 0.1).mean())
json.dump(summ, open(os.path.join(OUT, "pasca_ringkas.json"), "w"), indent=1)
print(summ)

from scipy import ndimage as ndi
ncomp = np.array([ndi.label(m)[1] for m in before])
good = np.where((ncomp >= 3) & (ma.dice.values >= mb.dice.values) & (ma.dice.values > 0.6))[0]
good = good[np.argsort(-(mb.hd95.values[good] - ma.hd95.values[good]))]
sel = list(good[:3])
bad = np.where((mb.dice.values > 0.4) & (ma.dice.values < 0.1))[0]
if len(bad): sel.append(int(bad[np.argmax(mb.dice.values[bad])]))


def overlay(im, p, g):
    o = im.astype(float) / 255 * 0.75
    p, g = p.astype(bool), g.astype(bool)
    o[p & g] = [0.1, 0.8, 0.2]; o[p & ~g] = [0.95, 0.15, 0.1]; o[~p & g] = [0.15, 0.45, 1.0]
    return o


fig, ax = plt.subplots(len(sel), 3, figsize=(4.6, 1.55 * len(sel) + 0.35))
for r, i in enumerate(sel):
    ax[r, 0].imshow(IMB[i]); ax[r, 0].contour(MKB[i], [0.5], colors="#00e000", linewidths=0.8)
    for c, (pred, m) in enumerate(((before, mb), (after, ma)), 1):
        ax[r, c].imshow(overlay(IMB[i], pred[i], MKB[i]))
        ax[r, c].text(4, 18, f"Dice {com(m.dice.values[i])}", color="w", fontsize=8.5, weight="bold")
        ax[r, c].text(4, 248, f"HD95 {m.hd95.values[i]:.0f} px", color="w", fontsize=8.5, weight="bold")
    for a in ax[r]: a.axis("off")
for c, t in enumerate(["Citra + GT", "Sebelum:\nambang 0,5", "Sesudah:\nTTA + pasca-proses"]):
    ax[0, c].set_title(t, fontsize=9.5)
plt.subplots_adjust(wspace=0.03, hspace=0.04, left=0.01, right=0.99, top=0.9, bottom=0.01)
plt.savefig(os.path.join(OUT, "fig_slide_pasca.png"), dpi=220); plt.close()
json.dump(dict(cases=[str(bb["names"][i]) for i in sel], failure_last=bool(len(bad))), open(os.path.join(OUT, "pasca_kasus.json"), "w"), indent=1)
print("pasca selesai:", [str(bb["names"][i]) for i in sel])
