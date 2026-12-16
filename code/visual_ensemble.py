"""Contoh perhitungan ensemble."""
import os, sys, json
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
P1 = os.path.join(HERE, "input", "part1-data-duplikat-split-pustaka")
sys.path[:0] = [HERE, P1]
import usg_torch as T, usg_plus as X

VIS = os.path.join(HERE, "output", "visual")
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
NAVY, TEAL, GREY = "#0B2E59", "#0E6E8C", "#555555"
SEEDS = (41, 1029, 3407)
W, H = 12.4, 5.0


def com(v, nd=2): return f"{v:.{nd}f}".replace(".", ",").replace("-", "−")


bb = np.load(os.path.join(P1, "data", "busbra_256.npz")); IMB, MKB = bb["imgs"], bb["masks"].astype(np.uint8)
NAMES = [str(n) for n in bb["names"]]
P = []
for s in SEEDS:
    net = T.build_model("rolling_s")
    net.load_state_dict(torch.load(os.path.join(HERE, "output", "P6", "ckpt", f"P6a_rolling_s_s{s}_best.pt"), map_location="cpu"))
    P.append(X.predict_prob(net.to(dev), IMB, dev, amp=(dev.type == "cuda"))[1].astype(np.float32))
    del net
PE = np.mean(P, axis=0)
single = [X.binarize(p, 0.5, "mass") for p in P]; ens = X.binarize(PE, 0.5, "mass")
MS = [X.metrics_fast(m, MKB) for m in single]; ME = X.metrics_fast(ens, MKB)
ds = np.stack([m.dice.values for m in MS]); de = ME.dice.values; dm = ds.mean(0)
print("Dice seed:", [round(100 * d.mean(), 2) for d in ds], "| ensemble:", round(100 * de.mean(), 2), "HD95", round(ME.hd95.mean(), 2))
assert abs(100 * de.mean() - 74.89) < 0.1, "tidak cocok dengan semua_varian.csv"

# contoh
cand = np.where((de > 0.88) & (ds.min(0) < 0.35) & (np.sort(ds, 0)[1] > 0.75))[0]
j = int(cand[np.argmax(de[cand] - dm[cand])])
im, gt = IMB[j], MKB[j].astype(bool); p = [q[j] for q in P]; pe = PE[j]; sd = np.std(p, axis=0)
print("kasus", NAMES[j], ds[:, j], de[j], "| kandidat:", len(cand))


def overlay(m):
    o = im.astype(float) / 255 * 0.75; m = m.astype(bool)
    o[m & gt] = [0.1, 0.8, 0.2]; o[m & ~gt] = [0.95, 0.15, 0.1]; o[~m & gt] = [0.15, 0.45, 1.0]
    return o


def thumb(fig, x, y, w, img, **kw):
    a = fig.add_axes([x, y, w, w * W / H]); a.imshow(img, **kw); a.set_xticks([]); a.set_yticks([])
    for s in a.spines.values(): s.set_color(GREY); s.set_linewidth(0.6)
    return a


def arrow(fig, a, b, rad=0):
    fig.patches.append(FancyArrowPatch(a, b, transform=fig.transFigure, arrowstyle="-|>", mutation_scale=13, lw=1.3, color=TEAL,
                                       connectionstyle=f"arc3,rad={rad}"))


# alur
fig = plt.figure(figsize=(W, H))
w = 0.105; h = w * W / H; mid = 0.47
ys = [0.665, mid - h / 2 + 0.005, 0.02 + 0.01]
XI, XB, XP, XM, XT, XF = 0.01, 0.16, 0.315, 0.52, 0.69, 0.86
tt = lambda x, y, s, **k: fig.text(x + w / 2, y, s, ha="center", va="bottom", fontsize=10, weight="bold", color=NAVY, **k)
a = thumb(fig, XI, mid - h / 2, w, im); a.contour(gt, [0.5], colors="#00e000", linewidths=0.9)
tt(XI, mid + h / 2 + 0.012, "1. Citra uji")
fig.text(XI + w / 2, mid - h / 2 - 0.015, "BUS-BRA\n(hijau = GT)", ha="center", va="top", fontsize=8.6, color="#333")
for k, s in enumerate(SEEDS):
    yc = ys[k] + h / 2
    fig.patches.append(FancyBboxPatch((XB, yc - 0.085), 0.115, 0.17, boxstyle="round,pad=0.003,rounding_size=0.01",
                                      transform=fig.transFigure, fc="#FFF4DC", ec=TEAL, lw=1.1))
    fig.text(XB + 0.0575, yc, f"Model seed {s}\nsplit latih ke-{k + 1}\n+ TTA flip-H", ha="center", va="center", fontsize=8.8, linespacing=1.35)
    thumb(fig, XP, ys[k], w, p[k], cmap="jet", vmin=0, vmax=1)
    fig.text(XP + w + 0.006, yc + (0.07 if k < 2 else -0.07), f"sendirian:\nDice {com(ds[k, j])}", fontsize=8.6, va="center", color="#B03A2E" if ds[k, j] < 0.5 else "#333")
    arrow(fig, (XI + w + 0.004, mid), (XB - 0.004, yc)); arrow(fig, (XB + 0.12, yc), (XP - 0.004, yc))
    arrow(fig, (XP + w + 0.004, yc - 0.01 if k != 1 else yc), (XM - 0.004, mid + (0.05, 0, -0.05)[k]))
tt(XB + 0.005, 0.965, "2. Tiga model"); tt(XP, 0.965, "3. Peta probabilitas")
thumb(fig, XM, mid - h / 2, w, pe, cmap="jet", vmin=0, vmax=1); tt(XM, mid + h / 2 + 0.012, "4. Rata-rata")
fig.text(XM + w / 2, mid - h / 2 - 0.015, "p̄ = (p₄₁ + p₁₀₂₉ + p₃₄₀₇) / 3\nper piksel", ha="center", va="top", fontsize=8.8, color="#333")
thumb(fig, XT, mid - h / 2, w, pe > 0.5, cmap="gray"); tt(XT, mid + h / 2 + 0.012, "5. Ambang p̄ > 0,5")
thumb(fig, XF, mid - h / 2, w, overlay(ens[j])); tt(XF, mid + h / 2 + 0.012, "6. Pasca-proses")
fig.text(XF + w / 2, mid - h / 2 - 0.015, f"ensemble:\nDice {com(de[j])}", ha="center", va="top", fontsize=10, weight="bold", color="#1E7B3C")
arrow(fig, (XM + w + 0.004, mid), (XT - 0.004, mid)); arrow(fig, (XT + w + 0.004, mid), (XF - 0.004, mid))
fig.text(0.52, 0.9, "Yang digabung adalah probabilitas, bukan mask.\nArsitektur sama (Rolling-UNet-S, P6a); yang berbeda: seed dan data latih.",
         fontsize=9.6, va="top", linespacing=1.5)
fig.text(0.49, 0.12, f"Rerata Dice ketiga model pada citra ini {com(dm[j])} → ensemble {com(de[j])}.\n"
         "Peta: biru = 0, merah = 1.  Mask: hijau benar · merah positif palsu · biru terlewat.", fontsize=9.2, va="top",
         linespacing=1.5, color="#333")
fig.savefig(os.path.join(VIS, "ens_alur.png"), dpi=200); plt.close(fig)

# perhitungan
st = np.stack(p); vote = (st > 0.5).sum(0); pb = pe > 0.5
def pick(mask, score):
    if not mask.any(): return None
    q = np.where(mask, score, -np.inf); return tuple(int(v) for v in np.unravel_index(np.argmax(q), q.shape))
cases = [("Ketiga model > 0,5", pick(gt & (vote == 3), st.min(0))),
         ("Satu model salah (terlewat)", pick(gt & pb & (vote == 2), sd)),
         ("Satu model salah (palsu)", pick(~gt & ~pb & (vote == 1), sd)),
         ("Yakin mengalahkan jumlah suara", pick((pb != (vote >= 2)) & (pb == gt), sd)),
         ("Ensemble tetap salah", pick(pb != gt, sd))]
cases = [c for c in cases if c[1]]
rows = [["Piksel (baris, kolom)", "p₄₁", "p₁₀₂₉", "p₃₄₀₇", "p̄", "p̄ > 0,5?", "GT"]]; J = []
for i, (nm, (r, c)) in enumerate(cases, 1):
    v = [float(q[r, c]) for q in p]; m = float(np.mean(v))
    rows.append([f"{i}  ({r}, {c})", *[com(x, 3) for x in v], com(m, 3), "lesi" if m > 0.5 else "bukan", "lesi" if gt[r, c] else "bukan"])
    J.append(dict(nama=nm, pos=[r, c], p=v, mean=m, gt=bool(gt[r, c])))
fig = plt.figure(figsize=(W, H))


def table(ax, rows, cw, title, fs=9.3):
    tb = ax.table(cellText=rows[1:], colLabels=rows[0], loc="upper center", cellLoc="center", colWidths=cw)
    tb.auto_set_font_size(False); tb.set_fontsize(fs); tb.scale(1, 1.45); ax.axis("off")
    for (r, c), ce in tb.get_celld().items():
        ce.set_edgecolor("#cccccc")
        if r == 0: ce.set_facecolor(TEAL); ce.get_text().set_color("w"); ce.get_text().set_weight("bold")
    ax.set_title(title, fontsize=10.5, weight="bold", color=NAVY, loc="left")


table(fig.add_axes([0.012, 0.56, 0.4, 0.37]), [["Simbol", "Dibaca", "Arti"], ["pₛ(i)", "p seed s, piksel i", "probabilitas lesi dari model seed s"],
      ["Σₛ", "jumlah semua seed", "s = 41, 1029, 3407"], ["S", "jumlah model", "S = 3"], ["p̄(i)", "p-bar piksel i", "probabilitas gabungan"]],
      [0.15, 0.35, 0.5], "Cara membaca:  p̄(i) = (1/S) · Σₛ pₛ(i)")
table(fig.add_axes([0.44, 0.56, 0.55, 0.37]), rows, [0.24, 0.12, 0.12, 0.12, 0.12, 0.15, 0.13], "Perhitungan nyata pada citra contoh")
q = J[1] if len(J) > 1 else J[0]
fig.text(0.015, 0.47, f"Langkah untuk piksel {2 if len(J) > 1 else 1}, posisi ({q['pos'][0]}, {q['pos'][1]}):\n"
         f"1) jumlahkan: {' + '.join(com(v, 3) for v in q['p'])} = {com(sum(q['p']), 3)}\n"
         f"2) bagi 3: p̄ = {com(sum(q['p']), 3)} / 3 = {com(q['mean'], 3)}\n"
         f"3) bandingkan ambang: {com(q['mean'], 3)} {'>' if q['mean'] > 0.5 else '≤'} 0,5 → {'lesi' if q['mean'] > 0.5 else 'bukan lesi'}\n"
         f"4) ulangi untuk 65.536 piksel, lalu pasca-proses", va="top", fontsize=9.7, linespacing=1.55)
fig.text(0.015, 0.16, "Kenapa membantu: kesalahan tiap model sering berada di tempat\nberbeda, jadi saling meredam saat dirata-ratakan; "
         "lesi yang dikenali\nmayoritas model tetap bernilai tinggi.", va="top", fontsize=9.5, linespacing=1.5, color=NAVY)
fig.text(0.445, 0.47, "\n".join(f"{i}  {c['nama']}" for i, c in enumerate(J, 1)), va="top", fontsize=9.2, linespacing=1.6, color="#333")
w2 = 0.145
a = thumb(fig, 0.685, 0.06, w2, pe, cmap="jet", vmin=0, vmax=1); a.contour(gt, [0.5], colors="w", linewidths=0.9)
for i, c in enumerate(J, 1):
    r_, c_ = c["pos"]; a.plot(c_, r_, "o", ms=4, color="w", mec="k")
    a.annotate(str(i), (c_, r_), xytext=[(-16, -14), (2, 8), (6, 6), (9, 4), (-20, -13)][i - 1], textcoords="offset points", fontsize=8.5, weight="bold", color="w",
               bbox=dict(boxstyle="round,pad=0.12", fc="k", ec="none", alpha=0.7))
a.set_title("p̄ dan posisi piksel", fontsize=9.3, weight="bold", color=NAVY)
a = thumb(fig, 0.843, 0.06, w2, sd, cmap="magma", vmin=0, vmax=0.47); a.contour(gt, [0.5], colors="w", linewidths=0.9)
a.set_title("SD antar-seed", fontsize=9.3, weight="bold", color=NAVY)
fig.savefig(os.path.join(VIS, "ens_hitung.png"), dpi=200); plt.close(fig)

# kenapa tidak sah di uji BUSI
sp = json.load(open(os.path.join(P1, "data", "splits.json")))["B"]
leak = {}
for s in SEEDS:
    te = set(sp[str(s)]["test"]); oth = set().union(*[set(sp[str(o)]["train"]) | set(sp[str(o)]["val"]) for o in SEEDS if o != s])
    leak[str(s)] = 100 * len(te & oth) / len(te)
json.dump(dict(kasus=NAMES[j], n_kandidat=int(len(cand)), dice_seed=[float(v) for v in ds[:, j]], dice_ens=float(de[j]), piksel=J,
               dice_seed_all=[100 * float(d.mean()) for d in ds], dice_ens_all=100 * float(de.mean()),
               persen_naik=100 * float((de > dm).mean()), persen_kalah_terbaik=100 * float((de < ds.max(0)).mean()), bocor_uji_busi=leak),
          open(os.path.join(VIS, "ens_angka.json"), "w"), indent=1)
print(open(os.path.join(VIS, "ens_angka.json")).read())
