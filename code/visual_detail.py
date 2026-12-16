"""Contoh perhitungan tiap tahap."""
import os, sys, json, math
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
import torch, torch.nn.functional as F
import cv2
from scipy import ndimage as ndi

HERE = os.path.dirname(os.path.abspath(__file__))
P1 = os.path.join(HERE, "input", "part1-data-duplikat-split-pustaka")
sys.path[:0] = [HERE, P1]
import usg_torch as T, usg_plus as X, usg_np as U

VIS = os.path.join(HERE, "output", "visual"); os.makedirs(VIS, exist_ok=True)
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
NAVY, TEAL, GREY, RED = "#0B2E59", "#0E6E8C", "#555555", "#C0392B"
W, H = 12.4, 5.25
plt.rcParams.update({"font.size": 10, "axes.titlesize": 10.5, "axes.titleweight": "bold", "axes.titlecolor": NAVY})
ANG = {}


def com(v, nd=2):
    s = f"{v:.{nd}f}".replace(".", ",")
    return s.replace("-", "−")


def save(fig, name):
    fig.savefig(os.path.join(VIS, name), dpi=200); plt.close(fig); print("  ", name)


def grid_ax(ax, M, fmt=2, cmap="RdBu_r", vmax=None, hl=None, fs=8.5):
    vmax = vmax or max(1e-6, float(np.abs(M).max()))
    ax.imshow(M, cmap=cmap, vmin=-vmax, vmax=vmax)
    for (i, j), v in np.ndenumerate(M):
        ax.text(j, i, com(v, fmt), ha="center", va="center", fontsize=fs, color="k")
    ax.set_xticks([]); ax.set_yticks([])
    if hl is not None: ax.add_patch(Rectangle((hl[1] - .5, hl[0] - .5), 1, 1, fill=False, ec="k", lw=2))


b = np.load(os.path.join(P1, "data", "busi_256.npz")); IM, MK, CLS = b["imgs"], b["masks"], b["cls"]
bb = np.load(os.path.join(P1, "data", "busbra_256.npz")); BNAMES = [str(n) for n in bb["names"]]
CASE = json.load(open(os.path.join(VIS, "pasca_kasus.json")))["cases"][0]
jt = BNAMES.index(CASE); IMT, GTT = bb["imgs"][jt], bb["masks"][jt].astype(np.uint8)


def load(name, path):
    net = T.build_model(name); net.load_state_dict(torch.load(path, map_location="cpu")); return net.to(dev).eval()


NET = load("unext", os.path.join(HERE, "output", "P6", "ckpt", "P6a_unext_s41_best.pt"))
NETB = load("unext", os.path.join(HERE, "input", "part3-skenario-b-protokol-bersih", "B", "ckpt", "B_unext_s41_best.pt"))

# 1. audit duplikat (NCC)
V = U.signatures(IM); S = V @ V.T; np.fill_diagonal(S, -1)
iu = np.triu_indices(len(S), 1); order = np.argsort(-S[iu])
ia, ib, sab = next((iu[0][o], iu[1][o], S[iu][o]) for o in order if 0.95 <= S[iu][o] < 0.999 and CLS[iu[0][o]] == CLS[iu[1][o]])
row = S[ia].copy(); row[ia] = -9; cand = np.argsort(np.abs(row - np.median(row[row > -9])))
ic = int(next(c for c in cand if c != ib)); sac = float(S[ia, ic])
fig = plt.figure(figsize=(W, H))
gs = fig.add_gridspec(3, 4, width_ratios=[1, 1, 2.1, 2.6], left=0.02, right=0.99, top=0.92, bottom=0.04, wspace=0.12, hspace=0.42)
stats = {}
for r, (i, lab) in enumerate(((ia, "A"), (ib, "B (kembaran A)"), (ic, "C (bukan duplikat)"))):
    g = cv2.cvtColor(IM[i], cv2.COLOR_RGB2GRAY); g64 = cv2.resize(g, (64, 64), interpolation=cv2.INTER_AREA).astype(np.float32)
    v = g64.ravel(); mu = float(v.mean()); nr = float(np.linalg.norm(v - mu)); vv = (v - mu) / nr
    stats[lab[0]] = dict(mu=mu, norm=nr)
    a = fig.add_subplot(gs[r, 0]); a.imshow(IM[i]); a.axis("off"); a.set_title(f"Citra {lab}", fontsize=9.5)
    a = fig.add_subplot(gs[r, 1]); a.imshow(g64, cmap="gray", vmin=0, vmax=255); a.axis("off"); a.set_title("abu-abu 64×64", fontsize=9.5)
    a = fig.add_subplot(gs[r, 2]); a.plot(vv[:400], lw=0.8, color=[TEAL, "#E67E22", GREY][r])
    a.set_title(f"vektor v (400 dari 4.096 nilai); ḡ = {com(mu, 1)}, ‖g−ḡ‖ = {com(nr, 0)}", fontsize=9)
    a.set_yticks([]); a.tick_params(labelsize=7); a.set_xlim(0, 400)
    if r < 2: a.set_xticklabels([])
ax = fig.add_subplot(gs[:, 3]); ax.axis("off")
txt = ("Langkah perhitungan\n\n"
       "1. Abu-abu (rata-rata berbobot BT.601):\n"
       "    g = 0,299 R + 0,587 G + 0,114 B\n"
       "    (citra USG: R = G = B, jadi g = R)\n"
       "2. Ubah ukuran ke 64 × 64 (INTER_AREA) → 4.096 nilai\n"
       "3. Pusatkan:  g − ḡ\n"
       "4. Normalisasi:  v = (g − ḡ) / ‖g − ḡ‖   (‖v‖ = 1)\n"
       "5. NCC(A,B) = v_A · v_B = Σ v_A,i · v_B,i\n\n"
       f"NCC(A, B) = {com(sab, 4)}  ≥ 0,95  → duplikat\n"
       f"NCC(A, C) = {com(sac, 4)}  < 0,90  → bukan duplikat\n\n"
       "6. Graf: sambungkan citra bila NCC ≥ ambang,\n"
       "    komponen terhubung = grup (union–find)\n"
       "    • ambang 0,95: 1 citra per grup dipertahankan\n"
       "       → 113 citra dibuang, 534 tersisa\n"
       "    • ambang 0,90: grup untuk split → 504 grup\n"
       "7. Matriks NCC 647 × 647 = 209.181 pasangan")
ax.text(0.02, 0.98, txt, va="top", fontsize=10.2, linespacing=1.45, family="DejaVu Sans")
save(fig, "det_ncc.png")
ANG["ncc"] = dict(ab=float(sab), ac=sac, a=int(ia), b=int(ib), c=ic, stats=stats)

# 2. augmentasi per operasi + normalisasi
i_aug = 120
x0 = torch.from_numpy(IM[[i_aug]]).permute(0, 3, 1, 2).float().div(255); y0 = torch.from_numpy(MK[[i_aug]]).unsqueeze(1).float()


def affine(x, y, ang=0., sc=1., tx=0., ty=0.):
    a = ang * math.pi / 180; c, s = math.cos(a) / sc, math.sin(a) / sc
    th = torch.tensor([[[c, -s, tx], [s, c, ty]]], dtype=torch.float32)
    g = F.affine_grid(th, list(x.shape), align_corners=False)
    return F.grid_sample(x, g, mode="bilinear", align_corners=False), F.grid_sample(y, g, mode="nearest", align_corners=False)


def inten(x, br=0., ct=1., gm=1.):
    mu = x.mean((1, 2, 3), keepdim=True); return (((x - mu) * ct + mu + br).clamp(1e-4, 1)) ** gm


torch.manual_seed(7)
nz = F.interpolate(torch.randn(1, 1, 128, 128), size=(256, 256), mode="bilinear", align_corners=False)
ops = [("Asli", x0, y0), ("Flip horizontal", x0.flip(3), y0.flip(3)),
       ("Rotasi +12°", *affine(x0, y0, ang=12)), ("Skala ×1,12", *affine(x0, y0, sc=1.12)),
       ("Geser (6%, −5%)", *affine(x0, y0, tx=0.06, ty=-0.05)), ("Kecerahan +0,10", inten(x0, br=0.10), y0),
       ("Kontras ×1,25", inten(x0, ct=1.25), y0), ("Gamma 0,7", inten(x0, gm=0.7), y0),
       ("Blur Gaussian σ = 1,0", X._gauss_blur(x0, 1.0), y0), ("Speckle σ = 0,15", (x0 * (1 + 0.15 * nz)).clamp(0, 1), y0)]
torch.manual_seed(11); xa, ya = X.augment_plus(x0, y0); ops.append(("Gabungan acak (P6a)", xa, ya))
fig = plt.figure(figsize=(W, H))
gs = fig.add_gridspec(2, 7, left=0.01, right=0.99, top=0.93, bottom=0.03, wspace=0.05, hspace=0.18)
for k, (t, xi, yi) in enumerate(ops):
    a = fig.add_subplot(gs[0, k] if k < 7 else gs[1, k - 7]); a.imshow(xi[0].permute(1, 2, 0).clamp(0, 1).numpy())
    a.contour(yi[0, 0].numpy(), [0.5], colors="r", linewidths=0.8); a.axis("off"); a.set_title(t, fontsize=9.5)
# normalisasi satu piksel (pusat lesi)
cy, cx = [int(v) for v in ndi.center_of_mass(MK[i_aug])]
px = IM[i_aug][cy, cx].astype(int); m, s = T.IMNET_MEAN, T.IMNET_STD
nv = [(px[c] / 255 - m[c]) / s[c] for c in range(3)]
a = fig.add_subplot(gs[1, 4:]); a.axis("off")
a.text(0.02, 0.97, "Normalisasi ImageNet (setelah augmentasi)\n"
       f"piksel pusat lesi ({cy}, {cx}): RGB = ({px[0]}, {px[1]}, {px[2]})\n"
       f"x′ = (x/255 − μ) / σ\n"
       f"R: ({px[0]}/255 − 0,485) / 0,229 = {com(nv[0], 3)}\n"
       f"G: ({px[1]}/255 − 0,456) / 0,224 = {com(nv[1], 3)}\n"
       f"B: ({px[2]}/255 − 0,406) / 0,225 = {com(nv[2], 3)}\n\n"
       "Peluang tiap operasi saat latih:\nflip 0,5 · geometri 0,7 · intensitas 0,8\nblur 0,25 · speckle 0,5",
       va="top", fontsize=9.6, linespacing=1.4)
save(fig, "det_aug.png")
ANG["norm"] = dict(px=px.tolist(), nv=nv)

# 3. konvolusi 3x3 satu piksel
xin = T.prep(torch.from_numpy(IMT[None]).permute(0, 3, 1, 2).contiguous().to(dev))
conv, bn = NET.encoder1, NET.ebn1
with torch.no_grad():
    y1 = conv(xin); z1 = bn(y1); p1 = F.max_pool2d(z1, 2, 2); r1 = F.relu(p1)
gb = GTT.astype(bool) ^ ndi.binary_erosion(GTT.astype(bool))
bys, bxs = np.where(gb); k_b = np.argmin(bxs); r0, c0 = int(bys[k_b]) // 2 * 2, int(bxs[k_b]) // 2 * 2
k = int(torch.argmax(r1[0, :, r0 // 2, c0 // 2]).item())
Wk = conv.weight[k].detach().cpu().numpy(); bk = float(conv.bias[k])
xi = xin[0].detach().cpu().numpy()
patch = xi[:, r0 - 1:r0 + 2, c0 - 1:c0 + 2]
sums = [(patch[c] * Wk[c]).sum() for c in range(3)]
yv = sum(sums) + bk; ytorch = float(y1[0, k, r0, c0])
g_, b_, mu_, var_ = (float(t[k]) for t in (bn.weight, bn.bias, bn.running_mean, bn.running_var))
zv = g_ * (yv - mu_) / math.sqrt(var_ + bn.eps) + b_
win = z1[0, k, r0:r0 + 2, c0:c0 + 2].detach().cpu().numpy(); pv = float(win.max()); rv = max(pv, 0.)
fig = plt.figure(figsize=(W, H))
gs = fig.add_gridspec(3, 7, width_ratios=[1, 0.25, 1, 0.25, 0.9, 0.15, 3.3], left=0.02, right=0.99, top=0.88, bottom=0.1, wspace=0.08, hspace=0.3)
for c, nm in enumerate(("R", "G", "B")):
    grid_ax(fig.add_subplot(gs[c, 0]), patch[c], 2, cmap="Greys_r" if False else "RdBu_r")
    fig.add_subplot(gs[c, 1]).axis("off"); fig.axes[-1].text(0.5, 0.5, "⊙", ha="center", va="center", fontsize=18)
    grid_ax(fig.add_subplot(gs[c, 2]), Wk[c], 3, cmap="PuOr")
    a = fig.add_subplot(gs[c, 3]); a.axis("off"); a.text(0.5, 0.5, "=", ha="center", va="center", fontsize=18)
    a = fig.add_subplot(gs[c, 4]); a.axis("off"); a.text(0.5, 0.5, f"Σ = {com(sums[c], 4)}", ha="center", va="center", fontsize=11, weight="bold")
    fig.axes[-5].set_title(f"input kanal {nm} (3×3)", fontsize=9.5); fig.axes[-3].set_title(f"kernel w[{k}, {nm}]", fontsize=9.5)
a = fig.add_subplot(gs[:, 6]); a.axis("off")
a.text(0.0, 1.0,
       f"Konvolusi encoder1 (3 → 16 kanal, kernel 3×3, padding 1)\nkanal keluaran k = {k}, posisi ({r0}, {c0}) di tepi lesi\n\n"
       f"y = Σ_c Σ_i,j  w[k,c,i,j] · x[c, r+i, s+j] + b\n"
       f"   = {com(sums[0], 4)} + {com(sums[1], 4)} + {com(sums[2], 4)} + ({com(bk, 4)})\n"
       f"   = {com(yv, 4)}      (keluaran PyTorch: {com(ytorch, 4)})\n\n"
       f"BatchNorm:  ẑ = γ·(y − μ)/√(σ² + ε) + β\n"
       f"   = {com(g_, 3)}·({com(yv, 3)} − {com(mu_, 3)})/√{com(var_, 4)} + {com(b_, 3)} = {com(zv, 4)}\n\n"
       f"MaxPool 2×2 (posisi ({r0}..{r0 + 1}, {c0}..{c0 + 1})):\n"
       f"   max({com(win[0, 0], 3)}; {com(win[0, 1], 3)}; {com(win[1, 0], 3)}; {com(win[1, 1], 3)}) = {com(pv, 4)}\n"
       f"ReLU:  max(0; {com(pv, 4)}) = {com(rv, 4)}",
       va="top", fontsize=10.1, linespacing=1.4)
fig.text(0.02, 0.025, f"→ satu nilai peta fitur t1[{k}, {r0 // 2}, {c0 // 2}] (16 × 128 × 128).  Kernel yang sama digeser ke 256 × 256 posisi "
         f"untuk 16 kanal: 3·3·3·16 + 16 = 448 parameter, ±28 juta perkalian.", fontsize=9.8, color="#222")
ins = fig.add_axes([0.83, 0.09, 0.16, 0.27]); ins.imshow(IMT); ins.add_patch(Rectangle((c0 - 6, r0 - 6), 12, 12, fill=False, ec="r", lw=1.5))
ins.contour(GTT, [0.5], colors="#00e000", linewidths=0.6); ins.axis("off"); ins.set_title("posisi pada citra", fontsize=9)
ins2 = fig.add_axes([0.66, 0.09, 0.16, 0.27]); ins2.imshow(r1[0, k].cpu().numpy(), cmap="magma"); ins2.axis("off")
ins2.plot(c0 // 2, r0 // 2, "c+", ms=10, mew=2); ins2.set_title(f"peta fitur kanal {k} (128×128)", fontsize=9)
fig.suptitle("Input dinormalisasi (3 kanal) ⊙ kernel terlatih → jumlah → BatchNorm → MaxPool → ReLU", fontsize=11, color=NAVY, weight="bold", x=0.5, y=0.985)
save(fig, "det_conv.png")
ANG["conv"] = dict(k=k, pos=[r0, c0], sums=[float(v) for v in sums], bias=bk, y=yv, ytorch=ytorch, z=zv, pool=pv, relu=rv)


# 4. UNeXt input -> output
def fwd_capture(m, x):
    Bn = x.shape[0]; cap = {}
    out = F.relu(F.max_pool2d(m.ebn1(m.encoder1(x)), 2, 2)); t1 = out; cap["E1"] = out
    out = F.relu(F.max_pool2d(m.ebn2(m.encoder2(out)), 2, 2)); t2 = out; cap["E2"] = out
    out = F.relu(F.max_pool2d(m.ebn3(m.encoder3(out)), 2, 2)); t3 = out; cap["E3"] = out
    out, h, w = m.patch_embed3(out)
    for blk in m.block1: out = blk(out, h, w)
    out = m.norm3(out).reshape(Bn, h, w, -1).permute(0, 3, 1, 2).contiguous(); t4 = out; cap["T4"] = out
    out, h, w = m.patch_embed4(out)
    for blk in m.block2: out = blk(out, h, w)
    out = m.norm4(out).reshape(Bn, h, w, -1).permute(0, 3, 1, 2).contiguous(); cap["BN"] = out
    out = F.relu(F.interpolate(m.dbn1(m.decoder1(out)), scale_factor=(2, 2), mode="bilinear")); out = out + t4
    _, _, h, w = out.shape; out = out.flatten(2).transpose(1, 2)
    for blk in m.dblock1: out = blk(out, h, w)
    out = m.dnorm3(out).reshape(Bn, h, w, -1).permute(0, 3, 1, 2).contiguous(); cap["D1"] = out
    out = F.relu(F.interpolate(m.dbn2(m.decoder2(out)), scale_factor=(2, 2), mode="bilinear")); out = out + t3
    _, _, h, w = out.shape; out = out.flatten(2).transpose(1, 2)
    for blk in m.dblock2: out = blk(out, h, w)
    out = m.dnorm4(out).reshape(Bn, h, w, -1).permute(0, 3, 1, 2).contiguous(); cap["D2"] = out
    out = F.relu(F.interpolate(m.dbn3(m.decoder3(out)), scale_factor=(2, 2), mode="bilinear")) + t2; cap["D3"] = out
    out = F.relu(F.interpolate(m.dbn4(m.decoder4(out)), scale_factor=(2, 2), mode="bilinear")) + t1; cap["D4"] = out
    out = F.relu(F.interpolate(m.decoder5(out), scale_factor=(2, 2), mode="bilinear")); cap["D5"] = out
    cap["OUT"] = m.final(out)
    return cap


with torch.no_grad():
    cap = fwd_capture(NET, xin)
    assert torch.allclose(cap["OUT"], NET(xin), atol=1e-4)
npar = lambda *mods: sum(p.numel() for mm in mods for p in mm.parameters())
m = NET
PAR = {"E1": npar(m.encoder1, m.ebn1), "E2": npar(m.encoder2, m.ebn2), "E3": npar(m.encoder3, m.ebn3),
       "T4": npar(m.patch_embed3, m.block1, m.norm3), "BN": npar(m.patch_embed4, m.block2, m.norm4),
       "D1": npar(m.decoder1, m.dbn1, m.dblock1, m.dnorm3), "D2": npar(m.decoder2, m.dbn2, m.dblock2, m.dnorm4),
       "D3": npar(m.decoder3, m.dbn3), "D4": npar(m.decoder4, m.dbn4), "D5": npar(m.decoder5), "OUT": npar(m.final)}
DESC = {"E1": "Conv3×3+BN\n+MaxPool+ReLU", "E2": "Conv3×3+BN\n+MaxPool+ReLU", "E3": "Conv3×3+BN\n+MaxPool+ReLU",
        "T4": "PatchEmbed s2\n+ Shifted-MLP", "BN": "PatchEmbed s2\n+ Shifted-MLP", "D1": "Conv+Up×2 (+t4)\n+ Shifted-MLP",
        "D2": "Conv+Up×2 (+t3)\n+ Shifted-MLP", "D3": "Conv+Up×2\n(+t2)", "D4": "Conv+Up×2\n(+t1)", "D5": "Conv+Up×2",
        "OUT": "Conv1×1 → σ"}
prob = torch.sigmoid(cap["OUT"])[0, 0].cpu().numpy()
fig = plt.figure(figsize=(W, H))
top = ["IN", "E1", "E2", "E3", "T4", "BN"]; bot = ["MASK", "OUT", "D5", "D4", "D3", "D2", "D1"]
xs_top = np.linspace(0.015, 0.84, 6); xs_bot = np.linspace(0.015, 0.84, 7)
sz = 0.105


def panel(x, y, key):
    a = fig.add_axes([x, y, sz, sz * W / H])
    if key == "IN":
        a.imshow(IMT); a.set_title("Input\n3 × 256 × 256", fontsize=9)
    elif key == "MASK":
        a.imshow(IMT); a.contour(prob > 0.5, [0.5], colors="r", linewidths=1); a.contour(GTT, [0.5], colors="#00e000", linewidths=0.8)
        a.set_title("Mask (p > 0,5)\n1 × 256 × 256", fontsize=9)
    elif key == "OUT":
        a.imshow(prob, cmap="jet", vmin=0, vmax=1); a.set_title(f"Probabilitas\n1 × 256 × 256", fontsize=9)
        fig.text(x + sz / 2, y - 0.012, f"{DESC['OUT']}\n{PAR['OUT']} param", ha="center", va="top", fontsize=8.3, color="#333")
    else:
        t = cap[key][0].float().cpu().numpy(); C, h_, w_ = t.shape
        a.imshow(np.abs(t).mean(0), cmap="magma")
        a.set_title(f"{key}\n{C} × {h_} × {w_}", fontsize=9)
        fig.text(x + sz / 2, y - 0.012, f"{DESC[key]}\n{PAR[key]:,} param".replace(",", "."), ha="center", va="top", fontsize=8.3, color="#333")
    a.axis("off")


YT, YB = 0.57, 0.15
for x, kk in zip(xs_top, top): panel(x, YT, kk)
for x, kk in zip(xs_bot, bot): panel(x, YB, kk)
hh = sz * W / H
for i in range(5):
    fig.patches.append(FancyArrowPatch((xs_top[i] + sz + 0.003, YT + hh / 2), (xs_top[i + 1] - 0.003, YT + hh / 2),
                                       transform=fig.transFigure, arrowstyle="-|>", mutation_scale=12, lw=1.3, color=TEAL))
for i in range(6):
    fig.patches.append(FancyArrowPatch((xs_bot[i + 1] - 0.003, YB + hh / 2), (xs_bot[i] + sz + 0.003, YB + hh / 2),
                                       transform=fig.transFigure, arrowstyle="-|>", mutation_scale=12, lw=1.3, color=TEAL))
fig.patches.append(FancyArrowPatch((xs_top[5] + sz + 0.012, YT + hh / 2), (xs_bot[6] + sz + 0.012, YB + hh / 2),
                                   transform=fig.transFigure, arrowstyle="-|>", mutation_scale=12, lw=1.3, color=TEAL,
                                   connectionstyle="arc3,rad=-0.3"))
fig.text(0.985, 0.97, "UNeXt (P6a, seed 41) pada citra BUS-BRA · total " + f"{npar(NET):,}".replace(",", ".") + " parameter", ha="right", va="top",
         fontsize=10, color=NAVY, weight="bold")
fig.text(0.985, 0.92, "warna = rerata |aktivasi| semua kanal;  skip connection: t1–t4 dijumlahkan di decoder", ha="right", va="top",
         fontsize=9, color="#444", style="italic")
fig.text(0.004, YT + hh / 2, "ENCODER", rotation=90, fontsize=9, weight="bold", color=GREY, va="center")
fig.text(0.004, YB + hh / 2, "DECODER", rotation=90, fontsize=9, weight="bold", color=GREY, va="center")
save(fig, "det_unext.png")
ANG["unext"] = dict(params=npar(NET), stage_params=PAR, dice_case=float(U.dice_iou(prob > 0.5, GTT)[0]))

# 5. blok MLP: shifted vs rolling
fig = plt.figure(figsize=(W, H))
cols = plt.cm.tab10(np.arange(10))


def tokgrid(ax, shifts, title, circular, groups):
    """baris = kanal; kolom = posisi token; angka = indeks token asal sesudah digeser."""
    n = 8
    for r, s in enumerate(shifts):
        for c in range(n):
            src = c - s
            if circular: src %= n
            ok = 0 <= src < n
            ax.add_patch(Rectangle((c, -r), 0.95, 0.9, fc=cols[groups[r] % 10] if ok else "#eeeeee", alpha=0.55 if ok else 1, ec="w"))
            ax.text(c + 0.47, -r + 0.45, str(src) if ok else "0", ha="center", va="center", fontsize=8.5)
        ax.text(-0.3, -r + 0.45, f"geser {s:+d}", ha="right", va="center", fontsize=8.5)
    ax.set_xlim(-2.2, n); ax.set_ylim(-len(shifts) + 0.6, 1.2); ax.axis("off"); ax.set_title(title, fontsize=10.5)


a = fig.add_axes([0.0, 0.4, 0.31, 0.5])
tokgrid(a, [-2, -2, -1, -1, 0, 0, 1, 1, 2, 2], "UNeXt: shifted-MLP\n10 kanal → 5 grup, geser −2..+2 (isi nol)", False, [0, 0, 1, 1, 2, 2, 3, 3, 4, 4])
b_ = fig.add_axes([0.33, 0.4, 0.31, 0.5])
tokgrid(b_, list(range(10)), "Rolling-UNet: R-MLP\nkanal c digeser c posisi (melingkar)", True, list(range(10)))
fig.text(0.02, 0.33,
         "UNeXt (tahap token, C = 160, 16×16 = 256 token):\n"
         "1) geser sumbu lebar per grup → fc1 (160→160)\n"
         "2) DWConv 3×3 → GELU\n"
         "3) geser sumbu tinggi per grup → fc2 (160→160)\n"
         "4) + residual → LayerNorm\n"
         "medan reseptif lokal: ±2 token per arah",
         va="top", fontsize=9.3, linespacing=1.42)
fig.text(0.35, 0.33,
         "Rolling-UNet-S (blok Lo2, C = 128 / 256):\n"
         "1) R-MLP lebar & tinggi, arah + dan − (fc1–fc4)\n"
         "2) dua cabang digabung → LayerNorm → fc5\n"
         "3) DWConv 3×3 → fc6 → + residual\n"
         "medan reseptif global: kanal c melihat\n"
         "token sejauh c posisi (melingkar)",
         va="top", fontsize=9.3, linespacing=1.42)
a = fig.add_axes([0.67, 0.08, 0.32, 0.8]); a.axis("off")
rows = [("", "UNeXt", "Rolling-UNet-S"), ("Tahap konvolusi", "3 × Conv3×3+BN", "3 × DoubleConv"),
        ("Blok MLP", "Shifted-MLP", "Lo2 (R-MLP ×2)"), ("Kanal tahap MLP", "160 / 256", "128 / 256"),
        ("Resolusi bottleneck", "8 × 8", "16 × 16"), ("Parameter", "1,47 M", "1,78 M"), ("GMACs", "0,56", "2,07"),
        ("Latensi GPU T4", "4,6 ms", "6,7 ms")]
tb = a.table(cellText=[list(r) for r in rows], loc="center", cellLoc="center", colWidths=[0.38, 0.31, 0.31])
tb.auto_set_font_size(False); tb.set_fontsize(9.3); tb.scale(1, 1.9)
for (r, c), cell in tb.get_celld().items():
    cell.set_edgecolor("#cccccc")
    if r == 0: cell.set_facecolor(TEAL); cell.get_text().set_color("w"); cell.get_text().set_weight("bold")
a.set_title("Perbandingan arsitektur", fontsize=10.5)
save(fig, "det_mlp.png")

# 6. loss & pelatihan
R = json.load(open(os.path.join(HERE, "output", "P6", "results", "P6a_unext_s41.json")))
hist = R["history"]; ep = [h["epoch"] + 1 for h in hist]
sp = json.load(open(os.path.join(P1, "data", "splits.json")))["B"]["41"]
vi = np.array(sp["val"])
with torch.no_grad():
    lg = NET(T.prep(torch.from_numpy(IM[vi]).permute(0, 3, 1, 2).contiguous().to(dev)))[:, 0].float().cpu()
pv_ = torch.sigmoid(lg).numpy(); dices = [U.dice_iou(p > 0.5, g)[0] for p, g in zip(pv_, MK[vi])]
jv = int(np.argsort(dices)[len(dices) // 2])
p_, y_ = pv_[jv].astype(np.float64), MK[vi][jv].astype(np.float64)
bce_map = -(y_ * np.log(np.clip(p_, 1e-7, 1)) + (1 - y_) * np.log(np.clip(1 - p_, 1e-7, 1)))
bce = float(F.binary_cross_entropy_with_logits(lg[jv], torch.from_numpy(y_).float()))
inter, sp_, sy = float((p_ * y_).sum()), float(p_.sum()), float(y_.sum())
dsoft = (2 * inter + 1e-5) / (sp_ + sy + 1e-5); L = 0.5 * bce + (1 - dsoft)
fig = plt.figure(figsize=(W, H))
a = fig.add_axes([0.05, 0.12, 0.38, 0.75])
a.plot(ep, [h["train_loss"] for h in hist], lw=1, color=TEAL, label="loss latih")
a.plot(ep, [h["val_loss"] for h in hist], lw=1, color="#E67E22", label="loss validasi")
a2 = a.twinx(); a2.plot(ep, [100 * h["val_dice"] for h in hist], lw=0.9, color=RED, alpha=0.8, label="Dice validasi (%)")
be = R["best_epoch"]; a2.axvline(be, color=GREY, ls="--", lw=0.9)
a2.text(be + 4, 30, f"checkpoint terbaik\nepoch {be}, Dice val {com(100 * R['best_val']['dice'], 1)}", fontsize=8.5, color=GREY)
a.set_xlabel("epoch"); a.set_ylabel("loss"); a2.set_ylabel("Dice validasi (%)"); a2.set_ylim(0, 100)
h1, l1 = a.get_legend_handles_labels(); h2, l2 = a2.get_legend_handles_labels(); a.legend(h1 + h2, l1 + l2, fontsize=8.5, loc="center right", frameon=False)
a.set_title("Kurva pelatihan UNeXt (P6a, seed 41), 400 epoch", fontsize=10.5)
for k_, (img, ttl, cm) in enumerate(((IM[vi][jv], "Citra validasi + GT", None), (p_, "Probabilitas p", "jet"), (bce_map, "BCE per piksel", "magma"))):
    ax_ = fig.add_axes([0.5 + k_ * 0.165, 0.5, 0.155, 0.155 * W / H]); ax_.imshow(img, cmap=cm); ax_.axis("off"); ax_.set_title(ttl, fontsize=9.5)
    if k_ == 0: ax_.contour(MK[vi][jv], [0.5], colors="#00e000", linewidths=0.8)
fig.text(0.5, 0.42,
         f"BCE = −(1/N) Σ [y·log p + (1−y)·log(1−p)] = {com(bce, 4)}   (N = 65.536 piksel)\n"
         f"Dice lunak = (2 Σ p·y + ε) / (Σ p + Σ y + ε) = (2·{com(inter, 0)}) / ({com(sp_, 0)} + {com(sy, 0)}) = {com(dsoft, 4)}\n"
         f"Loss = 0,5 · BCE + (1 − Dice) = 0,5·{com(bce, 4)} + {com(1 - dsoft, 4)} = {com(L, 4)}\n\n"
         "Optimasi: Adam (lr 10⁻⁴, weight decay 10⁻⁴), cosine annealing → 10⁻⁵,\n"
         f"batch 8, AMP; {len(sp['train'])} citra latih / {len(sp['val'])} validasi; ±{com(R['train_seconds'] / 60, 0)} menit (RTX 2070)",
         va="top", fontsize=9.8, linespacing=1.55)
save(fig, "det_loss.png")
ANG["loss"] = dict(bce=bce, dice=dsoft, loss=L, best_epoch=be, best_val=R["best_val"]["dice"])

with torch.no_grad():
    q0, q1 = X.predict_prob(NETB, IMT[None], dev, amp=False)
pb_, pt_ = q0[0].astype(np.float32), q1[0].astype(np.float32)
bin_ = pt_ > 0.5; lab, ncomp = ndi.label(bin_)
area = ndi.sum(np.ones_like(pt_), lab, index=np.arange(1, ncomp + 1)); mass = ndi.sum(pt_, lab, index=np.arange(1, ncomp + 1))
keep = int(np.argmax(mass)) + 1; kept = lab == keep; filled = ndi.binary_fill_holes(kept)
fig = plt.figure(figsize=(W, H))
pans = [(pb_, "1. Probabilitas\n(tanpa TTA)", "jet"), (pt_, "2. TTA: rata-rata\nasli & flip-H", "jet"), (None, f"3. Ambang 0,5\n→ {ncomp} komponen", None),
        (kept.astype(float), f"4. Pilih massa\nterbesar (#{keep})", "gray"), (filled.astype(float), "5. Isi lubang\n→ mask akhir", "gray")]
for k_, (img, ttl, cm) in enumerate(pans):
    ax_ = fig.add_axes([0.01 + k_ * 0.137, 0.33, 0.13, 0.13 * W / H])
    if img is None:
        ax_.imshow(np.ma.masked_where(lab == 0, lab), cmap="tab10", vmin=0.5, vmax=10.5)
        for c_ in range(1, ncomp + 1):
            yy, xx = ndi.center_of_mass(lab == c_); ax_.text(xx, yy, str(c_), color="k", fontsize=9, weight="bold", ha="center", va="center")
        ax_.set_facecolor("black")
    else:
        ax_.imshow(img, cmap=cm, vmin=0, vmax=1)
    ax_.set_xticks([]); ax_.set_yticks([]); ax_.set_title(ttl, fontsize=9.3)
    if k_: fig.patches.append(FancyArrowPatch((0.01 + k_ * 0.137 - 0.006, 0.33 + 0.065 * W / H), (0.01 + k_ * 0.137 - 0.0005, 0.33 + 0.065 * W / H),
                                              transform=fig.transFigure, arrowstyle="-|>", mutation_scale=9, color=TEAL))
a = fig.add_axes([0.70, 0.3, 0.29, 0.62]); a.axis("off")
cell = [[str(c_ + 1), f"{int(area[c_]):,}".replace(",", "."), com(mass[c_] / area[c_], 3), com(mass[c_], 1)] for c_ in range(ncomp)]
tb = a.table(cellText=cell, colLabels=["#", "luas (px)", "rerata p", "massa = Σp"], loc="upper center", cellLoc="center")
tb.auto_set_font_size(False); tb.set_fontsize(9.5); tb.scale(1, 1.6)
for (r, c), ce in tb.get_celld().items():
    ce.set_edgecolor("#cccccc")
    if r == 0: ce.set_facecolor(TEAL); ce.get_text().set_color("w"); ce.get_text().set_weight("bold")
    elif r == keep: ce.set_facecolor("#E9F5EC"); ce.get_text().set_weight("bold")
a.set_title("Komponen terhubung (konektivitas-4)", fontsize=10)
d_b = U.dice_iou(pb_ > 0.5, GTT)[0]; d_a = U.dice_iou(filled, GTT)[0]
fig.text(0.01, 0.2,
         f"TTA: p_TTA = ½ [f(x) + flip(f(flip(x)))]  ·  komponen #k dipertahankan bila Σp-nya terbesar (luas × keyakinan)\n"
         f"Bila tidak ada piksel > 0,5, dipakai cadangan p ≥ 0,5·max p (setiap citra pasti berisi lesi).  Ambang & pemakaian dipilih dari validasi BUSI.\n\n"
         f"Hasil pada citra ini: Dice {com(d_b, 3)} → {com(d_a, 3)};  HD95 {U.hd95(pb_ > 0.5, GTT):.0f} → {U.hd95(filled, GTT):.0f} px   "
         f"(model UNeXt Skenario B, seed 41)",
         va="top", fontsize=9.8, linespacing=1.5)
save(fig, "det_pp.png")
ANG["pp"] = dict(ncomp=int(ncomp), keep=keep, area=area.tolist(), mass=mass.tolist(), dice_before=d_b, dice_after=d_a)


# 8. metrik
def counts(p, g):
    p, g = p.astype(bool), g.astype(bool); return int((p & g).sum()), int((p & ~g).sum()), int((~p & g).sum())


def surf_d(p, g):
    cross = ndi.generate_binary_structure(2, 1)
    pb = p ^ ndi.binary_erosion(p, structure=cross); gbd = g ^ ndi.binary_erosion(g, structure=cross)
    return np.concatenate([ndi.distance_transform_edt(~gbd)[pb], ndi.distance_transform_edt(~pb)[gbd]])


fig = plt.figure(figsize=(W, H))
res = {}
for r_, (pred, nm) in enumerate(((pb_ > 0.5, "Sebelum (ambang 0,5)"), (filled, "Sesudah (TTA + pasca-proses)"))):
    tp, fp, fn = counts(pred, GTT); d = surf_d(pred.astype(bool), GTT.astype(bool)); h95 = float(np.percentile(d, 95))
    dice = 2 * tp / (2 * tp + fp + fn); iou = tp / (tp + fp + fn); res[nm] = dict(tp=tp, fp=fp, fn=fn, dice=dice, iou=iou, hd95=h95)
    y0_ = 0.53 - r_ * 0.47
    ax_ = fig.add_axes([0.01, y0_, 0.16, 0.16 * W / H])
    o = IMT.astype(float) / 255 * 0.75; pp_, gg = pred.astype(bool), GTT.astype(bool)
    o[pp_ & gg] = [0.1, 0.8, 0.2]; o[pp_ & ~gg] = [0.95, 0.15, 0.1]; o[~pp_ & gg] = [0.15, 0.45, 1.0]
    ax_.imshow(o); ax_.axis("off"); ax_.set_title(nm, fontsize=9.5)
    th = lambda n: f"{n:,}".replace(",", ".")
    fig.text(0.19, y0_ + 0.4,
             f"TP = {th(tp)} · FP = {th(fp)} · FN = {th(fn)} piksel\n"
             f"Dice = 2TP / (2TP + FP + FN) = {th(2 * tp)} / {th(2 * tp + fp + fn)} = {com(dice, 3)}\n"
             f"IoU  = TP / (TP + FP + FN) = {th(tp)} / {th(tp + fp + fn)} = {com(iou, 3)}\n"
             f"HD95 = persentil-95 jarak tepi dua arah = {com(h95, 1)} px\n"
             f"gagal total? {'ya' if dice < 0.1 else 'tidak'} (Dice < 0,1)",
             va="top", fontsize=9.8, linespacing=1.55)
    ah = fig.add_axes([0.62, y0_ + 0.04, 0.36, 0.33]); ah.hist(d, bins=40, color=[RED, TEAL][r_], alpha=0.8)
    ah.axvline(h95, color="k", ls="--", lw=1)
    right = h95 > 0.7 * ah.get_xlim()[1]
    ah.text(h95, ah.get_ylim()[1] * 0.85, (f"P95 = {com(h95, 1)} px  " if right else f"  P95 = {com(h95, 1)} px"), fontsize=8.5,
            ha="right" if right else "left")
    ah.set_xlabel("jarak titik tepi ke tepi lawan (px)", fontsize=8.5); ah.set_ylabel("jumlah titik", fontsize=8.5); ah.tick_params(labelsize=7.5)
fig.text(0.19, 0.985, "Hijau: TP (benar) · merah: FP (positif palsu) · biru: FN (lesi terlewat).  N = 256 × 256 = 65.536 piksel per citra.",
         va="top", fontsize=9, style="italic", color="#444")
save(fig, "det_metrik.png")
ANG["metrik"] = res

# 9. ablasi
ABL = [("TTA flip (vs B)", 1.60, 0.65, 1.45, 3.32), ("TTA + pasca-proses (vs B)", 0.95, 1.10, -0.16, 3.66),
       ("Ensemble 3 seed (vs B)", None, 6.49, None, 7.48),
       ("Augmentasi P6a (vs B)", 5.23, 13.57, 2.90, 9.54), ("+ CLAHE / P6b (vs P6a)", -1.77, 1.68, -3.22, -5.02),
       ("Deep supervision H-DS (vs P6a)", 0.73, 0.40, 1.50, -1.98), ("+ head tepi H-DSE (vs P6a)", 1.96, 2.00, 1.30, -1.31),
       ("Attention gate N-AG (vs dasar)", -0.89, -2.41, -0.33, 1.45), ("ASPP ringan N-ASPP (vs dasar)", 2.09, -0.76, -0.53, -0.63),
       ("AG + ASPP N-AGA (vs dasar)", -0.16, 0.50, -1.14, 0.72)]
fig, axes = plt.subplots(1, 2, figsize=(W, H), sharey=True)
yy = np.arange(len(ABL))[::-1]
for a, ci, ttl in ((axes[0], 1, "Uji BUSI (internal)"), (axes[1], 2, "BUS-BRA (eksternal)")):
    for off, mi, lab, colr in ((0.2, 0, "UNeXt", "#1f5fa8"), (-0.2, 2, "Rolling-UNet-S", RED)):
        vals = [r[ci + mi] for r in ABL]
        v_ = np.array([np.nan if v is None else v for v in vals], dtype=float)
        a.barh(yy + off, np.nan_to_num(v_), 0.38, color=colr, alpha=0.85, label=lab)
        for y__, v in zip(yy + off, v_):
            if not np.isnan(v): a.text(v + (0.15 if v >= 0 else -0.15), y__, com(v, 1), va="center", ha="left" if v >= 0 else "right", fontsize=7.8)
            else: a.text(0.15, y__, "– (tidak sah di BUSI)", va="center", fontsize=7.5, color=GREY)
    a.axvline(0, color="k", lw=0.8); a.set_title(ttl); a.set_xlabel("Δ Dice (poin)"); a.grid(axis="x", alpha=0.3)
    a.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}".replace(".", ",").replace("-", "−")))
    lo, hi = a.get_xlim(); a.set_xlim(lo - 0.8, hi + 0.8)
axes[0].set_yticks(yy); axes[0].set_yticklabels([r[0] for r in ABL], fontsize=9)
axes[1].legend(frameon=False, loc="lower right")
for sep in (6.5, 4.5, 2.5): [a.axhline(sep, color="#bbbbbb", lw=0.6, ls=":") for a in axes]
plt.tight_layout(); save(fig, "det_ablasi.png")

json.dump(ANG, open(os.path.join(VIS, "det_angka.json"), "w"), indent=1, default=float)
print(json.dumps({k: v for k, v in ANG.items() if k in ("ncc", "conv", "loss", "pp")}, default=float)[:1500])
