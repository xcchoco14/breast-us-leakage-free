"""Gambar proses paper."""
import os, sys, json, math
import numpy as np, cv2
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
import torch, torch.nn.functional as F
from scipy import ndimage as ndi

HERE = os.path.dirname(os.path.abspath(__file__)); LOK = os.path.join(os.path.dirname(HERE), "code")
P1 = os.path.join(LOK, "input", "part1-data-duplikat-split-pustaka"); sys.path[:0] = [LOK, P1]
import usg_torch as T, usg_plus as X, usg_np as U
OUT = os.path.join(HERE, "figures_png"); VIS = os.path.join(HERE, "data"); os.makedirs(OUT, exist_ok=True)
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman"], "mathtext.fontset": "stix", "font.size": 7.5,
                     "axes.titlesize": 7.5, "axes.labelsize": 7.5, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.5,
                     "axes.linewidth": 0.5})
TEAL, GREY, BL, RD = "#0E6E8C", "#555555", "#1f5fa8", "#c0392b"
W = 6.0; N = {}
neg = lambda s: s.replace("-", "−")


def save(fig, n): fig.savefig(os.path.join(OUT, n), dpi=400); plt.close(fig); print("  ", n)


def box_ax(fig, x, y, s, H):
    a = fig.add_axes([x / W, y / H, s / W, s / H]); a.set_xticks([]); a.set_yticks([]); return a


def arr(fig, a, b, H, **k):
    fig.patches.append(FancyArrowPatch((a[0] / W, a[1] / H), (b[0] / W, b[1] / H), transform=fig.transFigure, arrowstyle="-|>",
                                       mutation_scale=7, lw=0.8, color=TEAL, shrinkA=0, shrinkB=0, **k))


def tx(fig, x, y, s, H, **k): return fig.text(x / W, y / H, s, **k)


def ov(im, p, g):
    o = im.astype(float) / 255 * .75; p, g = p.astype(bool), g.astype(bool)
    o[p & g] = [.1, .8, .2]; o[p & ~g] = [.95, .15, .1]; o[~p & g] = [.15, .45, 1]; return o


def load(m, path):
    n = T.build_model(m); n.load_state_dict(torch.load(path, map_location="cpu")); return n.to(dev).eval()


b = np.load(os.path.join(P1, "data", "busi_256.npz")); IM, MK = b["imgs"], b["masks"]
bb = np.load(os.path.join(P1, "data", "busbra_256.npz")); BN = [str(x) for x in bb["names"]]
p6 = lambda m, s: os.path.join(LOK, "output", "P6", "ckpt", f"P6a_{m}_s{s}_best.pt")
NET = load("unext", p6("unext", 41))
NB = load("unext", os.path.join(LOK, "input", "part3-skenario-b-protokol-bersih", "B", "ckpt", "B_unext_s41_best.pt"))
cases = json.load(open(os.path.join(VIS, "pasca_kasus.json")))["cases"]; J = [BN.index(c) for c in cases]
I0, G0 = bb["imgs"][J[0]], bb["masks"][J[0]].astype(np.uint8)
amp = dev.type == "cuda"
q0, q1 = X.predict_prob(NB, bb["imgs"][J], dev, amp=amp); bef, aft = X.binarize(q0, .5, None), X.binarize(q1, .5, "mass")
GTS = bb["masks"][J].astype(np.uint8); mb, ma = X.metrics_fast(bef, GTS), X.metrics_fast(aft, GTS)
A = json.load(open(os.path.join(VIS, "det_angka.json"))); ia, ib, ic = (A["ncc"][k] for k in "abc")

# 1 alur kerja
H = 3.35; s = .86; cx = [.22 + k * 1.2 for k in range(5)]; R1, R2 = 2.17, .42
fig = plt.figure(figsize=(W, H))
torch.manual_seed(3)
xa, ya = X.augment_plus(torch.from_numpy(IM[[3]]).permute(0, 3, 1, 2).float().div(255), torch.from_numpy(MK[[3]]).unsqueeze(1).float())
def cell(r, k, t, c): tx(fig, cx[k] + s / 2, r + s + .05, t, H, ha="center", va="bottom", weight="bold", fontsize=7.5); tx(fig, cx[k] + s / 2, r - .05, c, H, ha="center", va="top", fontsize=6.4, linespacing=1.15)
def tbox(r, k, t, c, fc):
    fig.patches.append(FancyBboxPatch((cx[k] / W, r / H), s / W, s / H, boxstyle="round,pad=0,rounding_size=.01", transform=fig.transFigure, fc=fc, ec=TEAL, lw=.8))
    cell(r, k, t, ""); tx(fig, cx[k] + s / 2, r + s / 2, c, H, ha="center", va="center", fontsize=6.6, linespacing=1.25)
def im(r, k, i, m=None, c="r", **kw):
    a = box_ax(fig, cx[k], r, s, H); a.imshow(i, **kw)
    if m is not None: a.contour(m, [.5], colors=c, linewidths=.7)
    return a
im(R1, 0, IM[3], MK[3]); cell(R1, 0, "BUSI image", "red: lesion mask")
for n, i in enumerate((ia, ib)):
    a = box_ax(fig, cx[1] + n * .44, R1 + .22, .42, H); a.imshow(IM[i]); a.contour(MK[i], [.5], colors="r", linewidths=.5)
cell(R1, 1, "Duplicate audit", f"pair with NCC = {A['ncc']['ab']:.3f}")
tbox(R1, 2, "Curated BUSI", "647 → 534 images\n\ngroup split\n70/10/20\ntrain/val/test", "#EEF3F8")
im(R1, 3, xa[0].permute(1, 2, 0).clamp(0, 1).numpy(), ya[0, 0].numpy()); cell(R1, 3, "Augmentation", "US-realistic (P6a)")
tbox(R1, 4, "Training", "same recipe,\n400 epochs,\n3 seeds\n\ncheckpoint by\nvalidation Dice", "#FFF4DC")
im(R2, 0, I0, G0, "#00e000"); cell(R2, 0, "BUS-BRA image", "green: ground truth")
im(R2, 1, I0); fig.axes[-1].imshow(q0[0].astype(float), cmap="jet", alpha=.5, vmin=0, vmax=1); cell(R2, 1, "Probability map", "blue: 0, red: 1")
im(R2, 2, ov(I0, bef[0], G0)); cell(R2, 2, "Threshold 0.5", f"Dice {mb.dice[0]:.2f}, HD95 {mb.hd95[0]:.0f} px")
im(R2, 3, ov(I0, aft[0], G0)); cell(R2, 3, "TTA + post-proc.", f"Dice {ma.dice[0]:.2f}, HD95 {ma.hd95[0]:.0f} px")
tbox(R2, 4, "Evaluation", "Dice, IoU, HD95,\ntotal failures\n\nBUSI test (internal)\nBUS-BRA (external)", "#E9F5EC")
for r in (R1, R2):
    for k in range(4): arr(fig, (cx[k] + s + .03, r + s / 2), (cx[k + 1] - .03, r + s / 2), H)
yg = 1.76; xe, xp = cx[4] + s / 2, cx[1] + s / 2
for p in (([xe, xe], [R1, yg]), ([xe, xp], [yg, yg])): fig.lines.append(plt.Line2D([v / W for v in p[0]], [v / H for v in p[1]], transform=fig.transFigure, color=TEAL, lw=.8))
arr(fig, (xp, yg), (xp, R2 + s + .2), H); tx(fig, 3.7, yg + .03, "selected checkpoint, no fine-tuning", H, ha="center", va="bottom", fontsize=6.6, style="italic", color=TEAL)
for r, t in ((R1, "TRAINING"), (R2, "TESTING")): tx(fig, .08, r + s / 2, t, H, rotation=90, ha="center", va="center", fontsize=6.6, weight="bold", color=GREY)
save(fig, "proc_workflow.png")

# 2 NCC
H = 2.05; fig = plt.figure(figsize=(W, H)); V = U.signatures(IM[[ia, ib, ic]]).astype(np.float64); s = .82
for k, (i, n) in enumerate(((ia, "A"), (ib, "B"), (ic, "C"))):
    g = cv2.resize(cv2.cvtColor(IM[i], cv2.COLOR_RGB2GRAY), (64, 64), interpolation=cv2.INTER_AREA)
    for r, (m, kw) in enumerate(((IM[i], {}), (g, dict(cmap="gray", vmin=0, vmax=255)))):
        a = box_ax(fig, .28 + k * .88, 1.02 - r * .9, s, H); a.imshow(m, **kw)
        if r == 0: a.set_title(f"Image {n}", weight="bold", pad=3)
        if k == 0: a.set_ylabel(("256 × 256", "64 × 64 grey")[r], fontsize=6.6)
for k, (j, n, c) in enumerate(((1, "B", "#E67E22"), (2, "C", GREY))):
    a = fig.add_axes([(3.36 + k * 1.52) / W, .42 / H, 1.08 / W, 1.08 / H]); a.scatter(V[0], V[j], s=.6, c=c, alpha=.4, lw=0, rasterized=True)
    a.plot([-.05, .05], [-.05, .05], "k--", lw=.5); a.set_xlim(-.05, .05); a.set_ylim(-.05, .05); a.set_xticks([-.04, 0, .04]); a.set_yticks([-.04, 0, .04])
    a.set_xlabel("$v_{A,i}$", labelpad=1); a.set_ylabel(f"$v_{{{n},i}}$", labelpad=0); a.tick_params(length=2, pad=1.5); a.set_title(f"NCC(A, {n}) = {V[0] @ V[j]:.4f}", weight="bold", pad=3)
save(fig, "proc_ncc.png")
Sg = {}
for z in (16, 32, 64, 128, 256):
    v = U.signatures(IM, z); Sg[z] = int(647 - len(np.unique(U.group_by_threshold(v @ v.T, .95))))
N["removed_by_signature"] = Sg

# 3 konvolusi
xin = T.prep(torch.from_numpy(I0[None]).permute(0, 3, 1, 2).contiguous().to(dev)); k = A["conv"]["k"]; r0, c0 = A["conv"]["pos"]
with torch.no_grad(): y1 = NET.encoder1(xin); z1 = NET.ebn1(y1); f1 = F.relu(F.max_pool2d(z1, 2, 2))
P = xin[0, :, r0 - 1:r0 + 2, c0 - 1:c0 + 2].cpu().numpy(); K = NET.encoder1.weight[k].detach().cpu().numpy(); bias = float(NET.encoder1.bias[k])
S3 = (P * K).sum((1, 2)); y = S3.sum() + bias; assert abs(y - float(y1[0, k, r0, c0])) < 1e-4
win = z1[0, k, r0:r0 + 2, c0:c0 + 2].cpu().numpy(); bnp = [float(t[k]) for t in (NET.ebn1.weight, NET.ebn1.bias, NET.ebn1.running_mean, NET.ebn1.running_var)]
N["conv"] = dict(sums=S3.tolist(), bias=bias, y=float(y), bn=bnp, z=float(z1[0, k, r0, c0]), win=win.tolist(), out=float(f1[0, k, r0 // 2, c0 // 2]))
H = 2.75; fig = plt.figure(figsize=(W, H)); s = .95
def grid(x, yy, M, f, cm):
    a = box_ax(fig, x, yy, s, H); v = np.abs(M).max() * 1.8; a.imshow(M, cmap=cm, vmin=-v, vmax=v)
    for (i, j), q in np.ndenumerate(M): a.text(j, i, neg(f"{q:.{f}f}"), ha="center", va="center", fontsize=6.8)
    return a
for c, n in enumerate("RGB"):
    x = .3 + c * 1.12
    a = grid(x, 1.52, P[c], 2, "RdBu_r"); a.set_title(f"{n} channel", weight="bold", pad=3)
    if c == 0: a.set_ylabel("input patch $x$", labelpad=3)
    a = grid(x, .42, K[c], 3, "PuOr")
    if c == 0: a.set_ylabel("trained kernel $w$", labelpad=3)
    tx(fig, x + s / 2, 1.445, "⊙", H, ha="center", va="center", fontsize=9, family="DejaVu Sans")
    tx(fig, x + s / 2, .25, f"Σ = {neg(f'{S3[c]:.4f}')}", H, ha="center", va="center", weight="bold")
a = box_ax(fig, 3.78, 1.42, 1.02, H); a.imshow(I0); a.contour(G0, [.5], colors="#00e000", linewidths=.6); a.add_patch(Rectangle((c0 - 7, r0 - 7), 14, 14, fill=False, ec="r", lw=1)); a.set_title("position in the image", pad=3)
a = box_ax(fig, 4.92, 1.42, 1.02, H); a.imshow(f1[0, k].cpu().numpy(), cmap="magma"); a.plot(c0 // 2, r0 // 2, "c+", ms=6, mew=1.2); a.set_title("feature map (128 × 128)", pad=3)
tx(fig, 3.72, 1.27, f"Sum + bias: y = {y:.4f}\nBatch normalisation: {N['conv']['z']:.4f}\nMax pooling 2 × 2: max({win[0,0]:.3f}, {win[0,1]:.3f}, {win[1,0]:.3f}, {win[1,1]:.3f})\nReLU: output = {N['conv']['out']:.4f}", H, va="top", fontsize=7.4, linespacing=1.6)
save(fig, "proc_conv.png")

# 4 UNeXt
def cap(m, x):
    C = {}; tok = lambda o, h, w, n: n(o).reshape(1, h, w, -1).permute(0, 3, 1, 2).contiguous()
    up = lambda o: F.interpolate(o, scale_factor=(2, 2), mode="bilinear")
    t1 = F.relu(F.max_pool2d(m.ebn1(m.encoder1(x)), 2, 2)); t2 = F.relu(F.max_pool2d(m.ebn2(m.encoder2(t1)), 2, 2)); t3 = F.relu(F.max_pool2d(m.ebn3(m.encoder3(t2)), 2, 2))
    o, h, w = m.patch_embed3(t3)
    for q in m.block1: o = q(o, h, w)
    t4 = tok(o, h, w, m.norm3); o, h, w = m.patch_embed4(t4)
    for q in m.block2: o = q(o, h, w)
    bt = tok(o, h, w, m.norm4); o = F.relu(up(m.dbn1(m.decoder1(bt)))) + t4; h, w = o.shape[2:]; o = o.flatten(2).transpose(1, 2)
    for q in m.dblock1: o = q(o, h, w)
    d1 = tok(o, h, w, m.dnorm3); o = F.relu(up(m.dbn2(m.decoder2(d1)))) + t3; h, w = o.shape[2:]; o = o.flatten(2).transpose(1, 2)
    for q in m.dblock2: o = q(o, h, w)
    d2 = tok(o, h, w, m.dnorm4); d3 = F.relu(up(m.dbn3(m.decoder3(d2)))) + t2; d4 = F.relu(up(m.dbn4(m.decoder4(d3)))) + t1; d5 = F.relu(up(m.decoder5(d4)))
    return dict(E1=t1, E2=t2, E3=t3, T4=t4, Bottleneck=bt, D1=d1, D2=d2, D3=d3, D4=d4, D5=d5), m.final(d5)
with torch.no_grad(): C, lg = cap(NET, xin); assert torch.allclose(lg, NET(xin), atol=1e-4)
pr = torch.sigmoid(lg)[0, 0].cpu().numpy(); H = 2.55; fig = plt.figure(figsize=(W, H)); s = .68
D = dict(E1="Conv, BN,\npool, ReLU", E2="Conv, BN,\npool, ReLU", E3="Conv, BN,\npool, ReLU", T4="patch embed.,\nshifted MLP", Bottleneck="patch embed.,\nshifted MLP",
         D1="Conv, up, + T4,\nshifted MLP", D2="Conv, up, + E3,\nshifted MLP", D3="Conv, up,\n+ E2", D4="Conv, up,\n+ E1", D5="Conv, up", P="Conv 1 × 1,\nsigmoid", M="p > 0.5")
def pan(x, yy, key):
    a = box_ax(fig, x, yy, s, H)
    if key == "Input": a.imshow(I0); sh = "3 × 256 × 256"
    elif key == "P": a.imshow(pr, cmap="jet", vmin=0, vmax=1); sh = "1 × 256 × 256"
    elif key == "M": a.imshow(I0); a.contour(pr > .5, [.5], colors="r", linewidths=.7); a.contour(G0, [.5], colors="#00e000", linewidths=.6); sh = "1 × 256 × 256"
    else: t = C[key][0].float().cpu().numpy(); a.imshow(np.abs(t).mean(0), cmap="magma"); sh = " × ".join(map(str, t.shape))
    a.set_title(dict(P="Probability", M="Mask").get(key, key), weight="bold", pad=9.5); tx(fig, x + s / 2, yy + s + .02, sh, H, ha="center", va="bottom", fontsize=6.3)
    tx(fig, x + s / 2, yy - .04, D.get(key, ""), H, ha="center", va="top", fontsize=6.2, linespacing=1.1)
xt = [.03 + i * .985 for i in range(6)]; xb = [.03 + i * .8208 for i in range(7)]; yt, yb = 1.58, .3
for x, q in zip(xt, ("Input", "E1", "E2", "E3", "T4", "Bottleneck")): pan(x, yt, q)
for x, q in zip(xb, ("M", "P", "D5", "D4", "D3", "D2", "D1")): pan(x, yb, q)
for i in range(5): arr(fig, (xt[i] + s + .03, yt + s / 2), (xt[i + 1] - .03, yt + s / 2), H)
for i in range(6): arr(fig, (xb[i + 1] - .01, yb + s / 2), (xb[i] + s + .01, yb + s / 2), H)
arr(fig, (xt[5] + s + .04, yt + s / 2), (xb[6] + s + .04, yb + s / 2), H, connectionstyle="arc3,rad=-0.22")
save(fig, "proc_unext.png")

# 5 MLP
H = 1.95; fig = plt.figure(figsize=(W, H)); col = plt.cm.tab10(np.arange(10))
for q, (sh, gr, circ, t) in enumerate((([-2, -2, -1, -1, 0, 0, 1, 1, 2, 2], [0, 0, 1, 1, 2, 2, 3, 3, 4, 4], False, "(a) UNeXt: five channel groups, zero padding"),
                                       (list(range(10)), list(range(10)), True, "(b) Rolling-UNet: one shift per channel, circular"))):
    a = fig.add_axes([(.02 + q * 3) / W, .02, 2.9 / W, .88])
    for r, z in enumerate(sh):
        for c in range(8):
            o = (c - z) % 8 if circ else c - z; ok = 0 <= o < 8
            a.add_patch(Rectangle((c, -r), .94, .88, fc=col[gr[r]] if ok else "#e8e8e8", alpha=.55 if ok else 1, ec="none")); a.text(c + .47, -r + .42, str(o) if ok else "pad", ha="center", va="center", fontsize=6.6 if ok else 5.8, color="k" if ok else GREY)
        a.text(-.2, -r + .42, f"channel {r + 1}: {neg(f'{z:+d}') if z else '0'}", ha="right", va="center", fontsize=6.4)
    a.set_xlim(-2.6, 8.1); a.set_ylim(-9.1, 1); a.axis("off"); a.set_title(t, weight="bold", pad=1)
save(fig, "proc_mlp.png")

# 6 pelatihan
RJ = json.load(open(os.path.join(LOK, "output", "P6", "results", "P6a_unext_s41.json"))); h = RJ["history"]; vi = np.array(json.load(open(os.path.join(P1, "data", "splits.json")))["B"]["41"]["val"])
with torch.no_grad(): L = NET(T.prep(torch.from_numpy(IM[vi]).permute(0, 3, 1, 2).contiguous().to(dev)))[:, 0].float().cpu()
pv = torch.sigmoid(L).numpy(); dv = [U.dice_iou(p > .5, g)[0] for p, g in zip(pv, MK[vi])]; jv = int(np.argsort(dv)[len(dv) // 2]); Y = MK[vi][jv].astype(float)
bm = F.binary_cross_entropy_with_logits(L[jv], torch.from_numpy(Y).float(), reduction="none").numpy(); p_ = pv[jv]; ds = 2 * (p_ * Y).sum() / (p_.sum() + Y.sum())
N["loss"] = dict(bce=float(bm.mean()), dice=float(ds), loss=float(.5 * bm.mean() + 1 - ds), best_epoch=RJ["best_epoch"], best=100 * RJ["best_val"]["dice"])
H = 1.95; fig = plt.figure(figsize=(W, H)); ep = np.arange(1, 401)
a2 = fig.add_axes([.42 / W, 1.2 / H, 2.4 / W, .66 / H]); a = fig.add_axes([.42 / W, .36 / H, 2.4 / W, .76 / H])
a2.plot(ep, [100 * q["val_dice"] for q in h], c=RD, lw=.6); a2.set_ylim(0, 90); a2.set_yticks([0, 40, 80]); a2.set_ylabel("val. Dice (%)", labelpad=3); a2.set_xticklabels([])
a.plot(ep, [q["train_loss"] for q in h], c=BL, lw=.8, label="training"); a.plot(ep, [q["val_loss"] for q in h], c="#E67E22", lw=.6, label="validation")
a.set_ylim(0, 1.2); a.set_yticks([0, .5, 1]); a.set_ylabel("loss", labelpad=3); a.set_xlabel("epoch", labelpad=1); a.legend(frameon=False, ncol=2, loc="upper right")
for q in (a, a2): q.set_xlim(0, 400); q.axvline(RJ["best_epoch"], c=GREY, ls="--", lw=.7); q.tick_params(length=2, pad=1.5)
a2.text(RJ["best_epoch"] + 6, 8, f"selected epoch {RJ['best_epoch']}", fontsize=6.5, color=GREY)
for c, (m, t, kw) in enumerate(((IM[vi][jv], "Image and mask", {}), (p_, "Probability", dict(cmap="jet", vmin=0, vmax=1)), (bm, "Per-pixel BCE", dict(cmap="magma")))):
    q = box_ax(fig, 3.1 + c * .97, .5, .92, H); q.imshow(m, **kw); q.set_title(t, weight="bold", pad=3)
    if c == 0: q.contour(Y, [.5], colors="#00e000", linewidths=.7)
save(fig, "proc_training.png")

# 7 pasca-proses
pt = q1[0].astype(np.float32); lb, nc = ndi.label(pt > .5); ms = ndi.sum(pt, lb, np.arange(1, nc + 1)); ar_ = ndi.sum(lb > 0, lb, np.arange(1, nc + 1)); kp = int(np.argmax(ms)) + 1
N["pp"] = dict(n=int(nc), area=ar_.tolist(), mass=ms.tolist(), d0=float(mb.dice[0]), d1=float(ma.dice[0]), h0=float(mb.hd95[0]), h1=float(ma.hd95[0]))
H = 1.55; s = 1.08; fig = plt.figure(figsize=(W, H)); rgb = np.zeros((256, 256, 3))
for i in range(1, nc + 1): rgb[lb == i] = (.2, .6, 1) if i == kp else (1, .45, .1)
for c, (m, t, kw) in enumerate(((q0[0].astype(float), "(a) Single prediction", dict(cmap="jet", vmin=0, vmax=1)), (pt, "(b) Flip TTA", dict(cmap="jet", vmin=0, vmax=1)), (rgb, f"(c) {nc} components", {}),
                                (lb == kp, "(d) Largest mass", dict(cmap="gray")), (ov(I0, aft[0], G0), "(e) Final mask", {}))):
    a = box_ax(fig, .06 + c * 1.2, .22, s, H); a.imshow(m, interpolation="nearest", **kw); a.set_title(t, weight="bold", pad=3)
    if c: arr(fig, (.06 + c * 1.2 - .11, .76), (.06 + c * 1.2 - .01, .76), H)
save(fig, "proc_postproc.png")

# 8 ensemble
EJ = json.load(open(os.path.join(VIS, "ens_angka.json"))); j = BN.index(EJ["kasus"]); im_, g_ = bb["imgs"][j], bb["masks"][j].astype(np.uint8); pe = []
for sd in (41, 1029, 3407): pe.append(X.predict_prob(load("rolling_s", p6("rolling_s", sd)), im_[None], dev, amp=amp)[1][0].astype(np.float32))
mean = np.mean(pe, 0); fin = X.binarize(mean[None], .5, "mass")[0]; H = 2.95; s = .82; fig = plt.figure(figsize=(W, H)); mid = 1.4; ys = [1.98, .99, .02]
dd = [U.dice_iou(X.binarize(p[None], .5, "mass")[0], g_)[0] for p in pe]; de = U.dice_iou(fin, g_)[0]; N["ens_case"] = dict(name=EJ["kasus"], single=dd, ens=de, mean=float(np.mean(dd)))
X0, XB, XP, XM, XT, XF = .03, 1.08, 2.02, 3.5, 4.4, 5.16
XM, XT, XF = 3.36, 4.27, 5.15
a = box_ax(fig, X0, mid - s / 2, s, H); a.imshow(im_); a.contour(g_, [.5], colors="#00e000", linewidths=.7); a.set_title("Test image", weight="bold", pad=3)
for i, sd in enumerate((41, 1029, 3407)):
    yc = ys[i] + s / 2; fig.patches.append(FancyBboxPatch((XB / W, (yc - .25) / H), .74 / W, .5 / H, boxstyle="round,pad=0,rounding_size=.008", transform=fig.transFigure, fc="#FFF4DC", ec=TEAL, lw=.7))
    tx(fig, XB + .37, yc, f"Seed {sd}\n+ flip TTA", H, ha="center", va="center", fontsize=7); a = box_ax(fig, XP, ys[i], s, H); a.imshow(pe[i], cmap="jet", vmin=0, vmax=1)
    if i == 0: a.set_title("Probability", weight="bold", pad=3)
    tx(fig, XP + s + .04, yc + (.3, .08, -.3)[i], f"Dice {dd[i]:.2f}", H, va="center", fontsize=6.8, color=RD if dd[i] < .5 else "k")
    arr(fig, (X0 + s + .02, mid), (XB - .02, yc), H); arr(fig, (XB + .76, yc), (XP - .02, yc), H); arr(fig, (XP + s + .03, yc), (XM - .02, mid + (.15, 0, -.15)[i]), H)
for x, m, t, kw in ((XM, mean, "Mean", dict(cmap="jet", vmin=0, vmax=1)), (XT, mean > .5, "Mean > 0.5", dict(cmap="gray")), (XF, ov(im_, fin, g_), "Post-processed", {})):
    a = box_ax(fig, x, mid - s / 2, s, H); a.imshow(m, **kw); a.set_title(t, weight="bold", pad=3)
arr(fig, (XM + s + .01, mid), (XT - .01, mid), H); arr(fig, (XT + s + .01, mid), (XF - .01, mid), H); tx(fig, XF + s / 2, mid - s / 2 - .05, f"Dice {de:.2f}", H, ha="center", va="top", weight="bold", color="#1E7B3C")
save(fig, "proc_ensemble.png")

# 9 sebelum/sesudah
s = 1.12; H = 3 * 1.17 + .22; fig = plt.figure(figsize=(W, H))
for c in range(4):
    for r, (m, q) in enumerate(((None, None), (bef, mb), (aft, ma))):
        a = box_ax(fig, .55 + c * 1.2, H - .2 - (r + 1) * 1.17 + .03, s, H)
        if r == 0: a.imshow(bb["imgs"][J[c]]); a.contour(GTS[c], [.5], colors="#00e000", linewidths=.7); a.set_title(f"Case {c + 1}", weight="bold", pad=3)
        else: a.imshow(ov(bb["imgs"][J[c]], m[c], GTS[c])); a.text(5, 250, f"Dice {q.dice[c]:.2f}\nHD95 {q.hd95[c]:.0f} px", color="w", fontsize=6.6, va="bottom", weight="bold")
        if c == 0: a.set_ylabel(("Ground truth", "Before\n(threshold 0.5)", "After\n(TTA + post-proc.)")[r], fontsize=7)
N["cases"] = dict(names=cases, d0=mb.dice.tolist(), d1=ma.dice.tolist(), h0=mb.hd95.tolist(), h1=ma.hd95.tolist()); save(fig, "proc_before_after.png")

# 10 ablasi (angka ensemble dibetulkan: TTA+PP)
AB = [("Flip TTA (vs. B)", 1.60, .65, 1.45, 3.32), ("TTA + post-processing (vs. B)", .95, 1.10, -.16, 3.66), ("3-seed ensemble (vs. TTA + PP)", None, 59.072 - 54.773, None, 69.959 - 63.597),
      ("US-realistic augmentation P6a (vs. B)", 5.23, 13.57, 2.90, 9.54), ("CLAHE, P6b (vs. P6a)", -1.77, 1.68, -3.22, -5.02), ("Deep supervision, H-DS (vs. P6a)", .73, .40, 1.50, -1.98),
      ("DS + edge head, H-DSE (vs. P6a)", 1.96, 2.0, 1.30, -1.31), ("Attention gates, N-AG (vs. head)", -.89, -2.41, -.33, 1.45), ("Lite ASPP, N-ASPP (vs. head)", 2.09, -.76, -.53, -.63), ("AG + ASPP, N-AGA (vs. head)", -.16, .50, -1.14, .72)]
H = 3.2; fig, ax = plt.subplots(1, 2, figsize=(W, H), sharey=True); yy = np.arange(10)[::-1]
for a, o, t, lim in ((ax[0], 1, "BUSI test (internal)", (-5, 7)), (ax[1], 2, "BUS-BRA (external)", (-8, 17))):
    for off, m, n, c in ((.19, 0, "UNeXt", BL), (-.19, 2, "Rolling-UNet-S", RD)):
        for y0, r in zip(yy, AB):
            v = r[o + m]
            if v is None: continue
            a.barh(y0 + off, v, .36, color=c, alpha=.85, label=n if y0 == 9 else None); a.text(v + (.15 if v >= 0 else -.15) * (lim[1] - lim[0]) / 12, y0 + off, neg(f"{v:+.1f}"), va="center", ha="left" if v >= 0 else "right", fontsize=6)
    a.axvline(0, c="k", lw=.5); a.set_xlim(*lim); a.set_title(t, weight="bold"); a.set_xlabel("change in Dice (points)"); a.tick_params(length=2); a.grid(axis="x", lw=.25, alpha=.6); a.set_axisbelow(True)
    for z in (6.5, 4.5, 2.5): a.axhline(z, c="#aaa", lw=.4, ls=":")
ax[0].text(.2, 7, "not valid on BUSI", fontsize=6, va="center", color=GREY); ax[0].set_yticks(yy); ax[0].set_yticklabels([r[0] for r in AB], fontsize=6.8); ax[1].legend(frameon=False, loc="lower right"); plt.tight_layout(w_pad=.4); save(fig, "proc_ablation.png")
json.dump(N, open(os.path.join(OUT, "proc_numbers.json"), "w"), indent=1); print(json.dumps(N)[:3000])
