"""Gambar utama paper."""
import os, sys, json, glob
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

HERE = os.path.dirname(os.path.abspath(__file__))
LOK = os.path.join(os.path.dirname(HERE), "code")
P1 = os.path.join(LOK, "input", "part1-data-duplikat-split-pustaka")
OUTL = os.path.join(LOK, "output")
LANG = os.environ.get("PAPER_LANG", "en")
FIG = os.path.join(HERE, "figures" if LANG == "en" else "figures_id"); os.makedirs(FIG, exist_ok=True)
sys.path[:0] = [LOK, P1]

plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"], "font.size": 8,
                     "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7, "xtick.labelsize": 7,
                     "ytick.labelsize": 7, "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})
C_UN, C_RO = "#1f5fa8", "#c0392b"
MOD = {"unext": "UNeXt", "rolling_s": "Rolling-UNet-S"}
BASE = {"unext": "H-DS", "rolling_s": "H-DSE"}


# terjemahan untuk PAPER_LANG=id
ID_FULL = {
    "benign + malignant\nNCC duplicate audit\n(64×64, grey)": "jinak + ganas\naudit duplikat NCC\n(64×64, abu-abu)",
    "random 80/20 × 3\nval = test (paper)\n→ leaky estimate": "acak 80/20 × 3\nval = uji (paper)\n→ estimasi bocor",
    "Curated BUSI (534)\ngroup split 70/10/20\nselect on val Dice": "BUSI terkurasi (534)\nsplit grup 70/10/20\npilih dari Dice val",
    "B checkpoints\n→ BUS-BRA (1,875)\nno fine-tuning": "checkpoint B\n→ BUS-BRA (1.875)\ntanpa fine-tuning",
    "TTA, post-proc.,\n3-seed ensemble": "TTA, pasca-proses,\nensemble 3 seed",
    "US-realistic aug.\n(P6a), + CLAHE (P6b)": "aug. realistis USG\n(P6a), + CLAHE (P6b)",
    "deep supervision,\n+ edge head": "deep supervision,\n+ head tepi",
    "attention gates,\nlite ASPP": "attention gate,\nASPP ringan",
    "A\nleaky": "A\nbocor", "B\nclean": "B\nbersih", "C\nexternal": "C\neksternal",
    "drop\n0.95": "buang\n0,95", "group\n0.90": "grup\n0,90", "benign": "jinak", "malignant": "ganas", "original": "asli",
    "encoder": "encoder", "decoder": "decoder",
}
ID_PHRASE = [
    ("Improvements on protocol B/C; every choice made on BUSI validation Dice only",
     "Perbaikan pada protokol B/C; setiap pilihan hanya dari Dice validasi BUSI"),
    ("Domain gap: Dice BUSI test − Dice BUS-BRA (points)", "Celah domain: Dice uji BUSI − Dice BUS-BRA (poin)"),
    ("Total failures on BUS-BRA (% images, Dice < 0.1)", "Gagal total di BUS-BRA (% citra, Dice < 0,1)"),
    ("zero-init → identity at epoch 0", "init nol → identitas pada epoch 0"),
    ("A − B: leakage inflation (G1)", "A − B: inflasi akibat kebocoran (G1)"),
    ("B − C: domain-shift gap (G2)", "B − C: celah akibat domain shift (G2)"),
    ("published variant (Step 5)", "model terpublikasi (Langkah 5)"), ("stepwise path (Steps 3–4)", "jalur bertahap (Langkah 3–4)"),
    ("Dice (%), mean ± SD of 3 seeds", "Dice (%), rerata ± SD 3 seed"), ("parameters (M, log scale)", "parameter (M, skala log)"),
    ("images in a duplicate group", "citra dalam grup duplikat"), ("redundant images (removed)", "citra redundan (dibuang)"),
    ("BUSI test (internal)", "Uji BUSI (internal)"), ("BUS-BRA (external)", "BUS-BRA (eksternal)"),
    ("BUS-BRA image + GT", "Citra BUS-BRA + GT"), ("gate value (0–2)", "nilai gerbang (0–2)"),
    ("% of BUSI (n = 647)", "% dari BUSI (n = 647)"), ("NCC threshold", "ambang NCC"), ("reference (P6a)", "rujukan (P6a)"),
    ("A · Reproduction", "A · Reproduksi"), ("B · Clean protocol", "B · Protokol bersih"), ("C · External", "C · Eksternal"),
    ("Published variants", "Model terpublikasi"), ("Training data", "Data latih"), ("Inference", "Inferensi"),
    ("U-KAN, CMUNeXt,\nMK-UNet, LV-UNet", "U-KAN, CMUNeXt,\nMK-UNet, LV-UNet"), ("dilations", "dilasi"),
    ("lite ASPP", "ASPP ringan"), (" at init", " saat init"), ("P6a draw", "P6a sampel"),
]


def _id_text(s):
    import re
    if s in ID_FULL: return ID_FULL[s]
    for a, b in ID_PHRASE: s = s.replace(a, b)
    return re.sub(r"(?<=\d)\.(?=\d)", ",", s)


def localize(fig):
    """Terjemahkan semua teks gambar ke bahasa Indonesia"""
    import re
    from matplotlib.text import Text
    fig.canvas.draw()
    ticks = set()
    for ax in fig.axes:
        for axis, lim in ((ax.xaxis, ax.get_xlim), (ax.yaxis, ax.get_ylim)):
            labs = [t.get_text() for t in axis.get_ticklabels()]
            ticks |= {id(t) for t in axis.get_ticklabels()} | {id(t) for t in axis.get_ticklabels(minor=True)}
            new = [_id_text(l) for l in labs]
            if new != labs:
                l0 = lim(); locs = axis.get_ticklocs()
                axis.set_ticks(locs); axis.set_ticklabels(new)
                (ax.set_xlim if axis is ax.xaxis else ax.set_ylim)(l0)
    for t in fig.findobj(Text):
        if id(t) not in ticks and t.get_text(): t.set_text(_id_text(t.get_text()))


def save(fig, name):
    if LANG == "id": localize(fig)
    fig.savefig(os.path.join(FIG, name), bbox_inches="tight", pad_inches=0.02)
    os.makedirs(os.path.join(HERE, "sumber", "preview"), exist_ok=True)
    pv = name.replace(".pdf", ".png" if LANG == "en" else "_id.png")
    fig.savefig(os.path.join(HERE, "sumber", "preview", pv), bbox_inches="tight", dpi=170)
    plt.close(fig); print("  ", name)


# 1. protokol & tahapan
def fig_protocol():
    fig, ax = plt.subplots(figsize=(7.16, 2.55)); ax.set_xlim(0, 100); ax.set_ylim(0, 36); ax.axis("off")
    def box(x, y, w, h, title, body, fc):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.2", fc=fc, ec="#333", lw=0.6))
        ax.text(x + w / 2, y + h - 2.2, title, ha="center", va="top", fontsize=7.5, weight="bold")
        ax.text(x + w / 2, y + h - 6.2, body, ha="center", va="top", fontsize=6.3, linespacing=1.25)
    def arrow(x0, y0, x1, y1):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=7, lw=0.7, color="#333"))
    box(0, 19, 22, 16, "BUSI (647)", "benign + malignant\nNCC duplicate audit\n(64×64, grey)", "#e8f1f8")
    box(26, 19, 22, 16, "A · Reproduction", "random 80/20 × 3\nval = test (paper)\n→ leaky estimate", "#fdecea")
    box(52, 19, 22, 16, "B · Clean protocol", "Curated BUSI (534)\ngroup split 70/10/20\nselect on val Dice", "#e9f5ec")
    box(78, 19, 22, 16, "C · External", "B checkpoints\n→ BUS-BRA (1,875)\nno fine-tuning", "#fff4dc")
    arrow(22.6, 27, 25.4, 27); arrow(48.6, 27, 51.4, 27); arrow(74.6, 27, 77.4, 27)
    ax.text(37, 17.2, "A − B: leakage inflation (G1)", ha="center", fontsize=6.3, style="italic")
    ax.text(76, 17.2, "B − C: domain-shift gap (G2)", ha="center", fontsize=6.3, style="italic")
    stages = [("Inference", "TTA, post-proc.,\n3-seed ensemble"), ("Training data", "US-realistic aug.\n(P6a), + CLAHE (P6b)"),
              ("Head", "deep supervision,\n+ edge head"), ("Neck", "attention gates,\nlite ASPP"),
              ("Published variants", "U-KAN, CMUNeXt,\nMK-UNet, LV-UNet")]
    for k, (t, b) in enumerate(stages):
        x = 1 + k * 20
        box(x, 1, 17.6, 12.5, t, b, "#f2f2f2" if k < 4 else "#ece6f5")
        if k: arrow(x - 2.1, 7, x - 0.3, 7)
    ax.text(50, 15.0, "Improvements on protocol B/C; every choice made on BUSI validation Dice only",
            ha="center", fontsize=6.5, weight="bold")
    save(fig, "fig_protocol.pdf")


# 2. duplikat
def fig_duplicates():
    import usg_np as U
    b = np.load(os.path.join(P1, "data", "busi_256.npz")); imgs, masks = b["imgs"], b["masks"]
    S = U.ncc_matrix(U.signatures(imgs)); np.fill_diagonal(S, -1)
    thr = np.array([0.80, 0.85, 0.90, 0.95, 0.98, 0.99]); pct = [62.91, 51.00, 39.88, 31.99, 17.93, 9.89]
    red = [327, 223, 144, 113, 63, 34]
    fig = plt.figure(figsize=(7.16, 2.1)); gs = fig.add_gridspec(2, 7, width_ratios=[2.6, 1, 1, 1, 1, 1, 1], wspace=0.06, hspace=0.12)
    a = fig.add_subplot(gs[:, 0])
    a.plot(thr, pct, "o-", color=C_UN, ms=3, lw=1, label="images in a duplicate group")
    a.plot(thr, np.array(red) / 647 * 100, "s--", color=C_RO, ms=3, lw=1, label="redundant images (removed)")
    a.axvline(0.95, color="k", lw=0.6, ls=":"); a.axvline(0.90, color="grey", lw=0.6, ls=":")
    a.text(0.951, 66, "drop\n0.95", fontsize=6); a.text(0.901, 66, "group\n0.90", fontsize=6, color="grey")
    a.set_xlabel("NCC threshold"); a.set_ylabel("% of BUSI (n = 647)"); a.legend(frameon=False, loc="upper right", bbox_to_anchor=(1.0, 0.93 if LANG == "en" else 0.84)); a.set_ylim(0, 75)
    iu = np.triu_indices(len(S), 1); order = np.argsort(-S[iu])
    pairs, used = [], set()
    for o in order:
        i, j = iu[0][o], iu[1][o]
        if S[i, j] < 0.95: break
        if i in used or j in used or S[i, j] > 0.999: continue
        mi, mj = masks[i] > 0, masks[j] > 0
        if b["cls"][i] != b["cls"][j] or 2 * (mi & mj).sum() / (mi.sum() + mj.sum() + 1) < 0.6:
            pairs.append((i, j, S[i, j])); used |= {i, j}
        if len(pairs) == 3: break
    for k, (i, j, s) in enumerate(pairs):
        for r, idx in enumerate((i, j)):
            a = fig.add_subplot(gs[r, 1 + 2 * k: 3 + 2 * k]); a.imshow(imgs[idx]); a.contour(masks[idx], [0.5], colors="r", linewidths=0.6)
            a.set_xticks([]); a.set_yticks([])
            for sp in a.spines.values(): sp.set_visible(False)
            a.text(6, 244, ("benign", "malignant")[int(b["cls"][idx])], color="w", fontsize=6)
            if r == 0: a.set_title(f"NCC = {s:.3f}", fontsize=6.5, pad=2)
    save(fig, "fig_duplicates.pdf")


# 3. A/B/C
def fig_abc():
    d = {"unext": dict(Dice=[75.28, 66.18, 53.67], sd=[0.66, 3.72, 1.03], HD=[35.50, 56.80, 74.16], hsd=[1.97, 4.01, 6.90]),
         "rolling_s": dict(Dice=[78.69, 70.45, 59.94], sd=[1.21, 3.82, 4.11], HD=[30.36, 42.58, 58.21], hsd=[5.47, 7.04, 14.56])}
    fig, axes = plt.subplots(1, 2, figsize=(3.5, 1.7)); x = np.arange(3); w = 0.38
    for a, (k, ks, lab) in zip(axes, (("Dice", "sd", "Dice (%)"), ("HD95", "hsd", "HD95 (px)"))):
        for i, (m, c) in enumerate((("unext", C_UN), ("rolling_s", C_RO))):
            v = d[m]["Dice" if k == "Dice" else "HD"]
            a.bar(x + (i - 0.5) * w, v, w, yerr=d[m][ks], capsize=1.5, color=c, alpha=0.85, label=MOD[m], error_kw=dict(lw=0.6))
        a.set_xticks(x); a.set_xticklabels(["A\nleaky", "B\nclean", "C\nexternal"]); a.set_ylabel(lab)
    axes[0].set_ylim(40, 85); axes[0].legend(frameon=False, fontsize=6, loc="upper right")
    plt.tight_layout(w_pad=0.6); save(fig, "fig_abc.pdf")


# 4. progresi
STAGE = [("B", "B"), ("P6a", "P6a"), ("P6b", "P6b"), ("H-DS", "H-DS"), ("H-DSE", "H-DSE"),
         ("N-AG", "N-AG"), ("N-ASPP", "N-ASPP"), ("N-AGA", "N-AGA")]


def fig_progression():
    T = pd.read_csv(os.path.join(OUTL, "analisis", "tabel_progresi.csv"))
    def num(s): return float(str(s).split("±")[0]) if str(s) not in ("–", "nan") else np.nan
    def sd(s): return float(str(s).split("±")[1]) if "±" in str(s) else 0
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.05), sharey=True)
    for a, (col, title) in zip(axes, (("BUSI test Dice", "BUSI test (internal)"), ("BUS-BRA Dice", "BUS-BRA (external)"))):
        for m, c, off in (("UNeXt", C_UN, -0.12), ("Rolling-UNet-S", C_RO, 0.12)):
            sub = T[(T.Model == m) & ~T.Konfigurasi.str.startswith("A")]
            labs = [k.split(" ·")[0] for k in sub.Konfigurasi]
            x = np.arange(len(labs))
            a.errorbar(x + off, [num(v) for v in sub[col]], yerr=[sd(v) for v in sub[col]], fmt="o", ms=3.5, color=c,
                       capsize=1.5, elinewidth=0.6, label=m)
        a.set_xticks(x); a.set_xticklabels(["B" if l == "B" else l for l in labs], rotation=0); a.set_title(title)
        a.grid(axis="y", lw=0.3, alpha=0.5)
    axes[0].set_ylabel("Dice (%), mean ± SD of 3 seeds"); axes[0].legend(frameon=False, loc="lower right")
    plt.tight_layout(w_pad=0.5); save(fig, "fig_progression.pdf")


def fig_failure_gap():
    T = pd.read_csv(os.path.join(OUTL, "analisis", "tabel_progresi.csv"))
    T = T[~T.Konfigurasi.str.startswith("A")]
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 1.85))
    for m, c, off in (("UNeXt", C_UN, -0.2), ("Rolling-UNet-S", C_RO, 0.2)):
        sub = T[T.Model == m]; labs = [k.split(" ·")[0] for k in sub.Konfigurasi]; x = np.arange(len(labs))
        axes[0].bar(x + off, sub["Celah domain"].astype(float), 0.4, color=c, alpha=0.85, label=m)
        axes[1].bar(x + off, sub["BUS-BRA gagal %"].astype(float), 0.4, color=c, alpha=0.85, label=m)
    for a, t in zip(axes, ("Domain gap: Dice BUSI test − Dice BUS-BRA (points)", "Total failures on BUS-BRA (% images, Dice < 0.1)")):
        a.set_xticks(x); a.set_xticklabels(labs); a.set_title(t); a.grid(axis="y", lw=0.3, alpha=0.5)
    axes[0].legend(frameon=False); plt.tight_layout(w_pad=0.8); save(fig, "fig_gap_failure.pdf")


# 5. augmentasi
def fig_augmentation():
    import torch, usg_plus as X
    b = np.load(os.path.join(P1, "data", "busi_256.npz")); idx = [3, 120, 455, 600]
    torch.manual_seed(3)
    xs = torch.from_numpy(b["imgs"][idx]).permute(0, 3, 1, 2).float().div(255); ys = torch.from_numpy(b["masks"][idx]).unsqueeze(1).float()
    outs = [X.augment_plus(xs, ys) for _ in range(3)]
    fig, ax = plt.subplots(len(idx), 4, figsize=(3.5, 3.5))
    for r in range(len(idx)):
        ax[r, 0].imshow(b["imgs"][idx[r]]); ax[r, 0].contour(b["masks"][idx[r]], [0.5], colors="r", linewidths=0.5)
        for k, (xa, ya) in enumerate(outs, 1):
            ax[r, k].imshow(xa[r].permute(1, 2, 0).clamp(0, 1).numpy()); ax[r, k].contour(ya[r, 0].numpy(), [0.5], colors="r", linewidths=0.5)
    for a in ax.ravel(): a.axis("off")
    ax[0, 0].set_title("original", fontsize=7); [ax[0, k].set_title(f"P6a draw {k}", fontsize=7) for k in (1, 2, 3)]
    plt.subplots_adjust(wspace=0.03, hspace=0.03); save(fig, "fig_augmentation.pdf")


# 6. arsitektur neck
def fig_neck():
    fig, ax = plt.subplots(figsize=(3.5, 2.25)); ax.set_xlim(0, 100); ax.set_ylim(-6, 64); ax.axis("off")
    enc = [(4, 50), (14, 40), (24, 30), (34, 20)]; dec = [(86, 50), (76, 40), (66, 30), (56, 20)]
    for (x, y) in enc: ax.add_patch(FancyBboxPatch((x, y), 8, 8, boxstyle="round,pad=0.2", fc="#dbe8f5", ec="#333", lw=0.5))
    for (x, y) in dec: ax.add_patch(FancyBboxPatch((x, y), 8, 8, boxstyle="round,pad=0.2", fc="#f9e0dc", ec="#333", lw=0.5))
    ax.add_patch(FancyBboxPatch((42, 6), 14, 9, boxstyle="round,pad=0.3", fc="#fff1c9", ec="#b8860b", lw=0.9))
    ax.text(49, 10.5, "lite ASPP", ha="center", va="center", fontsize=6.5, weight="bold")
    ax.add_patch(FancyArrowPatch((38, 20), (44, 15.5), arrowstyle="-|>", mutation_scale=6, lw=0.6))
    ax.add_patch(FancyArrowPatch((54, 15.5), (60, 20), arrowstyle="-|>", mutation_scale=6, lw=0.6))
    for (xe, ye), (xd, yd) in zip(enc, dec):
        ax.add_patch(FancyArrowPatch((xe + 8.5, ye + 4), (xd - 0.5, yd + 4), arrowstyle="-|>", mutation_scale=6, lw=0.5, color="#555"))
        xm = (xe + 8 + xd) / 2
        ax.add_patch(plt.Circle((xm, ye + 4), 2.3, fc="#c8ecd3", ec="#1e7b3c", lw=0.8))
        ax.text(xm, ye + 4, "AG", ha="center", va="center", fontsize=4.8, weight="bold")
    ax.text(8, 61, "encoder", ha="center", fontsize=6.5); ax.text(90, 61, "decoder", ha="center", fontsize=6.5)
    ax.text(50, 0.5, "dilations (1,2,3) UNeXt · (1,2,4) Rolling-UNet-S; zero-init → identity at epoch 0",
            ha="center", fontsize=5.3)
    ax.text(50, -5.5, "AG: skip' = 2σ(ψ(ReLU(BN(W_g g) + BN(W_x x))))·x,  ψ ≡ 0 at init", ha="center", fontsize=5.6)
    save(fig, "fig_neck.pdf")


# 7. kualitatif (CPU)
def fig_qualitative():
    import torch, usg_torch as T, usg_plus as X
    torch.set_num_threads(4); dev = torch.device("cpu")
    bb = np.load(os.path.join(P1, "data", "busbra_256.npz")); IMB, MKB = bb["imgs"], bb["masks"].astype(bool)
    names = [str(n) for n in bb["names"]]
    rng = np.random.default_rng(0); pool = np.sort(rng.choice(len(IMB), 360, replace=False))
    for n in ("bus_0468-l.png", "bus_0303-r.png"):
        if n in names and names.index(n) not in pool: pool = np.append(pool, names.index(n))
    final = {}
    p8 = os.path.join(HERE, "data", "pilihan_p8.json")
    if os.path.exists(p8): final = json.load(open(p8))
    def net_for(cfg, m):
        if cfg == "B":
            n = T.build_model(m); n.load_state_dict(torch.load(os.path.join(LOK, "input", "part3-skenario-b-protokol-bersih", "B", "ckpt", f"B_{m}_s41_best.pt"), map_location="cpu"))
        else:
            n = T.build_model(m); n.load_state_dict(torch.load(os.path.join(OUTL, "P7", "ckpt", f"{cfg}_{m}_s41_best.pt"), map_location="cpu"))
        return n.eval()
    def load_final(m):
        cfg = final.get(m, BASE[m])
        if cfg.startswith("N-"):
            import usg_neck as N
            kw = dict(N_AG=dict(ag=True, aspp=False), N_ASPP=dict(ag=False, aspp=True), N_AGA=dict(ag=True, aspp=True))[cfg.replace("-", "_")]
            return N.load_infer(m, kw, os.path.join(OUTL, "P8", "ckpt", f"{cfg}_{m}_s41_best.pt"), dev).eval(), cfg
        return net_for(cfg, m), cfg
    pred, labs = {}, {}
    for m in MOD:
        for key, (net, cfg) in (("B", (net_for("B", m), "B")), ("F", load_final(m))):
            pr = X.predict_prob(net, IMB[pool], dev, bs=16, amp=False)[0] > 0.5
            pred[(m, key)] = pr; labs[(m, key)] = cfg
    def dice(p, g): return 2 * (p & g).sum() / (p.sum() + g.sum() + 1e-8)
    D = {k: np.array([dice(p, MKB[i]) for p, i in zip(v, pool)]) for k, v in pred.items()}
    gain = (D[("unext", "F")] + D[("rolling_s", "F")]) - (D[("unext", "B")] + D[("rolling_s", "B")])
    sel = [int(np.argmax(gain))]
    good = np.where((D[("unext", "F")] > 0.85) & (D[("rolling_s", "F")] > 0.85))[0]; sel.append(int(good[0]) if len(good) else 0)
    for n in ("bus_0468-l.png", "bus_0303-r.png"):
        if n in names: sel.append(int(np.where(pool == names.index(n))[0][0]))
    fail = np.where((D[("unext", "F")] < 0.1) & (D[("rolling_s", "F")] < 0.1))[0]
    if len(fail): sel.append(int(fail[0]))
    sel = list(dict.fromkeys(sel))[:5]
    cols = [("unext", "B"), ("unext", "F"), ("rolling_s", "B"), ("rolling_s", "F")]
    fig, ax = plt.subplots(len(sel), 5, figsize=(7.16, 1.5 * len(sel)))
    for r, j in enumerate(sel):
        i = pool[j]; im = IMB[i]; g = MKB[i]
        ax[r, 0].imshow(im); ax[r, 0].contour(g, [0.5], colors="#00e000", linewidths=0.6)
        for c, k in enumerate(cols, 1):
            p = pred[k][j]; o = im.astype(float) / 255 * 0.75
            o[p & g] = [0.1, 0.8, 0.2]; o[p & ~g] = [0.95, 0.15, 0.1]; o[~p & g] = [0.15, 0.45, 1.0]
            ax[r, c].imshow(o); ax[r, c].text(5, 18, f"Dice {D[k][j]:.2f}", color="w", fontsize=6.5, weight="bold")
            if r == 0: ax[r, c].set_title(f"{MOD[k[0]]} · {labs[k]}", fontsize=7)
        if r == 0: ax[r, 0].set_title("BUS-BRA image + GT", fontsize=7)
    for a in ax.ravel(): a.axis("off")
    plt.subplots_adjust(wspace=0.03, hspace=0.04); save(fig, "fig_qualitative.pdf")
    json.dump({"cases": [names[pool[j]] for j in sel], "final": {m: labs[(m, "F")] for m in MOD}},
              open(os.path.join(FIG, "fig_qualitative_cases.json"), "w"), indent=1)


# 8. P8 attention (bila ada)
def fig_attention():
    import torch, usg_torch as T, usg_plus as X, usg_neck as N
    cfg = next((c for c in ("N-AG", "N-AGA") if os.path.exists(os.path.join(OUTL, "P8", "ckpt", f"{c}_rolling_s_s41_best.pt"))), None)
    if cfg is None: print("   (belum ada checkpoint attention P8)"); return
    torch.set_num_threads(4); dev = torch.device("cpu")
    bb = np.load(os.path.join(P1, "data", "busbra_256.npz")); names = [str(n) for n in bb["names"]]
    cj = os.path.join(FIG, "fig_qualitative_cases.json")
    cases = json.load(open(cj))["cases"] if os.path.exists(cj) else ["bus_0468-l.png", "bus_0303-r.png"]
    idx = [names.index(c) for c in cases if c in names][:4]
    imgs, gts = bb["imgs"][idx], bb["masks"][idx].astype(bool)
    kw = dict(ag=True, aspp=(cfg == "N-AGA"))
    fig, ax = plt.subplots(2, len(idx), figsize=(7.16, 3.75))
    for r, m in enumerate(MOD):
        net = N.load_infer(m, kw, os.path.join(OUTL, "P8", "ckpt", f"{cfg}_{m}_s41_best.pt"), dev).eval()
        with torch.no_grad():
            _, gates = net(T.prep(torch.from_numpy(imgs).permute(0, 3, 1, 2).contiguous()), return_gates=True)
        g = gates[-1].squeeze(1).float().numpy()
        pr = X.binarize(X.predict_prob(net, imgs, dev, amp=False)[0], 0.5, None).astype(bool)
        for j in range(len(idx)):
            a = ax[r, j]; a.imshow(imgs[j][..., 0], cmap="gray")
            im = a.imshow(g[j], cmap="jet", alpha=0.45, vmin=0, vmax=2, extent=(-0.5, 255.5, 255.5, -0.5), interpolation="bilinear")
            a.contour(gts[j], [0.5], colors="w", linewidths=0.7); a.contour(pr[j], [0.5], colors="m", linewidths=0.7, linestyles="--")
            a.axis("off")
            if j == 0: a.text(-12, 128, f"{MOD[m]} · {cfg}", rotation=90, va="center", ha="right", fontsize=7)
    cb = fig.colorbar(im, ax=ax, fraction=0.015, pad=0.01); cb.set_label("gate value (0–2)", fontsize=7); cb.ax.tick_params(labelsize=6)
    plt.subplots_adjust(wspace=0.03, hspace=0.04); save(fig, "fig_attention.pdf")


def fig_gate_stats():
    import torch, torch.nn.functional as F, usg_torch as T, usg_neck as N
    torch.set_num_threads(4); dev = torch.device("cpu")
    bb = np.load(os.path.join(P1, "data", "busbra_256.npz"))
    idx = np.random.default_rng(1).choice(len(bb["imgs"]), 200, replace=False)
    Xs, Ms = bb["imgs"][idx], bb["masks"][idx] > 0
    rows = []
    for cfg in ("N-AG", "N-AGA"):
        for m in MOD:
            for s in (41, 1029, 3407):
                p = os.path.join(OUTL, "P8", "ckpt", f"{cfg}_{m}_s{s}_best.pt")
                if not os.path.exists(p): continue
                net = N.load_infer(m, dict(ag=True, aspp=(cfg == "N-AGA")), p, dev).eval(); acc = []
                with torch.no_grad():
                    for i in range(0, len(Xs), 25):
                        _, g = net(T.prep(torch.from_numpy(Xs[i:i + 25]).permute(0, 3, 1, 2).contiguous()), return_gates=True)
                        mk = Ms[i:i + 25]; lv = []
                        for gk in g:
                            gu = F.interpolate(gk.float(), size=(256, 256), mode="bilinear", align_corners=False)[:, 0].numpy()
                            lv.append((gu[mk].mean(), gu[~mk].mean()))
                        acc.append(lv)
                a = np.array(acc).mean(0)
                for lvl, (gi, go) in enumerate(a, 1):
                    rows.append(dict(config=cfg, model=MOD[m], seed=s, level=lvl, gate_in=gi, gate_out=go))
    df = pd.DataFrame(rows); df.to_csv(os.path.join(FIG, "gate_stats.csv"), index=False)
    print(df.groupby(["config", "model", "level"])[["gate_in", "gate_out"]].agg(["mean", "min", "max"]).round(2))


# Part 10: pembanding terpublikasi
P10E = os.path.join(OUTL, "P10", "eval")


def p10_points():
    """Titik (params, mean, sd) per himpunan"""
    M = pd.read_csv(os.path.join(P10E, "tabel_utama_P10.csv"))
    pts = [dict(model=r.model, kind="ref" if r.kelompok.startswith("rujukan") else "pub", params=r.params_M,
                test=r.test_Dice, test_sd=r.test_std, bb=r.bb_Dice, bb_sd=r.bb_std) for r in M.itertuples()]
    R8 = pd.read_csv(os.path.join(OUTL, "P8", "eval", "semua_varian.csv"))
    R8 = R8[R8.varian == "polos"]
    for m, cfg, par, lab in (("unext", "N-ASPP", 1.64, "UNeXt + H-DS + N-ASPP"), ("rolling_s", "N-AG", 1.81, "Roll.-S + H-DSE + N-AG")):
        g = R8[(R8.config == cfg) & (R8.model == m)].groupby("set").Dice
        pts.append(dict(model=lab, kind="step", params=par, test=g.mean()["test"], test_sd=g.std()["test"],
                        bb=g.mean()["bb"], bb_sd=g.std()["bb"]))
    return pd.DataFrame(pts)


def fig_benchmark():
    P = p10_points()
    sty = {"ref": dict(fmt="s", color="#555555", mfc="white"), "step": dict(fmt="^", color="#555555", mfc="#bbbbbb"),
           "pub": dict(fmt="o", color="#5b3c88", mfc="#5b3c88")}
    short = {"Rolling-UNet-S": "Roll.-S", "UNeXt + H-DS + N-ASPP": "UNeXt+head+neck", "Roll.-S + H-DSE + N-AG": "Roll.-S+head+neck"}
    off = {("test", "UNeXt + H-DS + N-ASPP"): (-5, -10, "right"), ("test", "Roll.-S + H-DSE + N-AG"): (5, 6, "left"),
           ("test", "Rolling-UNet-S"): (5, -4, "left"), ("test", "UNeXt"): (-5, 0, "right"),
           ("bb", "Roll.-S + H-DSE + N-AG"): (-5, 5, "right"), ("bb", "Rolling-UNet-S"): (5, -4, "left"),
           ("bb", "UNeXt"): (-5, 0, "right"), ("bb", "UNeXt + H-DS + N-ASPP"): (5, -4, "left"),
           ("bb", "CMUNeXt"): (5, -4, "left"), ("bb", "U-KAN"): (-5, 0, "right")}
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.3))
    for a, (col, title) in zip(axes, (("test", "BUSI test (internal)"), ("bb", "BUS-BRA (external)"))):
        for r in P.itertuples():
            s = sty[r.kind]
            a.errorbar(r.params, getattr(r, col), yerr=getattr(r, col + "_sd"), fmt=s["fmt"], ms=4, color=s["color"],
                       mfc=s["mfc"], capsize=1.5, elinewidth=0.6, mew=0.7)
            dx, dy, ha = off.get((col, r.model), (4, 3, "left"))
            a.annotate(short.get(r.model, r.model), (r.params, getattr(r, col)), textcoords="offset points",
                       xytext=(dx, dy), ha=ha, va="center", fontsize=5.8)
        a.set_xscale("log"); a.set_xlabel("parameters (M, log scale)"); a.set_title(title)
        a.set_xticks([0.3, 0.5, 1, 2, 4, 7]); a.set_xticklabels(["0.3", "0.5", "1", "2", "4", "7"])
        a.grid(lw=0.3, alpha=0.5)
    axes[0].set_ylabel("Dice (%), mean ± SD of 3 seeds")
    from matplotlib.lines import Line2D
    h = [Line2D([], [], ls="", marker="s", color="#555555", mfc="white", ms=4, label="reference (P6a)"),
         Line2D([], [], ls="", marker="^", color="#555555", mfc="#bbbbbb", ms=4, label="stepwise path (Steps 3–4)"),
         Line2D([], [], ls="", marker="o", color="#5b3c88", ms=4, label="published variant (Step 5)")]
    axes[1].legend(handles=h, frameon=False, loc="lower right", fontsize=6)
    plt.tight_layout(w_pad=0.8); save(fig, "fig_benchmark.pdf")


if __name__ == "__main__":
    which = sys.argv[1:] or ["protocol", "duplicates", "abc", "progression", "failure_gap", "augmentation", "neck", "qualitative"]
    for w in which:
        print(w); globals()["fig_" + w]()
