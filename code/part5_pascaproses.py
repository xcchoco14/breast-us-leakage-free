# %% [markdown]
# # Part 5: TTA, pasca-pemrosesan, dan ensemble

# %%
import os, sys, glob, json, time, warnings
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
if not os.path.isdir("/kaggle/input"):
    os.environ.setdefault("KAGGLE_IN", os.path.join(HERE, "input"))
    os.environ.setdefault("KAGGLE_WORK", os.path.join(HERE, "output"))
IN_ROOT = os.environ.get("KAGGLE_IN", "/kaggle/input")
WORK = os.environ.get("KAGGLE_WORK", "/kaggle/working")
os.makedirs(WORK, exist_ok=True)
_c = glob.glob(os.path.join(IN_ROOT, "**", "usg_torch.py"), recursive=True)
assert _c, "usg_torch.py tidak ditemukan. Tambahkan output Part 1 sebagai Input."
sys.path.insert(0, os.path.dirname(_c[0]))
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass
import numpy as np, pandas as pd, torch
from scipy import ndimage as ndi
from scipy.stats import wilcoxon
import matplotlib
if not os.path.isdir("/kaggle/input"):
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import usg_np as U, usg_torch as T
try:
    display
except NameError:
    def display(x): print(x.to_string() if hasattr(x, "to_string") else x)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("device:", device, "|", torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU")

SEEDS = [41, 1029, 3407]
MODELS = ["unext", "rolling_s"]
THRS = [0.3, 0.4, 0.5, 0.6]
AMP = True
OUT = os.path.join(WORK, "P5")
for d in ("figures", "perimage"): os.makedirs(os.path.join(OUT, d), exist_ok=True)

# %% [markdown]
# ## 1. Data, split, dan checkpoint Skenario B

# %%
busi = np.load(U.find_one("busi_256.npz"))
IM, MK = busi["imgs"], busi["masks"]
splits = json.load(open(U.find_one("splits.json")))["B"]
BB = np.load(U.find_one("busbra_256.npz"))
BB_IM, BB_MK = BB["imgs"], BB["masks"]
BB_META = pd.read_csv(U.find_one("busbra_meta.csv"))
DEV_COL = json.load(open(U.find_one("busbra_info.json"))).get("device_col")
print("BUSI", IM.shape, "| BUS-BRA", BB_IM.shape, "| kolom perangkat:", DEV_COL)
print("mask kosong — BUSI:", int((MK.reshape(len(MK), -1).sum(1) == 0).sum()),
      "| BUS-BRA:", int((BB_MK.reshape(len(BB_MK), -1).sum(1) == 0).sum()))

def load_net(m, s):
    ck = U.find_files(f"B_{m}_s{s}_best.pt")
    assert ck, f"checkpoint B_{m}_s{s}_best.pt tidak ada (tambahkan output Part 3 sebagai Input)"
    net = T.build_model(m).to(device)
    net.load_state_dict(torch.load(ck[0], map_location=device))
    return net.eval()

# %% [markdown]
# ## 2. Probabilitas (dengan & tanpa TTA) untuk val B, test B, dan BUS-BRA

# %%
@torch.no_grad()
def predict_prob(net, imgs, bs=32):
    """Mengembalikan (prob_biasa, prob_tta_hflip) float16 (N,H,W)."""
    p0, p1 = [], []
    for i in range(0, len(imgs), bs):
        xb = T.prep(torch.from_numpy(imgs[i:i + bs]).permute(0, 3, 1, 2).contiguous().to(device))
        with T._autocast(device, AMP):
            a = torch.sigmoid(net(xb).float())
            b = torch.sigmoid(net(torch.flip(xb, (3,))).float()).flip((3,))
        p0.append(a.squeeze(1).cpu().numpy().astype(np.float16))
        p1.append(((a + b) / 2).squeeze(1).cpu().numpy().astype(np.float16))
    return np.concatenate(p0), np.concatenate(p1)

t0 = time.time()
P = {}
for s in SEEDS:
    sp = splits[str(s)]
    for m in MODELS:
        net = load_net(m, s)
        P[(m, s, "val")] = predict_prob(net, IM[np.array(sp["val"])])
        P[(m, s, "test")] = predict_prob(net, IM[np.array(sp["test"])])
        P[(m, s, "bb")] = predict_prob(net, BB_IM)
        del net
        if device.type == "cuda": torch.cuda.empty_cache()
print(f"inferensi selesai {time.time() - t0:.0f} dtk")

def gts(s, which):
    return {"val": MK[np.array(splits[str(s)]["val"])], "test": MK[np.array(splits[str(s)]["test"])], "bb": BB_MK}[which]

# %% [markdown]
# ## 3. Pasca-pemrosesan morfologi

# %%
def postprocess(prob, thr):
    """Komponen terhubung terbesar + fill holes"""
    m = prob > thr
    if not m.any():
        m = prob >= 0.5 * float(prob.max())
    lab, n = ndi.label(m)
    if n > 1:
        m = lab == (np.argmax(np.bincount(lab.ravel())[1:]) + 1)
    return ndi.binary_fill_holes(m).astype(np.uint8)

def binarize(probs, thr, pp):
    if pp:
        return np.stack([postprocess(p.astype(np.float32), thr) for p in probs])
    return (probs.astype(np.float32) > thr).astype(np.uint8)

def dice_only(pred, gt):
    p, g = pred.reshape(len(pred), -1).astype(bool), gt.reshape(len(gt), -1).astype(bool)
    inter = (p & g).sum(1)
    return (2 * inter + U.EPS) / (p.sum(1) + g.sum(1) + U.EPS)

# %% [markdown]
# ## 4. Pemilihan konfigurasi dari validasi B saja

# %%
rows = []
for m in MODELS:
    for tta in (0, 1):
        for pp in (0, 1):
            for thr in THRS:
                d = [dice_only(binarize(P[(m, s, "val")][tta], thr, pp), gts(s, "val")).mean() for s in SEEDS]
                rows.append(dict(model=m, tta=tta, pp=pp, thr=thr, val_dice=100 * np.mean(d)))
grid = pd.DataFrame(rows)
display(grid.pivot_table(index=["model", "tta", "pp"], columns="thr", values="val_dice").round(2))
best_cfg = {m: grid[grid.model == m].sort_values("val_dice", ascending=False).iloc[0].to_dict() for m in MODELS}
for m, c in best_cfg.items():
    print(f"Konfigurasi terpilih (val B) {T.PRETTY[m]}: TTA={int(c['tta'])} PP={int(c['pp'])} thr={c['thr']} "
          f"-> val Dice {c['val_dice']:.2f}")
grid.to_csv(os.path.join(OUT, "grid_validasi.csv"), index=False)

# %% [markdown]
# ## 5. Evaluasi test B (B+) dan BUS-BRA (C+): ablasi + konfigurasi terpilih

# %%
def variants(m):
    c = best_cfg[m]
    return [("baseline (thr .5)", 0, 0, 0.5), ("+PP", 0, 1, 0.5), ("+TTA", 1, 0, 0.5), ("+TTA+PP", 1, 1, 0.5),
            ("terpilih-val", int(c["tta"]), int(c["pp"]), float(c["thr"]))]

def evaluate(pred, gt):
    df = U.per_image_metrics(pred, gt)
    return df

t0 = time.time()
res, perimg = [], {}
for m in MODELS:
    for name, tta, pp, thr in variants(m):
        for which in ("test", "bb"):
            for s in SEEDS:
                df = evaluate(binarize(P[(m, s, which)][tta], thr, pp), gts(s, which))
                perimg[(m, name, which, s)] = df
                res.append(dict(model=m, varian=name, set=which, seed=s, Dice=100 * df.dice.mean(), IoU=100 * df.iou.mean(),
                                HD95=df.hd95.mean(), gagal_total=100 * (df.dice < 0.1).mean()))
    # ensemble 3 seed — hanya BUS-BRA
    c = best_cfg[m]
    for name, tta, pp, thr in (("ensemble 3 seed +TTA+PP", 1, 1, 0.5),
                               ("ensemble 3 seed + terpilih-val", int(c["tta"]), int(c["pp"]), float(c["thr"]))):
        pe = np.mean([P[(m, s, "bb")][tta].astype(np.float32) for s in SEEDS], axis=0)
        df = evaluate(binarize(pe, thr, pp), BB_MK)
        perimg[(m, name, "bb", "ens")] = df
        res.append(dict(model=m, varian=name, set="bb", seed="ens", Dice=100 * df.dice.mean(), IoU=100 * df.iou.mean(),
                        HD95=df.hd95.mean(), gagal_total=100 * (df.dice < 0.1).mean()))
print(f"evaluasi selesai {time.time() - t0:.0f} dtk")
R = pd.DataFrame(res); R.to_csv(os.path.join(OUT, "semua_varian.csv"), index=False)

order = {v: i for i, v in enumerate(R.varian.unique())}
agg = (R.groupby(["set", "model", "varian"], sort=False)
         .agg(Dice=("Dice", "mean"), Dice_std=("Dice", "std"), IoU=("IoU", "mean"), IoU_std=("IoU", "std"),
              HD95=("HD95", "mean"), HD95_std=("HD95", "std"), gagal_total_pct=("gagal_total", "mean"), n=("seed", "count"))
         .reset_index())
agg["set"] = agg["set"].map({"test": "B+ · BUSI test", "bb": "C+ · BUS-BRA"})
agg["model"] = agg["model"].map(T.PRETTY)
display(agg.round(2)); agg.round(3).to_csv(os.path.join(OUT, "tabel_P5.csv"), index=False)

# %% [markdown]
# ## 6. Cek konsistensi dengan hasil Kaggle + uji berpasangan

# %%
for m in MODELS:
    for s in SEEDS:
        rj = U.find_files(f"B_{m}_s{s}.json")
        if rj:
            k = json.load(open(rj[0]))["eval_best"]["dice"] * 100
            here = perimg[(m, "baseline (thr .5)", "test", s)].dice.mean() * 100
            print(f"cek baseline B {T.PRETTY[m]:15s} s{s}: Kaggle {k:.2f} | ulang {here:.2f}")

st = []
for m in MODELS:
    sel = variants(m)[-1][0]
    for which in ("test", "bb"):
        for met in ("dice", "hd95"):
            ds, ps = [], []
            for s in SEEDS:
                a = perimg[(m, "baseline (thr .5)", which, s)][met].values
                b = perimg[(m, sel, which, s)][met].values
                d = b - a; ds.append(d.mean())
                try: ps.append(round(float(wilcoxon(d).pvalue), 4))
                except ValueError: ps.append(np.nan)
            sc = 100 if met == "dice" else 1
            st.append(dict(model=T.PRETTY[m], set=which, metrik=met, delta_rerata=round(sc * np.mean(ds), 3), p_wilcoxon_per_seed=ps))
st = pd.DataFrame(st); display(st); st.to_csv(os.path.join(OUT, "uji_P5_vs_baseline.csv"), index=False)

# %% [markdown]
# ## 7. Per perangkat USG (BUS-BRA) dan grafik

# %%
if DEV_COL and DEV_COL in BB_META:
    dev = BB_META[DEV_COL].values
    rows = []
    for m in MODELS:
        for name in ("baseline (thr .5)", variants(m)[-1][0]):
            for s in SEEDS:
                df = perimg[(m, name, "bb", s)].assign(device=dev)
                for d_, v in df.groupby("device").dice.mean().items():
                    rows.append(dict(model=T.PRETTY[m], varian="baseline" if name.startswith("baseline") else "terpilih-val",
                                     device=d_, Dice=100 * v))
    pdv = pd.DataFrame(rows).groupby(["device", "model", "varian"]).Dice.mean().unstack([1, 2]).round(2)
    display(pdv); pdv.to_csv(os.path.join(OUT, "per_device_P5.csv"))

fig, axes = plt.subplots(1, 2, figsize=(13, 4))
for ax, which, title in zip(axes, ("test", "bb"), ("BUSI test (B → B+)", "BUS-BRA (C → C+)")):
    sub = agg[agg.set.str.startswith("B+" if which == "test" else "C+")]
    labels = list(dict.fromkeys(sub.varian))
    w = 0.38
    for k, m in enumerate(MODELS):
        ss = sub[sub.model == T.PRETTY[m]].set_index("varian").reindex(labels)
        ax.bar(np.arange(len(labels)) + k * w, ss.Dice, w, yerr=ss.Dice_std.fillna(0), capsize=3, label=T.PRETTY[m],
               color=["#1f77b4", "#d62728"][k])
    ax.set_xticks(np.arange(len(labels)) + w / 2); ax.set_xticklabels([l.split(" (")[0] for l in labels], rotation=25, ha="right", fontsize=8)
    ax.set_ylabel("Dice (%)"); ax.set_title(title); ax.grid(axis="y", alpha=.3)
    lo = np.nanmin(sub.Dice) - 8; ax.set_ylim(max(0, lo), np.nanmax(sub.Dice) + 6)
axes[0].legend(); plt.tight_layout(); plt.savefig(os.path.join(OUT, "figures", "fig_P5_ablasi.png"), dpi=140)
if os.path.isdir("/kaggle/input"): plt.show()
print("SELESAI Part 5. Hasil di", OUT)
