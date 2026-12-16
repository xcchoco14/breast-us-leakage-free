# %% [markdown]
# # Part 6: augmentasi USG dan CLAHE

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
for p in (HERE, WORK):
    if os.path.exists(os.path.join(p, "usg_plus.py")): sys.path.insert(0, p)
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass
import numpy as np, pandas as pd, torch
from scipy.stats import wilcoxon
import matplotlib
if not os.path.isdir("/kaggle/input"):
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import usg_np as U, usg_torch as T, usg_plus as X
try:
    display
except NameError:
    def display(x): print(x.to_string() if hasattr(x, "to_string") else x)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("device:", device, "|", torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU")

# KONFIGURASI
QUICK_TEST = os.environ.get("P6_QUICK", "0") == "1"
SEEDS      = [41] if QUICK_TEST else [41, 1029, 3407]
MODELS     = ["unext", "rolling_s"]
EPOCHS     = 2 if QUICK_TEST else 400
CONFIGS    = {"P6a": dict(clahe=False, desc="augmentasi USG"),
              "P6b": dict(clahe=True,  desc="augmentasi USG + CLAHE")}
AMP        = True
OUT = os.path.join(WORK, "P6_quick" if QUICK_TEST else "P6")
for d in ("figures", "eval"): os.makedirs(os.path.join(OUT, d), exist_ok=True)
print("QUICK_TEST =", QUICK_TEST, "| epoch =", EPOCHS, "| seed =", SEEDS, "| keluaran:", OUT)

# %% [markdown]
# ## 1. Data

# %%
busi = np.load(U.find_one("busi_256.npz"))
IM, MK = busi["imgs"], busi["masks"]
splits = json.load(open(U.find_one("splits.json")))["B"]
BB = np.load(U.find_one("busbra_256.npz"))
BB_IM, BB_MK = BB["imgs"], BB["masks"]
BB_META = pd.read_csv(U.find_one("busbra_meta.csv"))
DEV_COL = json.load(open(U.find_one("busbra_info.json"))).get("device_col")
t0 = time.time()
IM_CL, BB_CL = X.clahe_batch(IM), X.clahe_batch(BB_IM)
print(f"CLAHE selesai {time.time() - t0:.0f} dtk")
def images(cfg, which):
    cl = CONFIGS.get(cfg, {}).get("clahe", False)
    return (IM_CL if cl else IM) if which == "busi" else (BB_CL if cl else BB_IM)

fig, ax = plt.subplots(2, 4, figsize=(14, 7))
for j, (src, i) in enumerate([("busi", 5), ("busi", 450), ("bb", 100), ("bb", 1500)]):
    a, b = (IM[i], IM_CL[i]) if src == "busi" else (BB_IM[i], BB_CL[i])
    ax[0, j].imshow(a); ax[0, j].set_title(f"{src} #{i} asli", fontsize=8)
    ax[1, j].imshow(b); ax[1, j].set_title("CLAHE", fontsize=8)
for a in ax.ravel(): a.axis("off")
plt.tight_layout(); plt.savefig(os.path.join(OUT, "figures", "fig_clahe.png"), dpi=110); plt.close()

# contoh augmentasi
torch.manual_seed(0)
xs = torch.from_numpy(IM[:6]).permute(0, 3, 1, 2).float().div(255).to(device)
ys = torch.from_numpy(MK[:6]).unsqueeze(1).float().to(device)
xa, ya = X.augment_plus(xs, ys)
fig, ax = plt.subplots(2, 6, figsize=(16, 5.5))
for k in range(6):
    ax[0, k].imshow(IM[k]); ax[0, k].contour(MK[k], levels=[.5], colors="r", linewidths=.8)
    ax[1, k].imshow(xa[k].permute(1, 2, 0).cpu().numpy()); ax[1, k].contour(ya[k, 0].cpu().numpy(), levels=[.5], colors="r", linewidths=.8)
for a in ax.ravel(): a.axis("off")
ax[0, 0].set_title("asli", fontsize=9); ax[1, 0].set_title("augment_plus", fontsize=9)
plt.tight_layout(); plt.savefig(os.path.join(OUT, "figures", "fig_augmentasi.png"), dpi=110); plt.close()

# %% [markdown]
# ## 2. Pelatihan

# %%
t_all = time.time()
for cfg, c in CONFIGS.items():
    for s in SEEDS:
        sp = splits[str(s)]
        ti, vi, ei = (np.array(sp[k]) for k in ("train", "val", "test"))
        I = images(cfg, "busi")
        for m in MODELS:
            X.run_one_plus(f"{cfg}_{m}_s{s}", m, (I[ti], MK[ti]), (I[vi], MK[vi]), (I[ei], MK[ei]),
                           EPOCHS, OUT, device, select="dice", amp=AMP,
                           extra_info=dict(config=cfg, **c, seed=s, quick=QUICK_TEST))
print(f"Total pelatihan: {(time.time() - t_all) / 3600:.2f} jam")

# %% [markdown]
# ## 3. Evaluasi: B (Part 3) vs P6a vs P6b, pada test BUSI dan BUS-BRA

# %%
def ckpt(cfg, m, s):
    name = f"{cfg}_{m}_s{s}_best.pt"
    f = glob.glob(os.path.join(OUT, "ckpt", name)) or U.find_files(name)
    return f[0] if f else None

VARIANTS = [("polos", 0, None), ("TTA", 1, None), ("TTA+PP-terluas", 1, "largest"), ("TTA+PP-massa", 1, "mass")]
EVAL_CFGS = [c for c in ["B"] + list(CONFIGS) if all(ckpt(c, m, s) for m in MODELS for s in SEEDS)]
print("konfigurasi yang dievaluasi:", EVAL_CFGS)

t0 = time.time(); rows, perimg = [], {}
for cfg in EVAL_CFGS:
    for m in MODELS:
        ens = []
        for s in SEEDS:
            net = T.build_model(m).to(device)
            net.load_state_dict(torch.load(ckpt(cfg, m, s), map_location=device))
            ei = np.array(splits[str(s)]["test"])
            for which, imgs, gt in (("test", images(cfg, "busi")[ei], MK[ei]), ("bb", images(cfg, "bb"), BB_MK)):
                probs = X.predict_prob(net, imgs, device, amp=AMP)
                if which == "bb": ens.append(probs[1].astype(np.float32))
                for vname, tta, pp in VARIANTS:
                    df = X.metrics_fast(X.binarize(probs[tta], 0.5, pp), gt)
                    perimg[(cfg, m, vname, which, s)] = df
                    rows.append(dict(config=cfg, model=m, varian=vname, set=which, seed=s, Dice=100 * df.dice.mean(),
                                     IoU=100 * df.iou.mean(), HD95=df.hd95.mean(), gagal_total=100 * (df.dice < 0.1).mean()))
            del net
            if device.type == "cuda": torch.cuda.empty_cache()
        pe = np.mean(ens, axis=0)
        df = X.metrics_fast(X.binarize(pe, 0.5, "mass"), BB_MK)
        perimg[(cfg, m, "ensemble+TTA+PP-massa", "bb", "ens")] = df
        rows.append(dict(config=cfg, model=m, varian="ensemble+TTA+PP-massa", set="bb", seed="ens", Dice=100 * df.dice.mean(),
                         IoU=100 * df.iou.mean(), HD95=df.hd95.mean(), gagal_total=100 * (df.dice < 0.1).mean()))
        print(f"  {cfg} {m} selesai ({time.time() - t0:.0f} dtk)", flush=True)
R = pd.DataFrame(rows); R.to_csv(os.path.join(OUT, "eval", "semua_varian.csv"), index=False)

SETN = {"test": "BUSI test", "bb": "BUS-BRA (eksternal)"}
agg = (R.groupby(["set", "model", "config", "varian"], sort=False)
         .agg(Dice=("Dice", "mean"), Dice_std=("Dice", "std"), IoU=("IoU", "mean"), IoU_std=("IoU", "std"),
              HD95=("HD95", "mean"), HD95_std=("HD95", "std"), gagal_total_pct=("gagal_total", "mean"), n=("seed", "count"))
         .reset_index())
agg["set"] = agg["set"].map(SETN); agg["model"] = agg["model"].map(T.PRETTY)
display(agg.round(2)); agg.round(3).to_csv(os.path.join(OUT, "eval", "tabel_P6.csv"), index=False)

# tabel ringkas: Dice (polos) per konfigurasi
pv = agg[agg.varian.isin(["polos", "TTA+PP-massa", "ensemble+TTA+PP-massa"])].pivot_table(
    index=["set", "model", "varian"], columns="config", values="Dice").round(2)
display(pv); pv.to_csv(os.path.join(OUT, "eval", "ringkas_dice.csv"))

# %% [markdown]
# ## 4. Uji berpasangan: P6a / P6b vs B

# %%
st = []
for cfg in [c for c in EVAL_CFGS if c != "B"]:
    for m in MODELS:
        for which in ("test", "bb"):
            for met in ("dice", "hd95"):
                ds, ps = [], []
                for s in SEEDS:
                    a = perimg[("B", m, "polos", which, s)][met].values
                    b = perimg[(cfg, m, "polos", which, s)][met].values
                    d = b - a; ds.append(d.mean())
                    try: ps.append(round(float(wilcoxon(d).pvalue), 4))
                    except ValueError: ps.append(np.nan)
                sc = 100 if met == "dice" else 1
                st.append(dict(pembanding=f"{cfg} − B", model=T.PRETTY[m], set=SETN[which], metrik=met,
                               delta_rerata=round(sc * np.mean(ds), 3), delta_per_seed=[round(sc * d, 2) for d in ds],
                               p_wilcoxon_per_seed=ps))
st = pd.DataFrame(st)
if len(st): display(st); st.to_csv(os.path.join(OUT, "eval", "uji_P6_vs_B.csv"), index=False)

# %% [markdown]
# ## 5. Per perangkat USG (BUS-BRA) dan grafik

# %%
if DEV_COL and DEV_COL in BB_META:
    dev = BB_META[DEV_COL].values; rows = []
    for cfg in EVAL_CFGS:
        for m in MODELS:
            for s in SEEDS:
                df = perimg[(cfg, m, "polos", "bb", s)].assign(device=dev)
                for d_, v in df.groupby("device").dice.mean().items():
                    rows.append(dict(model=T.PRETTY[m], config=cfg, device=d_, Dice=100 * v))
    pdv = pd.DataFrame(rows).groupby(["device", "model", "config"]).Dice.mean().unstack([1, 2]).round(2)
    display(pdv); pdv.to_csv(os.path.join(OUT, "eval", "per_device_P6.csv"))

colors = {"B": "#7f7f7f", "P6a": "#1f77b4", "P6b": "#2ca02c"}
fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
for ax, which in zip(axes, ("test", "bb")):
    sub = agg[(agg.set == SETN[which]) & (agg.varian == "polos")]
    w = 0.8 / len(EVAL_CFGS)
    for k, cfg in enumerate(EVAL_CFGS):
        ss = sub[sub.config == cfg].set_index("model").reindex([T.PRETTY[m] for m in MODELS])
        ax.bar(np.arange(len(MODELS)) + k * w, ss.Dice, w, yerr=ss.Dice_std.fillna(0), capsize=3, color=colors.get(cfg), label=cfg)
    ax.set_xticks(np.arange(len(MODELS)) + w * (len(EVAL_CFGS) - 1) / 2); ax.set_xticklabels([T.PRETTY[m] for m in MODELS])
    ax.set_ylabel("Dice (%)"); ax.set_title(SETN[which] + " — varian polos"); ax.grid(axis="y", alpha=.3)
    ax.set_ylim(max(0, np.nanmin(sub.Dice) - 10), np.nanmax(sub.Dice) + 6)
axes[0].legend(); plt.tight_layout(); plt.savefig(os.path.join(OUT, "figures", "fig_P6_vs_B.png"), dpi=140)
if os.path.isdir("/kaggle/input"): plt.show()
plt.close("all")

# %% [markdown]
# ## 6. Ringkasan

# %%
def md(df):
    df = df.reset_index() if not isinstance(df.index, pd.RangeIndex) else df
    cols = [str(c) if not isinstance(c, tuple) else " / ".join(map(str, c)) for c in df.columns]
    out = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, r in df.iterrows(): out.append("| " + " | ".join(str(v) for v in r.values) + " |")
    return "\n".join(out)
tr = [json.load(open(p)) for p in sorted(glob.glob(os.path.join(OUT, "results", "*.json")))]
L = ["# Ringkasan Part 6 (dibuat otomatis)", "",
     f"- Epoch: {EPOCHS}; seed: {SEEDS}; model: {[T.PRETTY[m] for m in MODELS]}; split = Skenario B (Part 1).",
     "- Konfigurasi: " + "; ".join(f"**{k}** = {v['desc']}" for k, v in CONFIGS.items()) + "; **B** = hasil Part 3 (augmentasi resmi).",
     "- Varian inferensi tetap (tidak disetel): polos (ambang 0,5), TTA flip-h, TTA+PP-terluas, TTA+PP-massa, ensemble 3 seed (BUS-BRA).",
     f"- Waktu latih per run (menit): " + ", ".join(f"{r['tag']}={r['train_seconds'] / 60:.1f}" for r in tr), "",
     "## Dice ringkas", md(pv), "", "## Tabel lengkap", md(agg.round(2)), ""]
if len(st): L += ["## Uji berpasangan vs B (varian polos)", md(st.astype(str)), ""]
open(os.path.join(OUT, "RINGKASAN_P6.md"), "w", encoding="utf-8").write("\n".join(L))
print(f"evaluasi {time.time() - t0:.0f} dtk | SELESAI Part 6. Hasil di", OUT)
