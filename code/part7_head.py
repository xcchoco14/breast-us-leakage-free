# %% [markdown]
# # Part 7: head bantu

# %%
import os, sys, glob, json, time, warnings
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
if not os.path.isdir("/kaggle/input"):
    os.environ.setdefault("KAGGLE_IN", os.path.join(HERE, "input"))
    os.environ.setdefault("KAGGLE_WORK", os.path.join(HERE, "output"))
IN_ROOT = os.environ.get("KAGGLE_IN", "/kaggle/input")
WORK = os.environ.get("KAGGLE_WORK", "/kaggle/working")
_c = glob.glob(os.path.join(IN_ROOT, "**", "usg_torch.py"), recursive=True)
assert _c, "usg_torch.py tidak ditemukan. Tambahkan output Part 1 sebagai Input."
sys.path.insert(0, os.path.dirname(_c[0]))
for p in (HERE, WORK):
    if os.path.exists(os.path.join(p, "usg_arch.py")): sys.path.insert(0, p)
try: sys.stdout.reconfigure(encoding="utf-8")
except Exception: pass
import numpy as np, pandas as pd, torch
from scipy.stats import wilcoxon
import matplotlib
if not os.path.isdir("/kaggle/input"): matplotlib.use("Agg")
import matplotlib.pyplot as plt
import usg_np as U, usg_torch as T, usg_plus as X, usg_arch as A
try: display
except NameError:
    def display(x): print(x.to_string() if hasattr(x, "to_string") else x)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("device:", device, "|", torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU")

# KONFIGURASI
QUICK_TEST = os.environ.get("P7_QUICK", "0") == "1"
BASE       = os.environ.get("P7_BASE", "auto")
if BASE == "auto":
    vb = {}
    for c in ("P6a", "P6b"):
        fs = glob.glob(os.path.join(WORK, "P6", "results", f"{c}_*.json")) or U.find_files(f"{c}_*_s*.json")
        if len(fs) == 6: vb[c] = np.mean([json.load(open(f))["best_val"]["dice"] for f in fs])
    assert vb, "hasil Part 6 belum lengkap; set P7_BASE=P6a atau P6b secara manual"
    BASE = max(vb, key=vb.get)
    print("pemilihan dasar dari Dice validasi Part 6:", {k: round(100 * v, 2) for k, v in vb.items()}, "->", BASE)
CLAHE      = BASE == "P6b"
SEEDS      = [41] if QUICK_TEST else [41, 1029, 3407]
MODELS     = ["unext", "rolling_s"]
EPOCHS     = 2 if QUICK_TEST else 400
CONFIGS    = {"H-DS":  dict(ds=True, edge=False),
              "H-DSE": dict(ds=True, edge=True)}
only = os.environ.get("P7_CONFIGS")
if only: CONFIGS = {k: v for k, v in CONFIGS.items() if k in only.split(",")}
AMP = True
OUT = os.path.join(WORK, "P7_quick" if QUICK_TEST else "P7")
for d in ("figures", "eval"): os.makedirs(os.path.join(OUT, d), exist_ok=True)
print(f"QUICK={QUICK_TEST} | dasar data={BASE} (CLAHE={CLAHE}) | konfigurasi={list(CONFIGS)} | keluaran {OUT}")
for m in MODELS:
    print(f"cek identik dengan model resmi saat inferensi ({T.PRETTY[m]}): galat {A.check_identical_to_official(m):.1e}")

# %% [markdown]
# ## 1. Data

# %%
busi = np.load(U.find_one("busi_256.npz")); IM, MK = busi["imgs"], busi["masks"]
splits = json.load(open(U.find_one("splits.json")))["B"]
BB = np.load(U.find_one("busbra_256.npz")); BB_IM, BB_MK = BB["imgs"], BB["masks"]
BB_META = pd.read_csv(U.find_one("busbra_meta.csv"))
DEV_COL = json.load(open(U.find_one("busbra_info.json"))).get("device_col")
if CLAHE:
    IM, BB_IM = X.clahe_batch(IM), X.clahe_batch(BB_IM)

# %% [markdown]
# ## 2. Pelatihan

# %%
t_all = time.time()
for cfg, kw in CONFIGS.items():
    for s in SEEDS:
        sp = splits[str(s)]
        ti, vi, ei = (np.array(sp[k]) for k in ("train", "val", "test"))
        for m in MODELS:
            A.run_one_v(f"{cfg}_{m}_s{s}", m, (IM[ti], MK[ti]), (IM[vi], MK[vi]), (IM[ei], MK[ei]),
                        EPOCHS, OUT, device, kw, aug="p6", select="dice", amp=AMP,
                        extra_info=dict(config=cfg, base=BASE, seed=s, quick=QUICK_TEST))
print(f"Total pelatihan: {(time.time() - t_all) / 3600:.2f} jam")

# %% [markdown]
# ## 3. Evaluasi: dasar (Part 6) vs H-DS vs H-DSE

# %%
def ckpt(cfg, m, s):
    name = f"{cfg}_{m}_s{s}_best.pt"
    f = glob.glob(os.path.join(OUT, "ckpt", name)) or glob.glob(os.path.join(WORK, "P6", "ckpt", name)) or U.find_files(name)
    return f[0] if f else None

VARIANTS = [("polos", 0, None), ("TTA+PP-massa", 1, "mass")]
EVAL_CFGS = [c for c in [BASE] + list(CONFIGS) if all(ckpt(c, m, s) for m in MODELS for s in SEEDS)]
print("konfigurasi yang dievaluasi:", EVAL_CFGS)
t0 = time.time(); rows, perimg = [], {}
for cfg in EVAL_CFGS:
    for m in MODELS:
        ens = []
        for s in SEEDS:
            net = T.build_model(m).to(device); net.load_state_dict(torch.load(ckpt(cfg, m, s), map_location=device))
            ei = np.array(splits[str(s)]["test"])
            for which, imgs, gt in (("test", IM[ei], MK[ei]), ("bb", BB_IM, BB_MK)):
                probs = X.predict_prob(net, imgs, device, amp=AMP)
                if which == "bb": ens.append(probs[1].astype(np.float32))
                for vname, tta, pp in VARIANTS:
                    df = X.metrics_fast(X.binarize(probs[tta], 0.5, pp), gt)
                    perimg[(cfg, m, vname, which, s)] = df
                    rows.append(dict(config=cfg, model=m, varian=vname, set=which, seed=s, Dice=100 * df.dice.mean(),
                                     IoU=100 * df.iou.mean(), HD95=df.hd95.mean(), gagal_total=100 * (df.dice < 0.1).mean()))
            del net; torch.cuda.empty_cache()
        df = X.metrics_fast(X.binarize(np.mean(ens, axis=0), 0.5, "mass"), BB_MK)
        rows.append(dict(config=cfg, model=m, varian="ensemble+TTA+PP-massa", set="bb", seed="ens", Dice=100 * df.dice.mean(),
                         IoU=100 * df.iou.mean(), HD95=df.hd95.mean(), gagal_total=100 * (df.dice < 0.1).mean()))
        print(f"  {cfg} {m} selesai ({time.time() - t0:.0f} dtk)", flush=True)
R = pd.DataFrame(rows); R.to_csv(os.path.join(OUT, "eval", "semua_varian.csv"), index=False)
SETN = {"test": "BUSI test", "bb": "BUS-BRA (eksternal)"}
agg = (R.groupby(["set", "model", "config", "varian"], sort=False)
         .agg(Dice=("Dice", "mean"), Dice_std=("Dice", "std"), IoU=("IoU", "mean"), HD95=("HD95", "mean"),
              HD95_std=("HD95", "std"), gagal_total_pct=("gagal_total", "mean"), n=("seed", "count")).reset_index())
agg["set"] = agg["set"].map(SETN); agg["model"] = agg["model"].map(T.PRETTY)
display(agg.round(2)); agg.round(3).to_csv(os.path.join(OUT, "eval", "tabel_P7.csv"), index=False)
pv = agg.pivot_table(index=["set", "model", "varian"], columns="config", values="Dice").round(2)
display(pv); pv.to_csv(os.path.join(OUT, "eval", "ringkas_dice.csv"))

# %% [markdown]
# ## 4. Uji berpasangan terhadap dasar

# %%
st = []
for cfg in [c for c in EVAL_CFGS if c != BASE]:
    for m in MODELS:
        for which in ("test", "bb"):
            for met in ("dice", "hd95"):
                ds, ps = [], []
                for s in SEEDS:
                    d = perimg[(cfg, m, "polos", which, s)][met].values - perimg[(BASE, m, "polos", which, s)][met].values
                    ds.append(d.mean())
                    try: ps.append(round(float(wilcoxon(d).pvalue), 4))
                    except ValueError: ps.append(np.nan)
                sc = 100 if met == "dice" else 1
                st.append(dict(pembanding=f"{cfg} − {BASE}", model=T.PRETTY[m], set=SETN[which], metrik=met,
                               delta_rerata=round(sc * np.mean(ds), 3), delta_per_seed=[round(sc * d, 2) for d in ds],
                               p_wilcoxon_per_seed=ps))
st = pd.DataFrame(st)
if len(st): display(st); st.to_csv(os.path.join(OUT, "eval", "uji_P7_vs_dasar.csv"), index=False)

tr = [json.load(open(p)) for p in sorted(glob.glob(os.path.join(OUT, "results", "*.json")))]
eff = pd.DataFrame([dict(tag=r["tag"], params_latih_M=r["params_train"] / 1e6, params_inferensi_M=r["params_infer"] / 1e6,
                         menit_latih=r["train_seconds"] / 60) for r in tr]).round(4)
display(eff); eff.to_csv(os.path.join(OUT, "eval", "biaya_P7.csv"), index=False)

def md(df):
    df = df.reset_index() if not isinstance(df.index, pd.RangeIndex) else df
    cols = [str(c) if not isinstance(c, tuple) else " / ".join(map(str, c)) for c in df.columns]
    out = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    return "\n".join(out + ["| " + " | ".join(str(v) for v in r.values) + " |" for _, r in df.iterrows()])
L = ["# Ringkasan Part 7 — HEAD (dibuat otomatis)", "",
     f"- Dasar data: {BASE}; epoch {EPOCHS}; seed {SEEDS}. Head tambahan hanya aktif saat latih; inferensi = model resmi.",
     "", "## Dice ringkas", md(pv), "", "## Uji berpasangan vs dasar", md(st.astype(str)) if len(st) else "-", "",
     "## Biaya", md(eff)]
open(os.path.join(OUT, "RINGKASAN_P7.md"), "w", encoding="utf-8").write("\n".join(L))
print(f"evaluasi {time.time() - t0:.0f} dtk | SELESAI Part 7. Hasil di", OUT)
