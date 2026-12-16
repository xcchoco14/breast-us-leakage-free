# %% [markdown]
# # Part 10: model pembanding

# %%
import os, sys, glob, json, time, shutil, warnings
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
# usg_plus.py, usg_bench.py, zoo/
if not os.path.exists(os.path.join(HERE, "usg_bench.py")):
    _b = glob.glob(os.path.join(IN_ROOT, "**", "usg_bench.py"), recursive=True)
    assert _b, "usg_bench.py tidak ditemukan. Tambahkan dataset p10-input sebagai Input."
    LIB = os.path.join(WORK, "lib"); os.makedirs(LIB, exist_ok=True)
    src = os.path.dirname(_b[0])
    for f in ("usg_plus.py", "usg_bench.py"): shutil.copy(os.path.join(src, f), LIB)
    _z = glob.glob(os.path.join(IN_ROOT, "**", "ukan_kan.py"), recursive=True)
    if _z: shutil.copytree(os.path.dirname(_z[0]), os.path.join(LIB, "zoo"), dirs_exist_ok=True)
    else: shutil.unpack_archive(glob.glob(os.path.join(IN_ROOT, "**", "zoo*.zip"), recursive=True)[0], os.path.join(LIB, "zoo"))
    if not os.path.exists(os.path.join(LIB, "zoo", "__init__.py")):
        shutil.copytree(os.path.join(LIB, "zoo", "zoo"), os.path.join(LIB, "zoo"), dirs_exist_ok=True)
    sys.path.insert(0, LIB)
else:
    sys.path.insert(0, HERE)
try: sys.stdout.reconfigure(encoding="utf-8")
except Exception: pass
import numpy as np, pandas as pd, torch
from scipy.stats import wilcoxon
import matplotlib
if not os.path.isdir("/kaggle/input"): matplotlib.use("Agg")
import matplotlib.pyplot as plt
import usg_np as U, usg_torch as T, usg_plus as X, usg_bench as B
try: display
except NameError:
    def display(x): print(x.to_string() if hasattr(x, "to_string") else x)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("device:", device, "|", torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU", "| torch", torch.__version__)

# KONFIGURASI
QUICK_TEST = os.environ.get("P10_QUICK", "0") == "1"
SEEDS      = [41] if QUICK_TEST else [41, 1029, 3407]
EPOCHS     = 2 if QUICK_TEST else 400
REFS       = ["unext", "rolling_s"]
NEW        = list(B.ZOO)
only = os.environ.get("P10_MODELS")
if only: NEW = [m for m in NEW if m in only.split(",")]
AMP = True
OUT = os.path.join(WORK, "P10_quick" if QUICK_TEST else "P10")
for d in ("figures", "eval", os.path.join("eval", "perimage")): os.makedirs(os.path.join(OUT, d), exist_ok=True)
print(f"QUICK={QUICK_TEST} | seed {SEEDS} | epoch {EPOCHS} | model baru {NEW} | keluaran {OUT}")


def find(name, dirs):
    for d in dirs:
        f = os.path.join(d, name)
        if os.path.exists(f): return f
    f = U.find_files(name)
    return f[0] if f else None


def ckpt(m, s):
    if m in REFS: return find(f"P6a_{m}_s{s}_best.pt", [os.path.join(WORK, "P6", "ckpt")])
    return find(f"Z-{m}_s{s}_best.pt", [os.path.join(OUT, "ckpt")])


def result(m, s):
    if m in REFS: f = find(f"P6a_{m}_s{s}.json", [os.path.join(WORK, "P6", "results")])
    else: f = find(f"Z-{m}_s{s}.json", [os.path.join(OUT, "results")])
    return json.load(open(f)) if f else None

# %% [markdown]
# ## 1. Data (augmentasi P6a, tanpa CLAHE) dan uji cepat semua arsitektur

# %%
busi = np.load(U.find_one("busi_256.npz")); IM, MK = busi["imgs"], busi["masks"]
NAMES = [str(n) for n in busi["names"]]
splits = json.load(open(U.find_one("splits.json")))["B"]
BB = np.load(U.find_one("busbra_256.npz")); BB_IM, BB_MK = BB["imgs"], BB["masks"]
BB_NAMES = [str(n) for n in BB["names"]]
print(f"BUSI {len(IM)} citra | BUS-BRA {len(BB_IM)} citra")
with torch.no_grad():
    for m in REFS + NEW:
        y = B.build_any(m).eval()(torch.randn(1, 3, 256, 256))
        assert y.shape == (1, 1, 256, 256), (m, y.shape)
print("semua arsitektur menghasilkan logit 1×1×256×256")

# %% [markdown]
# ## 2. Biaya inferensi: parameter, GMACs, latensi

# %%
cost = pd.DataFrame([dict(model=B.PRETTY[m], key=m, **B.bench(B.build_any(m), device)) for m in REFS + NEW])
display(cost); cost.to_csv(os.path.join(OUT, "eval", "biaya_P10.csv"), index=False)

# %% [markdown]
# ## 3. Pelatihan

# %%
t_all = time.time()
for m in NEW:
    for s in SEEDS:
        if result(m, s) and ckpt(m, s):
            print(f"[skip] Z-{m}_s{s} ditemukan"); continue
        sp = splits[str(s)]
        ti, vi, ei = (np.array(sp[k]) for k in ("train", "val", "test"))
        B.run_one_bench(f"Z-{m}_s{s}", m, (IM[ti], MK[ti]), (IM[vi], MK[vi]), (IM[ei], MK[ei]),
                        EPOCHS, OUT, device, select="dice", amp=AMP,
                        extra_info=dict(model=m, seed=s, recipe="P6a", quick=QUICK_TEST))
    print(f"== {B.PRETTY[m]} selesai | total {(time.time() - t_all) / 3600:.2f} jam", flush=True)
print(f"Total pelatihan: {(time.time() - t_all) / 3600:.2f} jam")

# %% [markdown]
# ## 4. Evaluasi: BUSI test dan BUS-BRA

# %%
VARIANTS = [("polos", 0, None), ("TTA+PP-massa", 1, "mass")]
EVAL = [m for m in REFS + NEW if all(ckpt(m, s) for s in SEEDS)]
print("model yang dievaluasi:", EVAL, "| tanpa checkpoint lengkap:", [m for m in REFS + NEW if m not in EVAL])
t0 = time.time(); rows, perimg = [], {}
for m in EVAL:
    ens = []
    for s in SEEDS:
        net = B.load_net(m, ckpt(m, s), device)
        ei = np.array(splits[str(s)]["test"])
        for which, imgs, gt, names in (("test", IM[ei], MK[ei], [NAMES[i] for i in ei]), ("bb", BB_IM, BB_MK, BB_NAMES)):
            probs = X.predict_prob(net, imgs, device, amp=AMP)
            if which == "bb": ens.append(probs[1].astype(np.float32))
            for vname, tta, pp in VARIANTS:
                df = X.metrics_fast(X.binarize(probs[tta], 0.5, pp), gt)
                df.insert(0, "name", names)
                perimg[(m, vname, which, s)] = df
                df.to_csv(os.path.join(OUT, "eval", "perimage", f"{m}_{which}_{vname}_s{s}.csv"), index=False)
                rows.append(dict(model=m, varian=vname, set=which, seed=s, Dice=100 * df.dice.mean(),
                                 IoU=100 * df.iou.mean(), HD95=df.hd95.mean(), gagal_total=100 * (df.dice < 0.1).mean()))
        del net; torch.cuda.empty_cache()
    df = X.metrics_fast(X.binarize(np.mean(ens, axis=0), 0.5, "mass"), BB_MK)
    rows.append(dict(model=m, varian="ensemble+TTA+PP-massa", set="bb", seed="ens", Dice=100 * df.dice.mean(),
                     IoU=100 * df.iou.mean(), HD95=df.hd95.mean(), gagal_total=100 * (df.dice < 0.1).mean()))
    print(f"  {B.PRETTY[m]} selesai ({time.time() - t0:.0f} dtk)", flush=True)
R = pd.DataFrame(rows)
R.to_csv(os.path.join(OUT, "eval", "semua_varian.csv"), index=False)
SETN = {"test": "BUSI test", "bb": "BUS-BRA (eksternal)"}
agg = (R.groupby(["set", "model", "varian"], sort=False)
         .agg(Dice=("Dice", "mean"), Dice_std=("Dice", "std"), IoU=("IoU", "mean"), HD95=("HD95", "mean"),
              gagal_total_pct=("gagal_total", "mean"), n=("seed", "count")).reset_index())
agg["set"] = agg["set"].map(SETN)
display(agg.round(2)); agg.round(3).to_csv(os.path.join(OUT, "eval", "tabel_P10.csv"), index=False)

# %% [markdown]
# ## 5. Pemilihan dari VALIDASI dan tabel utama

# %%
val = {m: [result(m, s)["best_val"]["dice"] for s in SEEDS if result(m, s)] for m in EVAL}
pol = agg[agg.varian == "polos"]
main = []
for m in EVAL:
    t = pol[(pol.model == m) & (pol.set == SETN["test"])].iloc[0]; b = pol[(pol.model == m) & (pol.set == SETN["bb"])].iloc[0]
    c = cost[cost.key == m].iloc[0]
    main.append(dict(model=B.PRETTY[m], kelompok="rujukan (P6a)" if m in REFS else B.ZOO[m]["ref"],
                     params_M=c.params_M, GMACs=c.GMACs, lat_gpu_ms=c.lat_gpu_ms,
                     val_Dice=100 * np.mean(val[m]), test_Dice=t.Dice, test_std=t.Dice_std, test_HD95=t.HD95,
                     bb_Dice=b.Dice, bb_std=b.Dice_std, bb_HD95=b.HD95, bb_gagal_pct=b.gagal_total_pct))
main = pd.DataFrame(main).round(3)
main["terpilih_validasi"] = main.val_Dice == main.val_Dice.max()
display(main); main.to_csv(os.path.join(OUT, "eval", "tabel_utama_P10.csv"), index=False)
print("Terpilih dari Dice validasi:", main[main.terpilih_validasi].model.tolist())

# %% [markdown]
# ## 6. Uji berpasangan terhadap rujukan

# %%
st = []
for ref in [r for r in REFS if r in EVAL]:
    for m in [x for x in EVAL if x not in REFS]:
        for which in ("test", "bb"):
            for met in ("dice", "hd95"):
                ds, ps = [], []
                for s in SEEDS:
                    d = perimg[(m, "polos", which, s)][met].values - perimg[(ref, "polos", which, s)][met].values
                    ds.append(d.mean())
                    try: ps.append(round(float(wilcoxon(d).pvalue), 4))
                    except ValueError: ps.append(np.nan)
                sc = 100 if met == "dice" else 1
                better = [(d > 0) if met == "dice" else (d < 0) for d in ds]
                st.append(dict(pembanding=f"{B.PRETTY[m]} − {B.PRETTY[ref]}", set=SETN[which], metrik=met,
                               delta_rerata=round(sc * np.mean(ds), 3), delta_per_seed=[round(sc * d, 2) for d in ds],
                               lebih_baik_seed=f"{sum(better)}/{len(ds)}", p_wilcoxon_per_seed=ps))
st = pd.DataFrame(st)
if len(st): display(st); st.to_csv(os.path.join(OUT, "eval", "uji_P10_vs_rujukan.csv"), index=False)

# %% [markdown]
# ## 7. Grafik: Dice vs parameter, dan Dice per himpunan

# %%
fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
for a, col, sd, ttl in ((axes[0], "test_Dice", "test_std", "BUSI test"), (axes[1], "bb_Dice", "bb_std", "BUS-BRA (eksternal)")):
    for _, r in main.iterrows():
        ref = r.kelompok.startswith("rujukan")
        a.errorbar(r.params_M, r[col], yerr=r[sd], fmt="s" if ref else "o", ms=8, capsize=3,
                   color="#555555" if ref else "#1f6f8b", mfc="white" if ref else "#1f6f8b")
        a.annotate(r.model, (r.params_M, r[col]), textcoords="offset points", xytext=(6, 4), fontsize=8)
    a.set_xscale("log"); a.set_xlabel("parameter (M, skala log)"); a.set_ylabel("Dice (%)"); a.set_title(ttl)
    a.grid(alpha=0.3)
plt.suptitle("Semua model dilatih ulang dengan protokol yang sama (P6a, 3 seed; kotak = rujukan UNeXt/Rolling-UNet-S)",
             fontsize=9)
plt.tight_layout(); plt.savefig(os.path.join(OUT, "figures", "fig_P10_dice_vs_param.png"), dpi=140); plt.close()

# %%
tr = [result(m, s) for m in EVAL if m not in REFS for s in SEEDS]
eff = pd.DataFrame([dict(tag=r["tag"], params_M=r.get("params", np.nan) / 1e6, best_epoch=r["best_epoch"],
                         val_dice=100 * r["best_val"]["dice"], menit_latih=r["train_seconds"] / 60,
                         amp=r.get("amp", True)) for r in tr]).round(3)
display(eff); eff.to_csv(os.path.join(OUT, "eval", "latih_P10.csv"), index=False)


def md(df):
    df = df.reset_index() if not isinstance(df.index, pd.RangeIndex) else df
    cols = [str(c) for c in df.columns]
    out = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    return "\n".join(out + ["| " + " | ".join(str(v) for v in r.values) + " |" for _, r in df.iterrows()])


L = ["# Ringkasan Part 10 — pembanding arsitektur terpublikasi (dibuat otomatis)", "",
     f"- Resep P6a untuk semua model; epoch {EPOCHS}; seed {SEEDS}. Rujukan = UNeXt & Rolling-UNet-S P6a.",
     "- Model terpilih = Dice validasi rerata tertinggi: " + ", ".join(main[main.terpilih_validasi].model) + ".",
     "", "## Tabel utama (varian polos)", md(main), "", "## Uji berpasangan vs rujukan", md(st.astype(str)) if len(st) else "-",
     "", "## Semua varian", md(agg.round(2)), "", "## Pelatihan", md(eff)]
open(os.path.join(OUT, "RINGKASAN_P10.md"), "w", encoding="utf-8").write("\n".join(L))
print(f"evaluasi {time.time() - t0:.0f} dtk | SELESAI Part 10. Hasil di", OUT)
