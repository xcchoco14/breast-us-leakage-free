# %% [markdown]
# # Part 8: neck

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
    if os.path.exists(os.path.join(p, "usg_neck.py")): sys.path.insert(0, p)
try: sys.stdout.reconfigure(encoding="utf-8")
except Exception: pass
import numpy as np, pandas as pd, torch
from scipy.stats import wilcoxon
import matplotlib
if not os.path.isdir("/kaggle/input"): matplotlib.use("Agg")
import matplotlib.pyplot as plt
import usg_np as U, usg_torch as T, usg_plus as X, usg_arch as A, usg_neck as N
try: display
except NameError:
    def display(x): print(x.to_string() if hasattr(x, "to_string") else x)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("device:", device, "|", torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU")

# KONFIGURASI
QUICK_TEST = os.environ.get("P8_QUICK", "0") == "1"
SEEDS      = [41] if QUICK_TEST else [41, 1029, 3407]
MODELS     = ["unext", "rolling_s"]
EPOCHS     = 2 if QUICK_TEST else 400
HEAD_KW    = {"P6a": dict(ds=False, edge=False), "H-DS": dict(ds=True, edge=False), "H-DSE": dict(ds=True, edge=True)}
NECKS      = {"N-AG": dict(ag=True, aspp=False), "N-ASPP": dict(ag=False, aspp=True), "N-AGA": dict(ag=True, aspp=True)}
only = os.environ.get("P8_CONFIGS")
if only: NECKS = {k: v for k, v in NECKS.items() if k in only.split(",")}
AMP = True
OUT = os.path.join(WORK, "P8_quick" if QUICK_TEST else "P8")
for d in ("figures", "eval", os.path.join("eval", "perimage")): os.makedirs(os.path.join(OUT, d), exist_ok=True)


def ckpt(cfg, m, s):
    name = f"{cfg}_{m}_s{s}_best.pt"
    for d in (OUT, os.path.join(WORK, "P7"), os.path.join(WORK, "P6")):
        f = os.path.join(d, "ckpt", name)
        if os.path.exists(f): return f
    f = U.find_files(name)
    return f[0] if f else None


def val_dice(cfg, m):
    fs = []
    for s in [41, 1029, 3407]:
        f = os.path.join(WORK, "P7" if cfg != "P6a" else "P6", "results", f"{cfg}_{m}_s{s}.json")
        f = f if os.path.exists(f) else next(iter(U.find_files(f"{cfg}_{m}_s{s}.json")), None)
        if f: fs.append(f)
    return np.mean([json.load(open(f))["best_val"]["dice"] for f in fs]) if len(fs) == 3 else None


# pemilihan dasar per model dari Dice VALIDASI (bukan test)
BASE_OF = {}
env_base = os.environ.get("P8_BASE")
if env_base:
    BASE_OF = dict(kv.split("=") for kv in env_base.split(","))
else:
    for m in MODELS:
        vb = {c: val_dice(c, m) for c in HEAD_KW}
        vb = {c: v for c, v in vb.items() if v is not None}
        assert vb, "hasil Part 6/7 belum lengkap; set P8_BASE secara manual"
        BASE_OF[m] = max(vb, key=vb.get)
        print(f"dasar {T.PRETTY[m]}: Dice validasi", {c: round(100 * v, 2) for c, v in vb.items()}, "->", BASE_OF[m])
print(f"QUICK={QUICK_TEST} | dasar={BASE_OF} | neck={list(NECKS)} | keluaran {OUT}")
for m in MODELS:
    print(f"cek identitas saat init ({T.PRETTY[m]}): galat {N.check_identity_at_init(m):.1e}")

# %% [markdown]
# ## 1. Data

# %%
busi = np.load(U.find_one("busi_256.npz")); IM, MK = busi["imgs"], busi["masks"]
NAMES = [str(n) for n in busi["names"]]
splits = json.load(open(U.find_one("splits.json")))["B"]
BB = np.load(U.find_one("busbra_256.npz")); BB_IM, BB_MK = BB["imgs"], BB["masks"]
BB_NAMES = [str(n) for n in BB["names"]]

# %% [markdown]
# ## 2. Biaya inferensi: parameter, GMACs, latensi

# %%
cost = []
for m in MODELS:
    cost.append(dict(model=T.PRETTY[m], config="dasar (resmi)", **N.bench(T.build_model(m), device)))
    for cfg, nk in NECKS.items():
        cost.append(dict(model=T.PRETTY[m], config=cfg, **N.bench(N.build_model_n(m, **nk), device)))
cost = pd.DataFrame(cost)
for m in cost.model.unique():
    b = cost[(cost.model == m) & (cost.config == "dasar (resmi)")].iloc[0]
    cost.loc[cost.model == m, "Δparams_pct"] = (100 * (cost.params_M / b.params_M - 1)).round(1)
display(cost); cost.to_csv(os.path.join(OUT, "eval", "biaya_P8.csv"), index=False)

# %% [markdown]
# ## 3. Pelatihan

# %%
t_all = time.time()
for cfg, nk in NECKS.items():
    for s in SEEDS:
        sp = splits[str(s)]
        ti, vi, ei = (np.array(sp[k]) for k in ("train", "val", "test"))
        for m in MODELS:
            kw = dict(nk, **HEAD_KW[BASE_OF[m]])
            N.run_one_n(f"{cfg}_{m}_s{s}", m, (IM[ti], MK[ti]), (IM[vi], MK[vi]), (IM[ei], MK[ei]),
                        EPOCHS, OUT, device, kw, select="dice", amp=AMP,
                        extra_info=dict(config=cfg, base=BASE_OF[m], seed=s, quick=QUICK_TEST))
print(f"Total pelatihan: {(time.time() - t_all) / 3600:.2f} jam")

# %% [markdown]
# ## 4. Evaluasi: dasar vs N-AG vs N-ASPP vs N-AGA

# %%
def load_net(cfg, m, s):
    if cfg == "dasar":
        net = T.build_model(m).to(device); net.load_state_dict(torch.load(ckpt(BASE_OF[m], m, s), map_location=device))
        return net.eval()
    return N.load_infer(m, NECKS[cfg], ckpt(cfg, m, s), device)

VARIANTS = [("polos", 0, None), ("TTA+PP-massa", 1, "mass")]
EVAL_CFGS = ["dasar"] + [c for c in NECKS if all(ckpt(c, m, s) for m in MODELS for s in SEEDS)]
print("konfigurasi yang dievaluasi:", EVAL_CFGS)
t0 = time.time(); rows, perimg = [], {}
for cfg in EVAL_CFGS:
    for m in MODELS:
        ens = []
        for s in SEEDS:
            net = load_net(cfg, m, s)
            ei = np.array(splits[str(s)]["test"])
            for which, imgs, gt, names in (("test", IM[ei], MK[ei], [NAMES[i] for i in ei]), ("bb", BB_IM, BB_MK, BB_NAMES)):
                probs = X.predict_prob(net, imgs, device, amp=AMP)
                if which == "bb": ens.append(probs[1].astype(np.float32))
                for vname, tta, pp in VARIANTS:
                    df = X.metrics_fast(X.binarize(probs[tta], 0.5, pp), gt)
                    df.insert(0, "name", names)
                    perimg[(cfg, m, vname, which, s)] = df
                    df.to_csv(os.path.join(OUT, "eval", "perimage", f"{cfg}_{m}_{which}_{vname}_s{s}.csv"), index=False)
                    rows.append(dict(config=cfg, model=m, varian=vname, set=which, seed=s, Dice=100 * df.dice.mean(),
                                     IoU=100 * df.iou.mean(), HD95=df.hd95.mean(), gagal_total=100 * (df.dice < 0.1).mean()))
            del net; torch.cuda.empty_cache()
        df = X.metrics_fast(X.binarize(np.mean(ens, axis=0), 0.5, "mass"), BB_MK)
        rows.append(dict(config=cfg, model=m, varian="ensemble+TTA+PP-massa", set="bb", seed="ens", Dice=100 * df.dice.mean(),
                         IoU=100 * df.iou.mean(), HD95=df.hd95.mean(), gagal_total=100 * (df.dice < 0.1).mean()))
        print(f"  {cfg} {m} selesai ({time.time() - t0:.0f} dtk)", flush=True)
R = pd.DataFrame(rows)
R["base"] = R.model.map(BASE_OF)
R.to_csv(os.path.join(OUT, "eval", "semua_varian.csv"), index=False)
SETN = {"test": "BUSI test", "bb": "BUS-BRA (eksternal)"}
agg = (R.groupby(["set", "model", "config", "varian"], sort=False)
         .agg(Dice=("Dice", "mean"), Dice_std=("Dice", "std"), IoU=("IoU", "mean"), HD95=("HD95", "mean"),
              HD95_std=("HD95", "std"), gagal_total_pct=("gagal_total", "mean"), n=("seed", "count")).reset_index())
agg["set"] = agg["set"].map(SETN); agg["model"] = agg["model"].map(T.PRETTY)
display(agg.round(2)); agg.round(3).to_csv(os.path.join(OUT, "eval", "tabel_P8.csv"), index=False)
pv = agg.pivot_table(index=["set", "model", "varian"], columns="config", values="Dice", sort=False).round(2)
pv = pv[[c for c in EVAL_CFGS if c in pv.columns]]
display(pv); pv.to_csv(os.path.join(OUT, "eval", "ringkas_dice.csv"))
pf = agg.pivot_table(index=["set", "model", "varian"], columns="config", values="gagal_total_pct", sort=False).round(2)
pf = pf[[c for c in EVAL_CFGS if c in pf.columns]]
display(pf); pf.to_csv(os.path.join(OUT, "eval", "ringkas_gagal_total.csv"))

# %% [markdown]
# ## 5. Uji berpasangan terhadap dasar

# %%
st = []
for cfg in [c for c in EVAL_CFGS if c != "dasar"]:
    for m in MODELS:
        for which in ("test", "bb"):
            for met in ("dice", "hd95"):
                ds, ps = [], []
                for s in SEEDS:
                    d = perimg[(cfg, m, "polos", which, s)][met].values - perimg[("dasar", m, "polos", which, s)][met].values
                    ds.append(d.mean())
                    try: ps.append(round(float(wilcoxon(d).pvalue), 4))
                    except ValueError: ps.append(np.nan)
                sc = 100 if met == "dice" else 1
                st.append(dict(pembanding=f"{cfg} − dasar({BASE_OF[m]})", model=T.PRETTY[m], set=SETN[which], metrik=met,
                               delta_rerata=round(sc * np.mean(ds), 3), delta_per_seed=[round(sc * d, 2) for d in ds],
                               p_wilcoxon_per_seed=ps))
st = pd.DataFrame(st)
if len(st): display(st); st.to_csv(os.path.join(OUT, "eval", "uji_P8_vs_dasar.csv"), index=False)

# %% [markdown]
# ## 6. Peta attention gate (skip paling halus) pada kasus-kasus analisis kualitatif

# %%
CASES = [("busi", "benign/benign (28).png", "lesi gelap, batas tegas"),
         ("busi", "malignant/malignant (115).png", "tepi tidak beraturan"),
         ("busi", "malignant/malignant (173).png", "bayangan akustik"),
         ("bb", "bus_0468-l.png", "bercak positif palsu"),
         ("bb", "bus_0303-r.png", "lesi besar & samar")]
ag_cfgs = [c for c in ("N-AGA", "N-AG") if c in EVAL_CFGS]
if ag_cfgs:
    cfg = ag_cfgs[0]; s = SEEDS[0]
    src = {"busi": (IM, MK, NAMES), "bb": (BB_IM, BB_MK, BB_NAMES)}
    sel = [(src[d][0][src[d][2].index(n)], src[d][1][src[d][2].index(n)], t) for d, n, t in CASES if n in src[d][2]]
    imgs = np.stack([a for a, _, _ in sel]); gts = [b.astype(bool) for _, b, _ in sel]
    fig, ax = plt.subplots(len(MODELS) * 2, len(sel), figsize=(3 * len(sel), 6.2 * len(MODELS)))
    for mi, m in enumerate(MODELS):
        base = load_net("dasar", m, s); neck = load_net(cfg, m, s)
        pb = X.binarize(X.predict_prob(base, imgs, device)[0], 0.5, None).astype(bool)
        pn = X.binarize(X.predict_prob(neck, imgs, device)[0], 0.5, None).astype(bool)
        with torch.no_grad():
            xb = torch.from_numpy(imgs).permute(0, 3, 1, 2).contiguous().to(device)
            _, gates = neck(T.prep(xb), return_gates=True)
        gmap = gates[-1].squeeze(1).float().cpu().numpy()
        for j, (im, gt, t) in enumerate(sel):
            def over(p):
                o = im.copy().astype(float) / 255 * 0.7
                o[p & gt] = [0.1, 0.8, 0.2]; o[p & ~gt] = [0.9, 0.15, 0.1]; o[~p & gt] = [0.15, 0.4, 0.95]
                return o
            r = 2 * mi
            ax[r, j].imshow(np.concatenate([over(pb[j]), over(pn[j])], 1)); ax[r, j].axis("off")
            ax[r, j].set_title(f"{t}\n{T.PRETTY[m]}: dasar | {cfg}", fontsize=8)
            ax[r + 1, j].imshow(im[..., 0], cmap="gray"); ax[r + 1, j].imshow(gmap[j], cmap="jet", alpha=0.45, vmin=0, vmax=2)
            ax[r + 1, j].contour(gt, [0.5], colors="w", linewidths=0.8); ax[r + 1, j].axis("off")
            ax[r + 1, j].set_title("gerbang skip terhalus (0–2)", fontsize=8)
        del base, neck; torch.cuda.empty_cache()
    plt.suptitle(f"Hijau = TP, merah = FP, biru = FN; garis putih = ground truth. Seed {s}.", fontsize=9)
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "figures", "fig_attention_kasus.png"), dpi=130); plt.close()

# ringkasan grafik Dice
fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
for a, setn in zip(axes, SETN.values()):
    sub = agg[(agg.set == setn) & (agg.varian == "polos")]
    w = 0.8 / len(EVAL_CFGS)
    for k, cfg in enumerate(EVAL_CFGS):
        ss = sub[sub.config == cfg].set_index("model").reindex([T.PRETTY[m] for m in MODELS])
        a.bar(np.arange(len(MODELS)) + k * w, ss.Dice, w, yerr=ss.Dice_std, capsize=3, label=cfg)
    a.set_xticks(np.arange(len(MODELS)) + w * (len(EVAL_CFGS) - 1) / 2)
    a.set_xticklabels([f"{T.PRETTY[m]}\n(dasar={BASE_OF[m]})" for m in MODELS]); a.set_title(setn); a.set_ylabel("Dice (%)")
    a.set_ylim(max(0, sub.Dice.min() - 10), min(100, sub.Dice.max() + 6))
axes[0].legend(fontsize=8); plt.tight_layout(); plt.savefig(os.path.join(OUT, "figures", "fig_P8_vs_dasar.png"), dpi=140); plt.close()

# %%
tr = [json.load(open(p)) for p in sorted(glob.glob(os.path.join(OUT, "results", "*.json")))]
eff = pd.DataFrame([dict(tag=r["tag"], params_latih_M=r["params_train"] / 1e6, params_inferensi_M=r["params_infer"] / 1e6,
                         best_epoch=r["best_epoch"], val_dice=100 * r["best_val"]["dice"],
                         menit_latih=r["train_seconds"] / 60) for r in tr]).round(3)
display(eff); eff.to_csv(os.path.join(OUT, "eval", "latih_P8.csv"), index=False)

def md(df):
    df = df.reset_index() if not isinstance(df.index, pd.RangeIndex) else df
    cols = [str(c) if not isinstance(c, tuple) else " / ".join(map(str, c)) for c in df.columns]
    out = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    return "\n".join(out + ["| " + " | ".join(str(v) for v in r.values) + " |" for _, r in df.iterrows()])
L = ["# Ringkasan Part 8 — NECK (dibuat otomatis)", "",
     f"- Data P6a; epoch {EPOCHS}; seed {SEEDS}. Dasar per model (dipilih dari Dice validasi Part 7): "
     + ", ".join(f"{T.PRETTY[m]} = {BASE_OF[m]}" for m in MODELS) + ".",
     "- Neck: **N-AG** = attention gate di 4 skip; **N-ASPP** = ASPP ringan di bottleneck; **N-AGA** = keduanya. "
     "Head Langkah 1 milik dasar tetap dipakai saat latih.",
     "", "## Dice ringkas", md(pv), "", "## Gagal total (% citra Dice < 0,1)", md(pf), "",
     "## Uji berpasangan vs dasar", md(st.astype(str)) if len(st) else "-", "",
     "## Biaya inferensi (bs = 1, 256×256)", md(cost), "", "## Pelatihan", md(eff)]
open(os.path.join(OUT, "RINGKASAN_P8.md"), "w", encoding="utf-8").write("\n".join(L))
print(f"evaluasi {time.time() - t0:.0f} dtk | SELESAI Part 8. Hasil di", OUT)
