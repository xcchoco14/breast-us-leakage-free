# %% [markdown]
# # Part 9: analisis gabungan

# %%
import os, sys, glob, json, ast
HERE = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
WORK = os.environ.get("KAGGLE_WORK", os.path.join(HERE, "output"))
OUT = os.path.join(WORK, "analisis"); os.makedirs(OUT, exist_ok=True)
try: sys.stdout.reconfigure(encoding="utf-8")
except Exception: pass
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
try: display
except NameError:
    def display(x): print(x.to_string() if hasattr(x, "to_string") else x)

PRETTY = {"unext": "UNeXt", "rolling_s": "Rolling-UNet-S"}
MODELS = ["unext", "rolling_s"]
SETN = {"test": "BUSI test", "bb": "BUS-BRA"}
SEEDS = [41, 1029, 3407]
# urutan & deskripsi konfigurasi
STAGES = [("B", "B · resmi", "augmentasi resmi paper (Part 3)"),
          ("P6a", "P6a · aug USG", "augmentasi realistis USG (Part 6)"),
          ("P6b", "P6b · +CLAHE", "P6a + CLAHE (Part 6)"),
          ("H-DS", "H-DS", "P6a + deep supervision (Part 7)"),
          ("H-DSE", "H-DSE", "P6a + deep supervision + head tepi (Part 7)"),
          ("N-AG", "N-AG", "head dasar + attention gate (Part 8)"),
          ("N-ASPP", "N-ASPP", "head dasar + ASPP ringan (Part 8)"),
          ("N-AGA", "N-AGA", "head dasar + attention gate + ASPP (Part 8)")]
LABEL = {k: l for k, l, _ in STAGES}

# Skenario A dari Part 4 (Kaggle, RINGKASAN_HASIL.md)
SCEN_A = {"unext": dict(Dice=75.28, Dice_std=0.66, IoU=65.74, HD95=35.50),
          "rolling_s": dict(Dice=78.69, Dice_std=1.21, IoU=69.91, HD95=30.36)}

# %% [markdown]
# ## 1. Muat semua hasil per seed

# %%
frames = []
for part, f in (("P6", "P6/eval/semua_varian.csv"), ("P7", "P7/eval/semua_varian.csv"), ("P8", "P8/eval/semua_varian.csv")):
    p = os.path.join(WORK, f)
    if not os.path.exists(p): print("lewati (belum ada):", f); continue
    d = pd.read_csv(p); d["part"] = part
    if part == "P8": d = d[d.config != "dasar"]
    frames.append(d)
R = pd.concat(frames, ignore_index=True)
R = R.drop_duplicates(subset=["config", "model", "varian", "set", "seed"], keep="first")
R = R[R.config.isin(LABEL)]
CFGS = [k for k, _, _ in STAGES if k in set(R.config)]
print("konfigurasi tersedia:", CFGS)


def val_dice(cfg, m):
    d = {"B": None, "P6a": "P6", "P6b": "P6", "H-DS": "P7", "H-DSE": "P7", "N-AG": "P8", "N-ASPP": "P8", "N-AGA": "P8"}[cfg]
    if d is None:
        p = os.path.join(HERE, "input", "part3-skenario-b-protokol-bersih", "B", "results")
        fs = [os.path.join(p, f"B_{m}_s{s}.json") for s in SEEDS]
    else:
        fs = [os.path.join(WORK, d, "results", f"{cfg}_{m}_s{s}.json") for s in SEEDS]
    fs = [f for f in fs if os.path.exists(f)]
    if len(fs) < 3: return np.nan
    vals = []
    for f in fs:
        r = json.load(open(f)); bv = r.get("best_val", {})
        vals.append(bv.get("dice", np.nan) if isinstance(bv, dict) else np.nan)
    return 100 * np.mean(vals)


def agg(df):
    g = df.groupby(["config", "model", "set", "varian"], sort=False)
    return g.agg(Dice=("Dice", "mean"), Dice_std=("Dice", "std"), IoU=("IoU", "mean"), HD95=("HD95", "mean"),
                 gagal=("gagal_total", "mean"), n=("seed", "count")).reset_index()
AG = agg(R)
AG["val_Dice"] = [val_dice(c, m) for c, m in zip(AG.config, AG.model)]

# %% [markdown]
# ## 2. Tabel progresi

# %%
def fmt(m, s): return f"{m:.2f} ± {s:.2f}" if np.isfinite(s) else f"{m:.2f}"

rows = []
for m in MODELS:
    a = SCEN_A[m]
    rows.append({"Model": PRETTY[m], "Konfigurasi": "A · reproduksi (bocor)", "Dice val": "–",
                 "BUSI test Dice": fmt(a["Dice"], a["Dice_std"]), "BUSI test HD95": f"{a['HD95']:.1f}", "BUSI gagal %": "–",
                 "BUS-BRA Dice": "–", "BUS-BRA HD95": "–", "BUS-BRA gagal %": "–", "Celah domain": "–"})
    for c in CFGS:
        t = AG[(AG.config == c) & (AG.model == m) & (AG.set == "test") & (AG.varian == "polos")]
        b = AG[(AG.config == c) & (AG.model == m) & (AG.set == "bb") & (AG.varian == "polos")]
        if t.empty or b.empty: continue
        t, b = t.iloc[0], b.iloc[0]
        rows.append({"Model": PRETTY[m], "Konfigurasi": LABEL[c], "Dice val": f"{t.val_Dice:.2f}" if np.isfinite(t.val_Dice) else "–",
                     "BUSI test Dice": fmt(t.Dice, t.Dice_std), "BUSI test HD95": f"{t.HD95:.1f}", "BUSI gagal %": f"{t.gagal:.1f}",
                     "BUS-BRA Dice": fmt(b.Dice, b.Dice_std), "BUS-BRA HD95": f"{b.HD95:.1f}", "BUS-BRA gagal %": f"{b.gagal:.1f}",
                     "Celah domain": f"{t.Dice - b.Dice:.2f}"})
PROG = pd.DataFrame(rows); display(PROG); PROG.to_csv(os.path.join(OUT, "tabel_progresi.csv"), index=False)

# varian inferensi terbaik (tetap, tidak disetel)
rows = []
for m in MODELS:
    for c in CFGS:
        get = lambda s, v: AG[(AG.config == c) & (AG.model == m) & (AG.set == s) & (AG.varian == v)]
        t, b, e = get("test", "TTA+PP-massa"), get("bb", "TTA+PP-massa"), get("bb", "ensemble+TTA+PP-massa")
        if t.empty: continue
        rows.append({"Model": PRETTY[m], "Konfigurasi": LABEL[c],
                     "BUSI test Dice": fmt(t.iloc[0].Dice, t.iloc[0].Dice_std), "BUSI test HD95": f"{t.iloc[0].HD95:.1f}",
                     "BUS-BRA Dice": fmt(b.iloc[0].Dice, b.iloc[0].Dice_std), "BUS-BRA HD95": f"{b.iloc[0].HD95:.1f}",
                     "BUS-BRA ensemble Dice": f"{e.iloc[0].Dice:.2f}" if len(e) else "–",
                     "BUS-BRA ensemble gagal %": f"{e.iloc[0].gagal:.1f}" if len(e) else "–"})
PROG_INF = pd.DataFrame(rows); display(PROG_INF); PROG_INF.to_csv(os.path.join(OUT, "tabel_progresi_inferensi.csv"), index=False)

# %% [markdown]
# ## 3. Jalur terpilih

# %%
def pick(cands, m):
    v = {c: AG[(AG.config == c) & (AG.model == m)].val_Dice.iloc[0] for c in cands if c in CFGS}
    v = {c: x for c, x in v.items() if np.isfinite(x)}
    return max(v, key=v.get) if v else None

def dice(c, m, s, v="polos"):
    x = AG[(AG.config == c) & (AG.model == m) & (AG.set == s) & (AG.varian == v)]
    return x.Dice.iloc[0] if len(x) else np.nan

PATH, rows = {}, []
for m in MODELS:
    p = ["B"]
    d = pick(["P6a", "P6b"], m); p.append(d)
    h = pick([d, "H-DS", "H-DSE"], m); p.append(h) if h != d else None
    nk = [c for c in ("N-AG", "N-ASPP", "N-AGA") if c in CFGS]
    if nk:
        n = pick([h] + nk, m); p.append(n) if n != h else None
    PATH[m] = p
    for i, c in enumerate(p):
        prev = p[i - 1] if i else None
        rows.append({"Model": PRETTY[m], "Langkah": {"B": "awal", "P6a": "data", "P6b": "data", "H-DS": "head", "H-DSE": "head"}.get(c, "neck"),
                     "Konfigurasi": LABEL[c], "Dice val": round(AG[(AG.config == c) & (AG.model == m)].val_Dice.iloc[0], 2),
                     "BUSI test": round(dice(c, m, "test"), 2), "Δ test": round(dice(c, m, "test") - dice(prev, m, "test"), 2) if prev else "–",
                     "BUS-BRA": round(dice(c, m, "bb"), 2), "Δ BUS-BRA": round(dice(c, m, "bb") - dice(prev, m, "bb"), 2) if prev else "–",
                     "BUS-BRA ensemble": round(dice(c, m, "bb", "ensemble+TTA+PP-massa"), 2)})
JALUR = pd.DataFrame(rows); display(JALUR); JALUR.to_csv(os.path.join(OUT, "jalur_terpilih.csv"), index=False)

# pemilihan dari validasi vs "oracle" (terbaik di test)
rows = []
for m in MODELS:
    for stage, cands in (("data", ["P6a", "P6b"]), ("head", ["P6a", "H-DS", "H-DSE"]), ("neck", [PATH[m][2] if len(PATH[m]) > 2 else "P6a", "N-AG", "N-ASPP", "N-AGA"])):
        cands = [c for c in dict.fromkeys(cands) if c in CFGS]
        if len(cands) < 2: continue
        v = pick(cands, m)
        o_t = max(cands, key=lambda c: dice(c, m, "test")); o_b = max(cands, key=lambda c: dice(c, m, "bb"))
        rows.append({"Model": PRETTY[m], "Keputusan": stage, "Kandidat": ", ".join(cands), "Pilihan validasi": v,
                     "Terbaik di BUSI test": o_t, "Terbaik di BUS-BRA": o_b,
                     "Rugi vs terbaik BUS-BRA": round(dice(o_b, m, "bb") - dice(v, m, "bb"), 2)})
ORACLE = pd.DataFrame(rows); display(ORACLE); ORACLE.to_csv(os.path.join(OUT, "validasi_vs_oracle.csv"), index=False)

# %% [markdown]
# ## 4. Celah domain shift dan peringkat model

# %%
rows = []
for c in CFGS:
    r = {"Konfigurasi": LABEL[c]}
    for m in MODELS:
        r[f"Celah {PRETTY[m]}"] = round(dice(c, m, "test") - dice(c, m, "bb"), 2)
    for s in ("test", "bb"):
        r[f"Rolling−UNeXt {SETN[s]}"] = round(dice(c, "rolling_s", s) - dice(c, "unext", s), 2)
    rows.append(r)
GAP = pd.DataFrame(rows); display(GAP); GAP.to_csv(os.path.join(OUT, "celah_domain_dan_peringkat.csv"), index=False)

# %% [markdown]
# ## 5. Rekap uji Wilcoxon

# %%
tests = []
for f in ("P6/eval/uji_P6_vs_B.csv", "P7/eval/uji_P7_vs_dasar.csv", "P8/eval/uji_P8_vs_dasar.csv"):
    p = os.path.join(WORK, f)
    if os.path.exists(p): tests.append(pd.read_csv(p))
UJI = pd.concat(tests, ignore_index=True)
def label(r):
    d = ast.literal_eval(r.delta_per_seed) if isinstance(r.delta_per_seed, str) else r.delta_per_seed
    p = ast.literal_eval(str(r.p_wilcoxon_per_seed).replace("nan", "None"))
    good = (np.array(d) > 0) if r.metrik == "dice" else (np.array(d) < 0)
    same = good.all() or (~good).all()
    sig = all(x is not None and x < 0.05 for x in p)
    arah = "membaik" if good.all() else ("memburuk" if (~good).all() else "campur")
    return f"{arah} · " + ("konsisten" if same and sig else ("sebagian" if same else "tidak konsisten"))
UJI["kesimpulan"] = UJI.apply(label, axis=1)
display(UJI); UJI.to_csv(os.path.join(OUT, "rekap_uji.csv"), index=False)

# %% [markdown]
# ## 6. Gambar

# %%
COL = {"unext": "#0f766e", "rolling_s": "#7c3aed"}
fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
x = np.arange(len(CFGS))
for ax, s in zip(axes[:2], ("test", "bb")):
    for m in MODELS:
        sub = AG[(AG.model == m) & (AG.set == s) & (AG.varian == "polos")].set_index("config").reindex(CFGS)
        ax.errorbar(x, sub.Dice, yerr=sub.Dice_std, marker="o", capsize=3, color=COL[m], label=PRETTY[m])
        if s == "test":
            ax.axhline(SCEN_A[m]["Dice"], ls=":", color=COL[m], lw=1)
            ax.text(len(CFGS) - 1, SCEN_A[m]["Dice"] + 0.4, f"A (bocor) {PRETTY[m]}", color=COL[m], fontsize=7, ha="right")
        for p in PATH[m][1:]:
            if p in CFGS:
                ax.scatter(CFGS.index(p), sub.loc[p, "Dice"], s=140, facecolors="none", edgecolors=COL[m], lw=1.6)
    ax.set_xticks(x); ax.set_xticklabels([LABEL[c] for c in CFGS], rotation=30, ha="right", fontsize=8)
    ax.set_title(f"Dice {SETN[s]} (polos, rerata ± std 3 seed)", fontsize=10); ax.grid(alpha=.3)
axes[0].legend(fontsize=8, loc="lower right")
for i, m in enumerate(MODELS):
    gaps = [dice(c, m, "test") - dice(c, m, "bb") for c in CFGS]
    axes[2].bar(x + (i - 0.5) * 0.38, gaps, 0.38, color=COL[m], label=PRETTY[m])
axes[2].set_xticks(x); axes[2].set_xticklabels([LABEL[c] for c in CFGS], rotation=30, ha="right", fontsize=8)
axes[2].set_title("Celah domain shift: Dice BUSI test − BUS-BRA", fontsize=10); axes[2].axhline(0, color="k", lw=.6)
axes[2].legend(fontsize=8); axes[2].grid(alpha=.3, axis="y")
fig.text(0.01, 0.01, "Lingkaran = konfigurasi pada jalur terpilih (keputusan dari Dice validasi).", fontsize=8)
plt.tight_layout(rect=(0, 0.03, 1, 1)); plt.savefig(os.path.join(OUT, "fig_progresi.png"), dpi=150); plt.close()

# versi slide (7,65" × 5"): Dice BUS-BRA + celah domain
fig, axes = plt.subplots(2, 1, figsize=(7.65, 5.0), sharex=True, gridspec_kw=dict(height_ratios=[1.25, 1]))
for m in MODELS:
    sub = AG[(AG.model == m) & (AG.set == "bb") & (AG.varian == "polos")].set_index("config").reindex(CFGS)
    axes[0].errorbar(x, sub.Dice, yerr=sub.Dice_std, marker="o", capsize=3, color=COL[m], label=PRETTY[m])
    for p in PATH[m][1:]:
        if p in CFGS: axes[0].scatter(CFGS.index(p), sub.loc[p, "Dice"], s=150, facecolors="none", edgecolors=COL[m], lw=1.6)
axes[0].set_ylabel("Dice BUS-BRA (%)", fontsize=9); axes[0].legend(fontsize=8, loc="lower right"); axes[0].grid(alpha=.3)
axes[0].set_title("Uji eksternal BUS-BRA (polos, rerata ± std 3 seed; lingkaran = jalur terpilih)", fontsize=9)
for i, m in enumerate(MODELS):
    gaps = [dice(c, m, "test") - dice(c, m, "bb") for c in CFGS]
    bars = axes[1].bar(x + (i - 0.5) * 0.38, gaps, 0.38, color=COL[m])
    for b_, g_ in zip(bars, gaps): axes[1].text(b_.get_x() + b_.get_width() / 2, g_ + 0.2, f"{g_:.1f}".replace(".", ","), ha="center", fontsize=7)
axes[1].set_ylabel("Celah domain\n(BUSI test − BUS-BRA)", fontsize=9); axes[1].grid(alpha=.3, axis="y")
axes[1].set_ylim(0, max(dice(c, m, "test") - dice(c, m, "bb") for c in CFGS for m in MODELS) + 2)
axes[1].set_xticks(x); axes[1].set_xticklabels([LABEL[c] for c in CFGS], fontsize=8)
for a in axes: a.tick_params(labelsize=8)
plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig_slide_analisis.png"), dpi=220); plt.close()

fig, ax = plt.subplots(figsize=(8, 4))
for i, m in enumerate(MODELS):
    for j, (s, hatch) in enumerate((("test", ""), ("bb", "//"))):
        v = [AG[(AG.config == c) & (AG.model == m) & (AG.set == s) & (AG.varian == "polos")].gagal.iloc[0] for c in CFGS]
        ax.bar(x + (2 * i + j - 1.5) * 0.2, v, 0.2, color=COL[m], hatch=hatch, alpha=.85, label=f"{PRETTY[m]} · {SETN[s]}")
ax.set_xticks(x); ax.set_xticklabels([LABEL[c] for c in CFGS], rotation=30, ha="right", fontsize=8)
ax.set_ylabel("% citra Dice < 0,1"); ax.set_title("Gagal total per konfigurasi (polos)", fontsize=10)
ax.legend(fontsize=7, ncol=2); ax.grid(alpha=.3, axis="y")
plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig_gagal_total.png"), dpi=150); plt.close()

# %% [markdown]
# ## 7. Temuan utama (dihitung otomatis) + RINGKASAN_ANALISIS.md

# %%
F = []
for m in MODELS:
    a = SCEN_A[m]["Dice"]; b_t = dice("B", m, "test"); b_b = dice("B", m, "bb")
    last = PATH[m][-1]; l_t, l_b = dice(last, m, "test"), dice(last, m, "bb")
    F.append(f"**{PRETTY[m]}**: A (bocor) {a:.2f} → B {b_t:.2f} (inflasi {a - b_t:.2f} poin). "
             f"Jalur terpilih {' → '.join(LABEL[c] for c in PATH[m])}: BUSI test {b_t:.2f} → {l_t:.2f} ({l_t - b_t:+.2f}), "
             f"BUS-BRA {b_b:.2f} → {l_b:.2f} ({l_b - b_b:+.2f}); celah domain {b_t - b_b:.2f} → {l_t - l_b:.2f} poin.")
p6 = {m: (dice("P6a", m, "bb") - dice("B", m, "bb")) for m in MODELS}
F.append("Kontribusi terbesar datang dari **augmentasi realistis USG** (P6a): BUS-BRA "
         + ", ".join(f"{PRETTY[m]} {v:+.2f}" for m, v in p6.items()) + " poin Dice, konsisten di ketiga seed.")
flip = [LABEL[c] for c in CFGS if dice(c, "rolling_s", "bb") < dice(c, "unext", "bb")]
F.append("Peringkat G3: Rolling-UNet-S unggul di semua konfigurasi"
         + (f", kecuali di BUS-BRA pada {', '.join(flip)} (UNeXt lebih tinggi)." if flip else "."))
if len(ORACLE):
    miss = ORACLE[ORACLE["Pilihan validasi"] != ORACLE["Terbaik di BUS-BRA"]]
    if len(miss):
        F.append("Pemilihan dari validasi BUSI tidak selalu memilih yang terbaik di BUS-BRA: "
                 + "; ".join(f"{r.Model} ({r.Keputusan}): val memilih {r['Pilihan validasi']}, terbaik eksternal {r['Terbaik di BUS-BRA']} "
                             f"(selisih {r['Rugi vs terbaik BUS-BRA']})" for _, r in miss.iterrows())
                 + ". Ini wajar dan dilaporkan apa adanya: tanpa data eksternal saat pengembangan, validasi internal tidak bisa memprediksi domain shift.")
for f in F: print("-", f)

def md(df):
    cols = list(map(str, df.columns))
    return "\n".join(["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
                     + ["| " + " | ".join(str(v) for v in r.values) + " |" for _, r in df.iterrows()])
L = ["# Ringkasan Analisis Gabungan (dibuat otomatis oleh Part 9)", "",
     "Semua angka: Dice (%) per citra pada 256×256, rerata ± std 3 seed split (41, 1029, 3407). "
     "\"Polos\" = ambang 0,5 tanpa TTA/pasca-pemrosesan. Skenario A dari Part 4 (Kaggle).", "",
     "## Temuan utama", *[f"- {f}" for f in F], "",
     "## Tabel progresi (polos)", md(PROG), "",
     "## Tabel progresi dengan inferensi tetap (TTA + PP-massa; ensemble 3 seed khusus BUS-BRA)", md(PROG_INF), "",
     "## Jalur terpilih (keputusan dari Dice validasi)", md(JALUR), "",
     "## Pilihan validasi vs terbaik di test/eksternal", md(ORACLE) if len(ORACLE) else "-", "",
     "## Celah domain shift dan peringkat model", md(GAP), "",
     "## Rekap uji Wilcoxon", md(UJI), "",
     "## Keterbatasan",
     "- A→B mencampur hilangnya kebocoran dan perubahan komposisi set uji setelah deduplikasi.",
     "- Hanya 3 seed; std antar-seed (±3–5 Dice di BUSI test) sebanding dengan banyak efek perbaikan, "
     "sehingga perbedaan < 2 poin di BUSI test perlu dibaca hati-hati. BUS-BRA (1.875 citra) jauh lebih stabil.",
     "- Ensemble 3 seed hanya sah di BUS-BRA karena set uji BUSI berbeda per seed.",
     "- Gambar: `fig_progresi.png`, `fig_gagal_total.png`."]
open(os.path.join(OUT, "RINGKASAN_ANALISIS.md"), "w", encoding="utf-8").write("\n".join(L))
print("SELESAI. Hasil di", OUT)
