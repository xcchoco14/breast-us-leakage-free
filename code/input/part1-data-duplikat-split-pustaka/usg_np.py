"""Data, deteksi duplikat, split, dan metrik."""
import os, re, glob, json, math
import numpy as np
import pandas as pd
import cv2
from scipy import ndimage as ndi

IMG_SIZE = 256
IN_ROOT = os.environ.get("KAGGLE_IN", "/kaggle/input")
WORK = os.environ.get("KAGGLE_WORK", "/kaggle/working")
IMG_EXT = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")


def natural_key(s):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", s)]


def find_files(pattern, roots=None):
    """Cari file secara rekursif di /kaggle/input dan /kaggle/working."""
    roots = roots or [WORK, IN_ROOT]
    out = []
    for r in roots:
        out += glob.glob(os.path.join(r, "**", pattern), recursive=True)
    # buang duplikat path
    seen, res = set(), []
    for p in out:
        rp = os.path.realpath(p)
        if rp not in seen:
            seen.add(rp)
            res.append(p)
    return sorted(res, key=natural_key)


def find_one(name):
    c = find_files(name)
    if not c:
        raise FileNotFoundError(
            f"'{name}' tidak ditemukan. Pastikan output Part sebelumnya sudah "
            f"ditambahkan lewat 'Add Input > Notebook Output Files'.")
    return c[0]


def _imread_rgb(path):
    im = cv2.imread(path, cv2.IMREAD_COLOR)
    if im is None:
        raise IOError(f"gagal membaca {path}")
    return cv2.cvtColor(im, cv2.COLOR_BGR2RGB)


def _imread_gray(path):
    im = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if im is None:
        raise IOError(f"gagal membaca {path}")
    return im


def _resize_pair(img, mask, size):
    img_r = cv2.resize(img, (size, size), interpolation=cv2.INTER_LINEAR)
    m_r = cv2.resize(mask, (size, size), interpolation=cv2.INTER_NEAREST)
    return img_r, m_r


def describe_input(root=None, max_depth=3, max_items=12):
    root = root or IN_ROOT
    if not os.path.isdir(root):
        print(f"  [!] {root} tidak ada"); return
    def rec(p, d):
        try:
            items = sorted(os.listdir(p), key=natural_key)
        except Exception as e:
            print("  " * d + f"(tak bisa dibuka: {e})"); return
        for it in items[:max_items]:
            fp = os.path.join(p, it)
            print("  " * d + ("[D] " if os.path.isdir(fp) else "    ") + it)
            if os.path.isdir(fp) and d < max_depth:
                rec(fp, d + 1)
        if len(items) > max_items:
            print("  " * d + f"... (+{len(items) - max_items} lagi)")
    print(f"Isi {root}:"); rec(root, 1)


def find_busi_root(search_root=None):
    """Folder yang berisi sub-folder benign/ dan malignant/ (Dataset_BUSI_with_GT)."""
    search_root = search_root or IN_ROOT
    for dp, dn, _ in os.walk(search_root, followlinks=True):
        low = {d.lower() for d in dn}
        if "benign" in low and "malignant" in low:
            return dp
    return None


def load_busi(root, size=IMG_SIZE, classes=("benign", "malignant")):
    sub = {d.lower(): d for d in os.listdir(root)}
    imgs, masks, names, cls, hw, n_masks = [], [], [], [], [], []
    for cid, cname in enumerate(classes):
        d = os.path.join(root, sub[cname])
        files = [f for f in os.listdir(d)
                 if f.lower().endswith(IMG_EXT) and "_mask" not in f.lower()]
        files.sort(key=natural_key)
        for f in files:
            stem = os.path.splitext(f)[0]
            img = _imread_rgb(os.path.join(d, f))
            h, w = img.shape[:2]
            m = np.zeros((h, w), np.uint8)
            mps = sorted(glob.glob(os.path.join(glob.escape(d), glob.escape(stem) + "_mask*")),
                         key=natural_key)
            for mp in mps:
                mm = _imread_gray(mp)
                if mm.shape != (h, w):
                    mm = cv2.resize(mm, (w, h), interpolation=cv2.INTER_NEAREST)
                m |= (mm > 127).astype(np.uint8)
            img_r, m_r = _resize_pair(img, m, size)
            imgs.append(img_r); masks.append(m_r)
            names.append(f"{cname}/{f}"); cls.append(cid); hw.append((h, w)); n_masks.append(len(mps))
    return dict(imgs=np.stack(imgs), masks=np.stack(masks), names=np.array(names),
                cls=np.array(cls), orig_hw=np.array(hw), n_masks=np.array(n_masks))


def find_busbra_root(search_root=None):
    """Folder yang berisi 'Images' dan 'Masks' dengan nama file bus_*.png."""
    search_root = search_root or IN_ROOT
    for dp, dn, _ in os.walk(search_root, followlinks=True):
        low = {d.lower(): d for d in dn}
        if "images" in low and "masks" in low:
            fs = os.listdir(os.path.join(dp, low["images"]))
            if any(f.lower().startswith("bus_") for f in fs):
                return dp
    return None


def _bb_key(fname):
    s = os.path.splitext(fname)[0].lower()
    return re.sub(r"^(bus|mask)[_\-]?", "", s)


def load_busbra(root, size=IMG_SIZE):
    low = {d.lower(): d for d in os.listdir(root)}
    img_dir, msk_dir = os.path.join(root, low["images"]), os.path.join(root, low["masks"])
    ifiles = sorted([f for f in os.listdir(img_dir) if f.lower().endswith(IMG_EXT)], key=natural_key)
    mmap = {_bb_key(f): f for f in os.listdir(msk_dir) if f.lower().endswith(IMG_EXT)}
    imgs, masks, names, keep_files = [], [], [], []
    for f in ifiles:
        k = _bb_key(f)
        if k not in mmap:
            continue
        img = _imread_rgb(os.path.join(img_dir, f))
        m = (_imread_gray(os.path.join(msk_dir, mmap[k])) > 127).astype(np.uint8)
        if m.shape != img.shape[:2]:
            m = cv2.resize(m, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
        img_r, m_r = _resize_pair(img, m, size)
        imgs.append(img_r); masks.append(m_r); names.append(f); keep_files.append(f)
    # metadata (bus_data.csv) -> sejajarkan dengan urutan citra
    meta = pd.DataFrame({"file": names})
    csvs = glob.glob(os.path.join(root, "**", "bus_data.csv"), recursive=True) + \
           glob.glob(os.path.join(root, "**", "*.csv"), recursive=True)
    for cp in csvs:
        try:
            df = pd.read_csv(cp)
        except Exception:
            continue
        idcol = next((c for c in df.columns if c.strip().lower() == "id"), None)
        if idcol is None:
            continue
        df["_key"] = df[idcol].astype(str).map(_bb_key)
        meta["_key"] = [ _bb_key(f) for f in names ]
        if meta["_key"].isin(df["_key"]).mean() > 0.5:
            meta = meta.merge(df.drop_duplicates("_key"), on="_key", how="left").drop(columns=["_key"])
            break
    dev_col = next((c for c in meta.columns if any(t in c.lower() for t in ("device", "scanner", "manufact"))), None)
    return dict(imgs=np.stack(imgs), masks=np.stack(masks), names=np.array(names),
                meta=meta, device_col=dev_col)


def signatures(imgs, s=64):
    V = []
    for im in imgs:
        g = cv2.cvtColor(im, cv2.COLOR_RGB2GRAY)
        g = cv2.resize(g, (s, s), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
        V.append(g)
    V = np.stack(V)
    V -= V.mean(1, keepdims=True)
    V /= (np.linalg.norm(V, axis=1, keepdims=True) + 1e-8)
    return V


def ncc_matrix(V):
    return V @ V.T


def group_by_threshold(S, thr):
    """Union-find"""
    n = S.shape[0]
    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    ii, jj = np.where(np.triu(S >= thr, k=1))
    for i, j in zip(ii, jj):
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[max(ri, rj)] = min(ri, rj)
    roots = np.array([find(i) for i in range(n)])
    _, labels = np.unique(roots, return_inverse=True)
    return labels


def dup_sensitivity(S, thrs=(0.80, 0.85, 0.90, 0.95, 0.98, 0.99)):
    rows = []
    n = S.shape[0]
    for t in thrs:
        lab = group_by_threshold(S, t)
        sizes = np.bincount(lab)
        in_dup = int(sizes[sizes >= 2].sum())
        rows.append(dict(ncc_threshold=t, n_grup=len(sizes), n_grup_duplikat=int((sizes >= 2).sum()),
                         n_citra_dalam_grup_duplikat=in_dup,
                         persen_citra_duplikat=round(100 * in_dup / n, 2),
                         n_citra_redundan=int(n - len(sizes)),
                         ukuran_grup_terbesar=int(sizes.max())))
    return pd.DataFrame(rows)


def make_splits_A(n, seed, test_size=0.2):
    """Protokol paper: split acak per citra 80/20 (val == test)."""
    from sklearn.model_selection import train_test_split
    tr, va = train_test_split(np.arange(n), test_size=test_size, random_state=seed)
    return dict(train=tr.tolist(), val=va.tolist())


def make_splits_B(idx, y, groups, seed):
    """Protokol bersih"""
    from sklearn.model_selection import StratifiedGroupKFold
    idx, y, groups = np.asarray(idx), np.asarray(y), np.asarray(groups)
    s1 = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    trva, te = next(iter(s1.split(idx, y, groups)))
    s2 = StratifiedGroupKFold(n_splits=8, shuffle=True, random_state=seed)
    tr, va = next(iter(s2.split(idx[trva], y[trva], groups[trva])))
    tr, va = trva[tr], trva[va]
    out = dict(train=idx[tr].tolist(), val=idx[va].tolist(), test=idx[te].tolist())
    g = lambda ii: set(groups[ii].tolist())
    assert not (g(tr) & g(va)) and not (g(tr) & g(te)) and not (g(va) & g(te)), "grup bocor antar split!"
    return out


EPS = 1e-5
_CROSS = ndi.generate_binary_structure(2, 1)


def dice_iou(pred, gt):
    pred, gt = pred.astype(bool), gt.astype(bool)
    inter = float((pred & gt).sum())
    p, g = float(pred.sum()), float(gt.sum())
    dice = (2 * inter + EPS) / (p + g + EPS)
    iou = (inter + EPS) / (p + g - inter + EPS)
    return dice, iou


def hd95(pred, gt):
    """HD95 (piksel) gaya MedPy: persentil-95 dari gabungan jarak permukaan dua arah."""
    pred, gt = pred.astype(bool), gt.astype(bool)
    if not pred.any() and not gt.any():
        return 0.0
    if not pred.any() or not gt.any():
        return float(np.hypot(*pred.shape))
    pb = pred ^ ndi.binary_erosion(pred, structure=_CROSS)
    gb = gt ^ ndi.binary_erosion(gt, structure=_CROSS)
    dt_g = ndi.distance_transform_edt(~gb)
    dt_p = ndi.distance_transform_edt(~pb)
    d = np.concatenate([dt_g[pb], dt_p[gb]])
    return float(np.percentile(d, 95))


def per_image_metrics(preds, gts, with_hd95=True):
    """preds, gts: (N,H,W) biner. Mengembalikan DataFrame per citra."""
    rows = []
    for p, g in zip(preds, gts):
        d, i = dice_iou(p, g)
        rows.append((d, i, hd95(p, g) if with_hd95 else np.nan))
    return pd.DataFrame(rows, columns=["dice", "iou", "hd95"])


def summarize(df):
    return {k: float(df[k].mean()) for k in ("dice", "iou", "hd95") if k in df}
