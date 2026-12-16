"""Augmentasi USG, CLAHE, TTA, dan pasca-pemrosesan."""
import os, math, time, json, random
import numpy as np
import torch
import torch.nn.functional as F
import cv2
from scipy import ndimage as ndi
import usg_torch as T


def clahe_batch(imgs, clip=2.0, tile=8):
    """imgs (N,H,W,3) uint8 -> CLAHE pada kanal abu-abu, disalin ke 3 kanal (uint8)."""
    cl = cv2.createCLAHE(clipLimit=clip, tileGridSize=(tile, tile))
    out = np.empty_like(imgs)
    for i, im in enumerate(imgs):
        g = cv2.cvtColor(im, cv2.COLOR_RGB2GRAY)
        out[i] = np.repeat(cl.apply(g)[..., None], 3, axis=2)
    return out


def _uniform(n, a, b, dev):
    return torch.empty(n, device=dev).uniform_(a, b)


def _gauss_blur(x, sigma):
    k = int(2 * math.ceil(2 * sigma) + 1)
    t = torch.arange(k, device=x.device, dtype=x.dtype) - k // 2
    g = torch.exp(-t ** 2 / (2 * sigma ** 2)); g = g / g.sum()
    C = x.shape[1]
    x = F.conv2d(F.pad(x, (k // 2, k // 2, 0, 0), mode="reflect"), g.view(1, 1, 1, k).repeat(C, 1, 1, 1), groups=C)
    x = F.conv2d(F.pad(x, (0, 0, k // 2, k // 2), mode="reflect"), g.view(1, 1, k, 1).repeat(C, 1, 1, 1), groups=C)
    return x


def augment_plus(x, y, rot_deg=15, scale=(0.85, 1.15), shift=0.08, p_geo=0.7, p_int=0.8,
                 p_blur=0.25, p_speckle=0.5):
    """x: float (B,3,H,W) dalam [0,1]; y: float (B,1,H,W) {0,1}."""
    B, _, H, W = x.shape
    dev = x.device
    # 1) flip horizontal
    f = (torch.rand(B, device=dev) < 0.5).view(B, 1, 1, 1)
    x = torch.where(f, x.flip(3), x); y = torch.where(f, y.flip(3), y)
    # 2) affine kecil: rotasi, skala, geser
    a = (torch.rand(B, device=dev) < p_geo).float()
    ang = _uniform(B, -rot_deg, rot_deg, dev) * math.pi / 180 * a
    sc = 1 + (_uniform(B, scale[0], scale[1], dev) - 1) * a
    tx, ty = _uniform(B, -shift, shift, dev) * a, _uniform(B, -shift, shift, dev) * a
    cos, sin = torch.cos(ang) / sc, torch.sin(ang) / sc
    theta = torch.stack([torch.stack([cos, -sin, tx], 1), torch.stack([sin, cos, ty], 1)], 1)
    grid = F.affine_grid(theta, list(x.shape), align_corners=False)
    x = F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    y = F.grid_sample(y, grid, mode="nearest", padding_mode="zeros", align_corners=False)
    # 3) intensitas: kecerahan, kontras, gamma
    pi = (torch.rand(B, device=dev) < p_int).view(B, 1, 1, 1)
    br = _uniform(B, -0.12, 0.12, dev).view(B, 1, 1, 1)
    ct = _uniform(B, 0.75, 1.25, dev).view(B, 1, 1, 1)
    gm = torch.exp(_uniform(B, math.log(0.7), math.log(1.5), dev)).view(B, 1, 1, 1)
    mu = x.mean((1, 2, 3), keepdim=True)
    xi = ((x - mu) * ct + mu + br).clamp(1e-4, 1) ** gm
    x = torch.where(pi, xi, x)
    pb = (torch.rand(B, device=dev) < p_blur).view(B, 1, 1, 1)
    if pb.any():
        x = torch.where(pb, _gauss_blur(x, float(np.random.uniform(0.5, 1.2))), x)
    ps = (torch.rand(B, device=dev) < p_speckle).view(B, 1, 1, 1)
    sg = _uniform(B, 0.05, 0.20, dev).view(B, 1, 1, 1)
    n = F.interpolate(torch.randn(B, 1, H // 2, W // 2, device=dev), size=(H, W), mode="bilinear", align_corners=False)
    x = torch.where(ps, x * (1 + sg * n), x)
    return x.clamp(0, 1), (y > 0.5).float()


def norm_imnet(x01):
    mean = torch.tensor(T.IMNET_MEAN, device=x01.device).view(1, 3, 1, 1)
    std = torch.tensor(T.IMNET_STD, device=x01.device).view(1, 3, 1, 1)
    return (x01 - mean) / std


def run_one_plus(tag, model_name, tr, va, te, epochs, outdir, device, select="dice", amp=True,
                 train_seed=1029, bs=8, lr=1e-4, wd=1e-4, log_every=50, extra_info=None):
    for d in ("results", "ckpt", "perimage"): os.makedirs(os.path.join(outdir, d), exist_ok=True)
    res_path = os.path.join(outdir, "results", tag + ".json")
    if os.path.exists(res_path):
        print(f"[skip] {tag} sudah ada"); return json.load(open(res_path))
    T.seed_all(train_seed)
    Xtr, Ytr = T.to_gpu(*tr, device)
    Xva, Yva = T.to_gpu(*va, device)
    model = T.build_model(model_name).to(device)
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
    crit, scaler = T.BCEDiceLoss(), T._scaler(device, amp)
    N = Xtr.shape[0]; n_it = N // bs
    hist, best, best_state = [], None, None
    t0 = time.time()
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(N, device=device)
        loss_acc = torch.zeros((), device=device)
        for it in range(n_it):
            idx = perm[it * bs:(it + 1) * bs]
            x01, yb = augment_plus(Xtr[idx].float() / 255., Ytr[idx].float())
            xb = norm_imnet(x01)
            opt.zero_grad(set_to_none=True)
            with T._autocast(device, amp):
                out = model(xb)
            loss = crit(out, yb)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            loss_acc += loss.detach()
        sched.step()
        v = T.eval_fast(model, Xva, Yva, crit, device, amp=amp)
        rec = dict(epoch=ep, train_loss=(loss_acc / n_it).item(), **{f"val_{k}": x for k, x in v.items()})
        hist.append(rec)
        if not np.isfinite(rec["train_loss"]):
            if amp and device.type == "cuda":
                print(f"[{tag}] loss NaN dengan AMP -> ulang fp32")
                del model, opt, Xtr, Ytr, Xva, Yva; torch.cuda.empty_cache()
                return run_one_plus(tag, model_name, tr, va, te, epochs, outdir, device, select, False,
                                    train_seed, bs, lr, wd, log_every, extra_info)
            raise RuntimeError(f"[{tag}] loss NaN pada epoch {ep}")
        if best is None or v[select] > best[select]:
            best = dict(v, epoch=ep)
            best_state = {k: t.detach().cpu().clone() for k, t in model.state_dict().items()}
        if ep % log_every == 0 or ep == epochs - 1:
            print(f"[{tag}] ep {ep + 1:>3}/{epochs} loss {rec['train_loss']:.4f} | val dice {v['dice']:.4f} "
                  f"| best {best[select]:.4f}@{best['epoch'] + 1} | {(time.time() - t0) / 60:.1f} mnt", flush=True)
    train_sec = time.time() - t0
    torch.save(best_state, os.path.join(outdir, "ckpt", f"{tag}_best.pt"))
    model.load_state_dict(best_state)
    df, _ = T.evaluate_full(model, te[0], te[1], device, amp=amp)
    df.to_csv(os.path.join(outdir, "perimage", f"{tag}_best.csv"), index=False)
    out = dict(tag=tag, model=model_name, epochs=epochs, train_seconds=train_sec, best_epoch=best["epoch"] + 1,
               best_val=best, eval_best=T.summarize(df), history=hist, extra=extra_info or {})
    json.dump(out, open(res_path, "w"))
    print(f"[selesai] {tag}: {train_sec / 60:.1f} mnt | test dice {out['eval_best']['dice']:.4f} "
          f"hd95 {out['eval_best']['hd95']:.2f}", flush=True)
    del model, opt, Xtr, Ytr, Xva, Yva
    if device.type == "cuda": torch.cuda.empty_cache()
    return out


@torch.no_grad()
def predict_prob(net, imgs, device, bs=32, amp=True):
    """-> (prob, prob_tta_hflip) float16 (N,H,W)."""
    net.eval(); p0, p1 = [], []
    for i in range(0, len(imgs), bs):
        xb = T.prep(torch.from_numpy(imgs[i:i + bs]).permute(0, 3, 1, 2).contiguous().to(device))
        with T._autocast(device, amp):
            a = torch.sigmoid(net(xb).float())
            b = torch.sigmoid(net(torch.flip(xb, (3,))).float()).flip((3,))
        p0.append(a.squeeze(1).cpu().numpy().astype(np.float16))
        p1.append(((a + b) / 2).squeeze(1).cpu().numpy().astype(np.float16))
    return np.concatenate(p0), np.concatenate(p1)


def _pp(prob, thr, how):
    m = prob > thr
    if not m.any():
        m = prob >= 0.5 * float(prob.max())
    lab, n = ndi.label(m)
    if n > 1:
        if how == "largest":
            k = np.argmax(np.bincount(lab.ravel())[1:]) + 1
        else:
            k = np.argmax(ndi.sum(prob, lab, index=np.arange(1, n + 1))) + 1
        m = lab == k
    return ndi.binary_fill_holes(m).astype(np.uint8)


def metrics_fast(preds, gts, workers=8):
    """Sama dengan usg_np.per_image_metrics, tetapi HD95 dihitung paralel (thread)."""
    import pandas as pd
    from concurrent.futures import ThreadPoolExecutor
    import usg_np as U
    di = [U.dice_iou(p, g) for p, g in zip(preds, gts)]
    with ThreadPoolExecutor(workers) as ex:
        hd = list(ex.map(U.hd95, preds, gts))
    return pd.DataFrame({"dice": [d for d, _ in di], "iou": [i for _, i in di], "hd95": hd})


def binarize(probs, thr=0.5, pp=None):
    """pp: None | 'largest' | 'mass'"""
    if pp is None:
        return (probs.astype(np.float32) > thr).astype(np.uint8)
    return np.stack([_pp(p.astype(np.float32), thr, pp) for p in probs])
