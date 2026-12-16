"""Pelatihan model pembanding."""
import os, time, json
import numpy as np
import torch
import torch.nn as nn
import usg_torch as T
import usg_plus as X


class FirstOut(nn.Module):
    """MK-UNet resmi mengembalikan list [p4]"""
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        y = self.net(x)
        return y[0] if isinstance(y, (list, tuple)) else y


def _zoo():
    import zoo
    return zoo


ZOO = {
    "ukan":      dict(pretty="U-KAN",     ref="Li dkk., AAAI 2025",
                      build=lambda: _zoo().ukan.UKAN(1, 3, False, embed_dims=[128, 160, 256])),
    "cmunext":   dict(pretty="CMUNeXt",   ref="Tang dkk., ISBI 2024", build=lambda: _zoo().cmunext.cmunext()),
    "cmunext_s": dict(pretty="CMUNeXt-S", ref="Tang dkk., ISBI 2024", build=lambda: _zoo().cmunext.cmunext_s()),
    "mkunet":    dict(pretty="MK-UNet",   ref="Rahman dkk., ICCVW 2025",
                      build=lambda: FirstOut(_zoo().mkunet.MK_UNet(num_classes=1, in_channels=3))),
    "lvunet":    dict(pretty="LV-UNet",   ref="Jiang dkk., BIBM 2024", build=lambda: _zoo().lvunet.LV_UNet()),
}
PRETTY = dict(T.PRETTY, **{k: v["pretty"] for k, v in ZOO.items()})


def build_any(name):
    return ZOO[name]["build"]() if name in ZOO else T.build_model(name)


def param_groups(name, model, lr=1e-4, wd=1e-4, kan_lr=1e-2, kan_wd=1e-4):
    """Sama untuk semua model"""
    ps = [p for p in model.parameters() if p.requires_grad]
    if name != "ukan":
        return [dict(params=ps, lr=lr, weight_decay=wd)]
    kan, other = [], []
    for n, p in model.named_parameters():
        if p.requires_grad:
            (kan if ("layer" in n.lower() and "fc" in n.lower()) else other).append(p)
    return [dict(params=other, lr=lr, weight_decay=wd), dict(params=kan, lr=kan_lr, weight_decay=kan_wd)]


def run_one_bench(tag, model_name, tr, va, te, epochs, outdir, device, select="dice", amp=True,
                  train_seed=1029, bs=8, lr=1e-4, wd=1e-4, log_every=50, extra_info=None):
    for d in ("results", "ckpt", "perimage"): os.makedirs(os.path.join(outdir, d), exist_ok=True)
    res_path = os.path.join(outdir, "results", tag + ".json")
    if os.path.exists(res_path):
        print(f"[skip] {tag} sudah ada"); return json.load(open(res_path))
    T.seed_all(train_seed)
    Xtr, Ytr = T.to_gpu(*tr, device)
    Xva, Yva = T.to_gpu(*va, device)
    model = build_any(model_name).to(device)
    opt = torch.optim.Adam(param_groups(model_name, model, lr, wd))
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
            x01, yb = X.augment_plus(Xtr[idx].float() / 255., Ytr[idx].float())
            xb = X.norm_imnet(x01)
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
                return run_one_bench(tag, model_name, tr, va, te, epochs, outdir, device, select, False,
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
               best_val=best, eval_best=T.summarize(df), history=hist, amp=amp,
               params=T.count_params(model), extra=extra_info or {})
    json.dump(out, open(res_path, "w"))
    print(f"[selesai] {tag}: {train_sec / 60:.1f} mnt | test dice {out['eval_best']['dice']:.4f} "
          f"hd95 {out['eval_best']['hd95']:.2f}", flush=True)
    del model, opt, Xtr, Ytr, Xva, Yva
    if device.type == "cuda": torch.cuda.empty_cache()
    return out


def load_net(name, ckpt_path, device):
    net = build_any(name).to(device)
    net.load_state_dict(torch.load(ckpt_path, map_location=device))
    return net.eval()


def bench(model, device, n=50):
    """params (M), GMACs (256×256), latensi GPU & CPU bs=1 (ms)."""
    model = model.eval()
    p = T.count_params(model) / 1e6
    g = T.gmacs(model)
    lat_cpu = T.latency_ms(model, torch.device("cpu"), n=10, warm=3)
    lat_gpu = T.latency_ms(model, device, n=n) if device.type == "cuda" else float("nan")
    return dict(params_M=round(p, 4), GMACs=round(g, 3), lat_gpu_ms=round(lat_gpu, 2), lat_cpu_ms=round(lat_cpu, 1))
