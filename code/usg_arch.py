"""Head bantu: deep supervision dan head tepi."""
import os, time, json, math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import usg_torch as T
import usg_plus as X


class AuxHeads(nn.Module):
    def __init__(self, ds_ch=(), edge_ch=None):
        super().__init__()
        self.ds = nn.ModuleList([nn.Conv2d(c, 1, 1) for c in ds_ch])
        self.edge = None
        if edge_ch:
            self.edge = nn.Sequential(nn.Conv2d(edge_ch, edge_ch, 3, padding=1), nn.BatchNorm2d(edge_ch),
                                      nn.ReLU(inplace=True), nn.Conv2d(edge_ch, 1, 1))

    def forward(self, ds_feats, edge_feat, size):
        ds = [F.interpolate(h(f), size=size, mode="bilinear", align_corners=False) for h, f in zip(self.ds, ds_feats)]
        ed = self.edge(edge_feat) if self.edge is not None else None
        return ds, ed


class UNextH(T.UNext):
    def __init__(self, ds=True, edge=True, **kw):
        super().__init__(num_classes=1, input_channels=3, img_size=256, **kw)
        self.aux = AuxHeads(ds_ch=(160, 128, 32) if ds else (), edge_ch=16 if edge else None)

    def forward(self, x):
        B = x.shape[0]
        out = F.relu(F.max_pool2d(self.ebn1(self.encoder1(x)), 2, 2)); t1 = out
        out = F.relu(F.max_pool2d(self.ebn2(self.encoder2(out)), 2, 2)); t2 = out
        out = F.relu(F.max_pool2d(self.ebn3(self.encoder3(out)), 2, 2)); t3 = out
        out, H, W = self.patch_embed3(out)
        for blk in self.block1: out = blk(out, H, W)
        out = self.norm3(out); out = out.reshape(B, H, W, -1).permute(0, 3, 1, 2).contiguous(); t4 = out
        out, H, W = self.patch_embed4(out)
        for blk in self.block2: out = blk(out, H, W)
        out = self.norm4(out); out = out.reshape(B, H, W, -1).permute(0, 3, 1, 2).contiguous()
        out = F.relu(F.interpolate(self.dbn1(self.decoder1(out)), scale_factor=(2, 2), mode='bilinear'))
        out = torch.add(out, t4); _, _, H, W = out.shape
        out = out.flatten(2).transpose(1, 2)
        for blk in self.dblock1: out = blk(out, H, W)
        out = self.dnorm3(out); out = out.reshape(B, H, W, -1).permute(0, 3, 1, 2).contiguous()
        f16 = out
        out = F.relu(F.interpolate(self.dbn2(self.decoder2(out)), scale_factor=(2, 2), mode='bilinear'))
        out = torch.add(out, t3); _, _, H, W = out.shape
        out = out.flatten(2).transpose(1, 2)
        for blk in self.dblock2: out = blk(out, H, W)
        out = self.dnorm4(out); out = out.reshape(B, H, W, -1).permute(0, 3, 1, 2).contiguous()
        f8 = out
        out = F.relu(F.interpolate(self.dbn3(self.decoder3(out)), scale_factor=(2, 2), mode='bilinear'))
        out = torch.add(out, t2); f4 = out
        out = F.relu(F.interpolate(self.dbn4(self.decoder4(out)), scale_factor=(2, 2), mode='bilinear'))
        out = torch.add(out, t1)
        out = F.relu(F.interpolate(self.decoder5(out), scale_factor=(2, 2), mode='bilinear'))
        main = self.final(out)
        if not self.training:
            return main
        ds, ed = self.aux([f16, f8, f4][:len(self.aux.ds)], out, main.shape[-2:])
        return main, ds, ed


class RollingSH(T.Rolling_Unet_S):
    def __init__(self, ds=True, edge=True, **kw):
        super().__init__(num_classes=1, input_channels=3, img_size=256, **kw)
        self.aux = AuxHeads(ds_ch=(128, 64, 32) if ds else (), edge_ch=8 if edge else None)

    def forward(self, x):
        B = x.shape[0]
        out = self.conv1(x); t1 = out; out = self.pool1(out)
        out = self.conv2(out); t2 = out; out = self.pool2(out)
        out = self.conv3(out); t3 = out; out = self.pool3(out)
        out, H, W = self.FIBlock1(out)
        for blk in self.block1: out = blk(out, H, W)
        out = self.norm1(out); out = out.reshape(B, H, W, -1).permute(0, 3, 1, 2).contiguous(); t4 = out
        out = self.pool4(out)
        out, H, W = self.FIBlock2(out)
        for blk in self.block2: out = blk(out, H, W)
        out = self.norm2(out); out = out.reshape(B, H, W, -1).permute(0, 3, 1, 2).contiguous()
        out, H, W = self.FIBlock3(out)
        out = out.reshape(B, H, W, -1).permute(0, 3, 1, 2).contiguous()
        out = F.interpolate(out, scale_factor=(2, 2), mode='bilinear')
        out = torch.add(out, t4); out = out.flatten(2).transpose(1, 2)
        for blk in self.block3: out = blk(out, H * 2, W * 2)
        out = self.norm3(out); out = out.reshape(B, H * 2, W * 2, -1).permute(0, 3, 1, 2).contiguous()
        f8 = out
        out = F.interpolate(F.relu(self.dbn4(self.FIBlock4(out))), scale_factor=(2, 2), mode='bilinear')
        out = torch.add(out, t3); f4 = out
        out = F.interpolate(self.decoder3(out), scale_factor=(2, 2), mode='bilinear')
        out = torch.add(out, t2); f2 = out
        out = F.interpolate(self.decoder2(out), scale_factor=(2, 2), mode='bilinear')
        out = torch.add(out, t1)
        out = self.decoder1(out)
        main = self.final(out)
        if not self.training:
            return main
        ds, ed = self.aux([f8, f4, f2][:len(self.aux.ds)], out, main.shape[-2:])
        return main, ds, ed


ARCH = {"unext": UNextH, "rolling_s": RollingSH}


def build_model_v(name, ds=True, edge=True, fast_roll=True):
    m = ARCH[name](ds=ds, edge=edge)
    if fast_roll:
        for mod in m.modules():
            if type(mod) is T.Lo2:
                mod.__class__ = T.Lo2Fast
    return m


def count_params_inference(model):
    """Parameter yang dipakai saat inferensi (head tambahan tidak dihitung)."""
    return sum(p.numel() for n, p in model.named_parameters() if not n.startswith("aux."))


def check_identical_to_official(name, device="cpu"):
    """Bobot dasar disalin ke model resmi -> output eval harus identik."""
    torch.manual_seed(0)
    a = build_model_v(name).eval().to(device)
    b = T.build_model(name).eval().to(device)
    b.load_state_dict({k: v for k, v in a.state_dict().items() if not k.startswith("aux.")})
    x = torch.randn(2, 3, 256, 256, device=device)
    with torch.no_grad():
        return (a(x) - b(x)).abs().max().item()


def edge_target(y, k=3):
    """Gradien morfologi (dilasi - erosi) -> batas lesi lebar ~2 piksel."""
    dil = F.max_pool2d(y, k, 1, k // 2)
    ero = -F.max_pool2d(-y, k, 1, k // 2)
    return (dil - ero).clamp(0, 1)


def _dice_loss(logits, t):
    p = torch.sigmoid(logits.float()).flatten(1); t = t.flatten(1)
    return 1 - ((2 * (p * t).sum(1) + 1e-5) / (p.sum(1) + t.sum(1) + 1e-5)).mean()


class HeadLoss(nn.Module):
    def __init__(self, ds_w=(0.2, 0.3, 0.4), edge_w=0.5):
        super().__init__()
        self.base = T.BCEDiceLoss(); self.ds_w = ds_w; self.edge_w = edge_w

    def forward(self, out, y):
        if not isinstance(out, tuple):
            return self.base(out, y)
        main, ds, ed = out
        loss = self.base(main, y)
        for w, d in zip(self.ds_w, ds):
            loss = loss + w * self.base(d, y)
        if ed is not None:
            e = edge_target(y)
            pw = ((e.numel() - e.sum()) / (e.sum() + 1)).clamp(max=50)
            bce = F.binary_cross_entropy_with_logits(ed.float(), e, pos_weight=pw)
            loss = loss + self.edge_w * (0.5 * bce + _dice_loss(ed, e))
        return loss


def run_one_v(tag, model_name, tr, va, te, epochs, outdir, device, build_kwargs, aug="p6", select="dice",
              amp=True, train_seed=1029, bs=8, lr=1e-4, wd=1e-4, log_every=50, extra_info=None):
    for d in ("results", "ckpt", "perimage"): os.makedirs(os.path.join(outdir, d), exist_ok=True)
    res_path = os.path.join(outdir, "results", tag + ".json")
    if os.path.exists(res_path):
        print(f"[skip] {tag} sudah ada"); return json.load(open(res_path))
    T.seed_all(train_seed)
    Xtr, Ytr = T.to_gpu(*tr, device)
    Xva, Yva = T.to_gpu(*va, device)
    model = build_model_v(model_name, **build_kwargs).to(device)
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
    crit, crit_val, scaler = HeadLoss(), T.BCEDiceLoss(), T._scaler(device, amp)
    N = Xtr.shape[0]; n_it = N // bs
    hist, best, best_state = [], None, None
    t0 = time.time()
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(N, device=device)
        loss_acc = torch.zeros((), device=device)
        for it in range(n_it):
            idx = perm[it * bs:(it + 1) * bs]
            if aug == "resmi":
                xb, yb = T.augment(T.prep(Xtr[idx]), Ytr[idx].float())
            else:
                x01, yb = X.augment_plus(Xtr[idx].float() / 255., Ytr[idx].float())
                xb = X.norm_imnet(x01)
            opt.zero_grad(set_to_none=True)
            with T._autocast(device, amp):
                out = model(xb)
            loss = crit(out, yb)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            loss_acc += loss.detach()
        sched.step()
        v = T.eval_fast(model, Xva, Yva, crit_val, device, amp=amp)
        rec = dict(epoch=ep, train_loss=(loss_acc / n_it).item(), **{f"val_{k}": x for k, x in v.items()})
        hist.append(rec)
        if not np.isfinite(rec["train_loss"]):
            if amp and device.type == "cuda":
                print(f"[{tag}] loss NaN dengan AMP -> ulang fp32")
                del model, opt, Xtr, Ytr, Xva, Yva; torch.cuda.empty_cache()
                return run_one_v(tag, model_name, tr, va, te, epochs, outdir, device, build_kwargs, aug, select,
                                 False, train_seed, bs, lr, wd, log_every, extra_info)
            raise RuntimeError(f"[{tag}] loss NaN pada epoch {ep}")
        if best is None or v[select] > best[select]:
            best = dict(v, epoch=ep)
            best_state = {k: t.detach().cpu().clone() for k, t in model.state_dict().items()}
        if ep % log_every == 0 or ep == epochs - 1:
            print(f"[{tag}] ep {ep + 1:>3}/{epochs} loss {rec['train_loss']:.4f} | val dice {v['dice']:.4f} "
                  f"| best {best[select]:.4f}@{best['epoch'] + 1} | {(time.time() - t0) / 60:.1f} mnt", flush=True)
    train_sec = time.time() - t0
    # simpan HANYA bobot inferensi
    infer_state = {k: v for k, v in best_state.items() if not k.startswith("aux.")}
    torch.save(infer_state, os.path.join(outdir, "ckpt", f"{tag}_best.pt"))
    net = T.build_model(model_name).to(device); net.load_state_dict(infer_state)
    df, _ = T.evaluate_full(net, te[0], te[1], device, amp=amp)
    df.to_csv(os.path.join(outdir, "perimage", f"{tag}_best.csv"), index=False)
    out = dict(tag=tag, model=model_name, epochs=epochs, train_seconds=train_sec, best_epoch=best["epoch"] + 1,
               best_val=best, eval_best=T.summarize(df), history=hist, build=build_kwargs, aug=aug,
               params_train=sum(p.numel() for p in model.parameters()), params_infer=count_params_inference(model),
               extra=extra_info or {})
    json.dump(out, open(res_path, "w"))
    print(f"[selesai] {tag}: {train_sec / 60:.1f} mnt | test dice {out['eval_best']['dice']:.4f} "
          f"hd95 {out['eval_best']['hd95']:.2f}", flush=True)
    del model, net, opt, Xtr, Ytr, Xva, Yva
    if device.type == "cuda": torch.cuda.empty_cache()
    return out
