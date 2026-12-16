"""Neck: attention gate dan ASPP ringan."""
import os, time, json
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import usg_torch as T
import usg_plus as X
import usg_arch as A


class AttnGate(nn.Module):
    def __init__(self, c, ci=None):
        super().__init__()
        ci = ci or max(c // 2, 8)
        self.wg = nn.Sequential(nn.Conv2d(c, ci, 1, bias=False), nn.BatchNorm2d(ci))
        self.wx = nn.Sequential(nn.Conv2d(c, ci, 1, bias=False), nn.BatchNorm2d(ci))
        self.psi = nn.Conv2d(ci, 1, 1)
        nn.init.zeros_(self.psi.weight); nn.init.zeros_(self.psi.bias)

    def forward(self, g, x):
        a = 2 * torch.sigmoid(self.psi(F.relu(self.wg(g) + self.wx(x), inplace=True)))
        return x * a

    @torch.no_grad()
    def gate(self, g, x):
        """Peta perhatian (B,1,H,W) untuk visualisasi."""
        return 2 * torch.sigmoid(self.psi(F.relu(self.wg(g) + self.wx(x))))


class LiteASPP(nn.Module):
    def __init__(self, c, rates=(1, 2, 4), red=4):
        super().__init__()
        cb = c // red
        def cbr(conv, ch): return nn.Sequential(conv, nn.BatchNorm2d(ch), nn.ReLU(inplace=True))
        br = [cbr(nn.Conv2d(c, cb, 1, bias=False), cb)]
        for r in rates:
            br.append(nn.Sequential(nn.Conv2d(c, c, 3, padding=r, dilation=r, groups=c, bias=False),
                                    cbr(nn.Conv2d(c, cb, 1, bias=False), cb)))
        self.branches = nn.ModuleList(br)
        self.pool = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(c, cb, 1), nn.ReLU(inplace=True))
        self.proj = nn.Sequential(nn.Conv2d(cb * (len(rates) + 2), c, 1, bias=False), nn.BatchNorm2d(c))
        nn.init.zeros_(self.proj[1].weight)

    def forward(self, x):
        h, w = x.shape[-2:]
        ys = [b(x) for b in self.branches] + [self.pool(x).expand(-1, -1, h, w)]
        return x + self.proj(torch.cat(ys, 1))


def _id_gate(g, x): return x
def _id(x): return x


class UNextN(T.UNext):
    SKIP_CH = (160, 128, 32, 16)

    def __init__(self, ag=True, aspp=True, ds=False, edge=False, **kw):
        super().__init__(num_classes=1, input_channels=3, img_size=256, **kw)
        self.ag = nn.ModuleList([AttnGate(c) for c in self.SKIP_CH]) if ag else None
        self.aspp = LiteASPP(256, rates=(1, 2, 3)) if aspp else None
        self.aux = A.AuxHeads(ds_ch=(160, 128, 32) if ds else (), edge_ch=16 if edge else None)

    def _g(self, i, g, x): return self.ag[i](g, x) if self.ag is not None else x

    def forward(self, x, return_gates=False):
        B = x.shape[0]; gates = []
        out = F.relu(F.max_pool2d(self.ebn1(self.encoder1(x)), 2, 2)); t1 = out
        out = F.relu(F.max_pool2d(self.ebn2(self.encoder2(out)), 2, 2)); t2 = out
        out = F.relu(F.max_pool2d(self.ebn3(self.encoder3(out)), 2, 2)); t3 = out
        out, H, W = self.patch_embed3(out)
        for blk in self.block1: out = blk(out, H, W)
        out = self.norm3(out); out = out.reshape(B, H, W, -1).permute(0, 3, 1, 2).contiguous(); t4 = out
        out, H, W = self.patch_embed4(out)
        for blk in self.block2: out = blk(out, H, W)
        out = self.norm4(out); out = out.reshape(B, H, W, -1).permute(0, 3, 1, 2).contiguous()
        if self.aspp is not None: out = self.aspp(out)
        out = F.relu(F.interpolate(self.dbn1(self.decoder1(out)), scale_factor=(2, 2), mode='bilinear'))
        if return_gates and self.ag is not None: gates.append(self.ag[0].gate(out, t4))
        out = torch.add(out, self._g(0, out, t4)); _, _, H, W = out.shape
        out = out.flatten(2).transpose(1, 2)
        for blk in self.dblock1: out = blk(out, H, W)
        out = self.dnorm3(out); out = out.reshape(B, H, W, -1).permute(0, 3, 1, 2).contiguous(); f16 = out
        out = F.relu(F.interpolate(self.dbn2(self.decoder2(out)), scale_factor=(2, 2), mode='bilinear'))
        if return_gates and self.ag is not None: gates.append(self.ag[1].gate(out, t3))
        out = torch.add(out, self._g(1, out, t3)); _, _, H, W = out.shape
        out = out.flatten(2).transpose(1, 2)
        for blk in self.dblock2: out = blk(out, H, W)
        out = self.dnorm4(out); out = out.reshape(B, H, W, -1).permute(0, 3, 1, 2).contiguous(); f8 = out
        out = F.relu(F.interpolate(self.dbn3(self.decoder3(out)), scale_factor=(2, 2), mode='bilinear'))
        if return_gates and self.ag is not None: gates.append(self.ag[2].gate(out, t2))
        out = torch.add(out, self._g(2, out, t2)); f4 = out
        out = F.relu(F.interpolate(self.dbn4(self.decoder4(out)), scale_factor=(2, 2), mode='bilinear'))
        if return_gates and self.ag is not None: gates.append(self.ag[3].gate(out, t1))
        out = torch.add(out, self._g(3, out, t1))
        out = F.relu(F.interpolate(self.decoder5(out), scale_factor=(2, 2), mode='bilinear'))
        main = self.final(out)
        if return_gates: return main, gates
        if not self.training or (not len(self.aux.ds) and self.aux.edge is None):
            return main
        ds, ed = self.aux([f16, f8, f4][:len(self.aux.ds)], out, main.shape[-2:])
        return main, ds, ed


class RollingSN(T.Rolling_Unet_S):
    SKIP_CH = (128, 64, 32, 16)

    def __init__(self, ag=True, aspp=True, ds=False, edge=False, **kw):
        super().__init__(num_classes=1, input_channels=3, img_size=256, **kw)
        self.ag = nn.ModuleList([AttnGate(c) for c in self.SKIP_CH]) if ag else None
        self.aspp = LiteASPP(256, rates=(1, 2, 4)) if aspp else None
        self.aux = A.AuxHeads(ds_ch=(128, 64, 32) if ds else (), edge_ch=8 if edge else None)

    def _g(self, i, g, x): return self.ag[i](g, x) if self.ag is not None else x

    def forward(self, x, return_gates=False):
        B = x.shape[0]; gates = []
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
        if self.aspp is not None: out = self.aspp(out)
        out, H, W = self.FIBlock3(out)
        out = out.reshape(B, H, W, -1).permute(0, 3, 1, 2).contiguous()
        out = F.interpolate(out, scale_factor=(2, 2), mode='bilinear')
        if return_gates and self.ag is not None: gates.append(self.ag[0].gate(out, t4))
        out = torch.add(out, self._g(0, out, t4)); out = out.flatten(2).transpose(1, 2)
        for blk in self.block3: out = blk(out, H * 2, W * 2)
        out = self.norm3(out); out = out.reshape(B, H * 2, W * 2, -1).permute(0, 3, 1, 2).contiguous(); f8 = out
        out = F.interpolate(F.relu(self.dbn4(self.FIBlock4(out))), scale_factor=(2, 2), mode='bilinear')
        if return_gates and self.ag is not None: gates.append(self.ag[1].gate(out, t3))
        out = torch.add(out, self._g(1, out, t3)); f4 = out
        out = F.interpolate(self.decoder3(out), scale_factor=(2, 2), mode='bilinear')
        if return_gates and self.ag is not None: gates.append(self.ag[2].gate(out, t2))
        out = torch.add(out, self._g(2, out, t2)); f2 = out
        out = F.interpolate(self.decoder2(out), scale_factor=(2, 2), mode='bilinear')
        if return_gates and self.ag is not None: gates.append(self.ag[3].gate(out, t1))
        out = torch.add(out, self._g(3, out, t1))
        out = self.decoder1(out)
        main = self.final(out)
        if return_gates: return main, gates
        if not self.training or (not len(self.aux.ds) and self.aux.edge is None):
            return main
        ds, ed = self.aux([f8, f4, f2][:len(self.aux.ds)], out, main.shape[-2:])
        return main, ds, ed


ARCH = {"unext": UNextN, "rolling_s": RollingSN}


def build_model_n(name, ag=True, aspp=True, ds=False, edge=False, fast_roll=True):
    m = ARCH[name](ag=ag, aspp=aspp, ds=ds, edge=edge)
    if fast_roll:
        for mod in m.modules():
            if type(mod) is T.Lo2:
                mod.__class__ = T.Lo2Fast
    return m


def count_params_inference(model):
    return sum(p.numel() for n, p in model.named_parameters() if not n.startswith("aux."))


@torch.no_grad()
def check_identity_at_init(name, device="cpu"):
    torch.manual_seed(0)
    a = build_model_n(name, ag=True, aspp=True).eval().to(device)
    b = T.build_model(name).eval().to(device)
    b.load_state_dict({k: v for k, v in a.state_dict().items()
                       if not k.startswith(("aux.", "ag.", "aspp."))})
    x = torch.randn(2, 3, 256, 256, device=device)
    return (a(x) - b(x)).abs().max().item()


def bench(model, device, n=50):
    """params inferensi (M), GMACs, latensi GPU bs=1 (ms), latensi CPU bs=1 (ms)."""
    model = model.eval()
    p = count_params_inference(model) / 1e6
    g = T.gmacs(model)
    lat_cpu = T.latency_ms(model, torch.device("cpu"), n=10, warm=3)
    lat_gpu = T.latency_ms(model, device, n=n) if device.type == "cuda" else float("nan")
    return dict(params_M=round(p, 4), GMACs=round(g, 3), lat_gpu_ms=round(lat_gpu, 2), lat_cpu_ms=round(lat_cpu, 1))


def run_one_n(tag, model_name, tr, va, te, epochs, outdir, device, build_kwargs, select="dice",
              amp=True, train_seed=1029, bs=8, lr=1e-4, wd=1e-4, log_every=50, extra_info=None):
    for d in ("results", "ckpt", "perimage"): os.makedirs(os.path.join(outdir, d), exist_ok=True)
    res_path = os.path.join(outdir, "results", tag + ".json")
    if os.path.exists(res_path):
        print(f"[skip] {tag} sudah ada"); return json.load(open(res_path))
    T.seed_all(train_seed)
    Xtr, Ytr = T.to_gpu(*tr, device)
    Xva, Yva = T.to_gpu(*va, device)
    model = build_model_n(model_name, **build_kwargs).to(device)
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
    crit, crit_val, scaler = A.HeadLoss(), T.BCEDiceLoss(), T._scaler(device, amp)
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
        v = T.eval_fast(model, Xva, Yva, crit_val, device, amp=amp)
        rec = dict(epoch=ep, train_loss=(loss_acc / n_it).item(), **{f"val_{k}": x for k, x in v.items()})
        hist.append(rec)
        if not np.isfinite(rec["train_loss"]):
            if amp and device.type == "cuda":
                print(f"[{tag}] loss NaN dengan AMP -> ulang fp32")
                del model, opt, Xtr, Ytr, Xva, Yva; torch.cuda.empty_cache()
                return run_one_n(tag, model_name, tr, va, te, epochs, outdir, device, build_kwargs, select,
                                 False, train_seed, bs, lr, wd, log_every, extra_info)
            raise RuntimeError(f"[{tag}] loss NaN pada epoch {ep}")
        if best is None or v[select] > best[select]:
            best = dict(v, epoch=ep)
            best_state = {k: t.detach().cpu().clone() for k, t in model.state_dict().items()}
        if ep % log_every == 0 or ep == epochs - 1:
            print(f"[{tag}] ep {ep + 1:>3}/{epochs} loss {rec['train_loss']:.4f} | val dice {v['dice']:.4f} "
                  f"| best {best[select]:.4f}@{best['epoch'] + 1} | {(time.time() - t0) / 60:.1f} mnt", flush=True)
    train_sec = time.time() - t0
    infer_state = {k: v for k, v in best_state.items() if not k.startswith("aux.")}
    torch.save(infer_state, os.path.join(outdir, "ckpt", f"{tag}_best.pt"))
    net = load_infer(model_name, build_kwargs, os.path.join(outdir, "ckpt", f"{tag}_best.pt"), device)
    df, _ = T.evaluate_full(net, te[0], te[1], device, amp=amp)
    df.to_csv(os.path.join(outdir, "perimage", f"{tag}_best.csv"), index=False)
    out = dict(tag=tag, model=model_name, epochs=epochs, train_seconds=train_sec, best_epoch=best["epoch"] + 1,
               best_val=best, eval_best=T.summarize(df), history=hist, build=build_kwargs,
               params_train=sum(p.numel() for p in model.parameters()), params_infer=count_params_inference(model),
               extra=extra_info or {})
    json.dump(out, open(res_path, "w"))
    print(f"[selesai] {tag}: {train_sec / 60:.1f} mnt | test dice {out['eval_best']['dice']:.4f} "
          f"hd95 {out['eval_best']['hd95']:.2f}", flush=True)
    del model, net, opt, Xtr, Ytr, Xva, Yva
    if device.type == "cuda": torch.cuda.empty_cache()
    return out


def load_infer(model_name, build_kwargs, path, device):
    """Model inferensi (tanpa head tambahan) + bobot checkpoint."""
    kw = {k: v for k, v in build_kwargs.items() if k in ("ag", "aspp")}
    net = build_model_n(model_name, **kw).to(device).eval()
    net.load_state_dict(torch.load(path, map_location=device))
    return net
