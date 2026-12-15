"""Single entry point for all experiments. Works on CPU, 1 GPU, or N GPUs with torchrun (DDP).

  python -m training.train --config configs/resnet50.yaml --data /data/stl10 --out experiments/<id>
  torchrun --nproc_per_node=2 -m training.train --config ...       (see training/train_ddp.py)

Model selection uses the 500-image validation split only (plus, with `data.openimages: true`, the Open Images
validation split). The official STL-10 test and the Open Images test are never loaded here.

Dataset v2 (`data.openimages: true`, pass --oi <crops root>): training set = STL-10 train split (4500) + Open Images
crops (datasets/openimages.py). Optional: class-rebalanced sampling (`sampling.balance_power`), weight EMA
(`train.ema`), layer-wise LR decay (`train.optim.layer_decay`), stochastic depth (`model.drop_path`).
"""
from __future__ import annotations
import argparse, csv, datetime, json, math, os, random, time, copy
from pathlib import Path
import numpy as np, torch, torch.distributed as dist, yaml
from torch.utils.data import DataLoader, DistributedSampler, ConcatDataset, Sampler
from datasets import stl10
from datasets.loaders import ArrayDataset, PathDataset
from datasets.transforms import train_transform, eval_transform, strong_weak_pair
from models.factory import build_model, IMAGENET_MEAN, IMAGENET_STD
from training import checkpoint as ck
from evaluation.classification import predict, softmax, metrics


def deep_update(a, b):
    for k, v in b.items():
        a[k] = deep_update(a.get(k, {}), v) if isinstance(v, dict) and isinstance(a.get(k), dict) else v
    return a


def load_config(path, overrides=()):
    cfg = yaml.safe_load(Path(path).read_text())
    if "base" in cfg:
        base = load_config(Path(path).parent / cfg.pop("base")); cfg = deep_update(base, cfg)
    for o in overrides:          # key.sub=value
        k, v = o.split("=", 1); d = cfg; ks = k.split(".")
        for kk in ks[:-1]: d = d.setdefault(kk, {})
        val = yaml.safe_load(v)
        if isinstance(val, dict) and any(x is None and ":" in str(k) for k, x in val.items()):
            raise ValueError(f"override {o!r}: write flow mappings with spaces, e.g. {{n: 2, m: 9}}")
        if isinstance(val, str):          # YAML 1.1 reads "1e-3" as a string
            try: val = float(val)
            except ValueError: pass
        d[ks[-1]] = val
    return cfg


def seed_all(seed, rank=0):
    s = seed + rank; random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def setup_dist():
    if "WORLD_SIZE" in os.environ and int(os.environ["WORLD_SIZE"]) > 1:
        # rank 0 may stream the 2.6 GB archive (unlabelled split) before the first barrier: the default
        # 10 min store timeout killed run E v1 on Kaggle, so allow 1 h.
        dist.init_process_group("nccl" if torch.cuda.is_available() else "gloo", timeout=datetime.timedelta(hours=1))
        rank, world = dist.get_rank(), dist.get_world_size(); local = int(os.environ.get("LOCAL_RANK", 0))
        if torch.cuda.is_available(): torch.cuda.set_device(local)
        return rank, world, local
    return 0, 1, 0


def lr_lambda(step, warmup, total, min_ratio):
    if step < warmup: return (step + 1) / max(1, warmup)
    p = (step - warmup) / max(1, total - warmup); return min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * p))


class RebalancedSampler(Sampler):
    """Samples `num_samples` indices with replacement, class probability proportional to n_c**power (power=1 natural,
    0.5 square-root balancing, 0 fully balanced), optionally up-weighting the in-domain STL-10 images; sharded per rank."""
    def __init__(self, labels, is_stl, power=0.5, stl_weight=1.0, num_samples=None, rank=0, world=1, seed=42):
        labels = np.asarray(labels); counts = np.bincount(labels, minlength=10).astype(np.float64)
        w = counts[labels] ** (power - 1.0); w = w * np.where(np.asarray(is_stl), stl_weight, 1.0)
        self.w = torch.as_tensor(w / w.sum(), dtype=torch.double)
        self.n = (num_samples or len(labels)) // world; self.rank, self.world, self.seed, self.epoch = rank, world, seed, 0
    def set_epoch(self, e): self.epoch = e
    def __len__(self): return self.n
    def __iter__(self):
        g = torch.Generator().manual_seed(self.seed + 1000 * self.epoch)
        idx = torch.multinomial(self.w, self.n * self.world, replacement=True, generator=g)
        return iter(idx[self.rank::self.world].tolist())


def soft_ce(logits, target, smoothing):
    if target.ndim == 1:
        return torch.nn.functional.cross_entropy(logits, target, label_smoothing=smoothing)
    return torch.sum(-target * torch.log_softmax(logits, 1), 1).mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True); ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--resume", default=None)
    ap.add_argument("--oi", default=None, help="Open Images crops root (dataset v2)")
    ap.add_argument("--set", nargs="*", default=[], help="config overrides key.sub=value")
    ap.add_argument("--max-steps", type=int, default=0, help="debug: stop after N optimizer steps")
    a = ap.parse_args()
    cfg = load_config(a.config, a.set); rank, world, local = setup_dist(); main_proc = rank == 0
    dev = torch.device(f"cuda:{local}" if torch.cuda.is_available() else "cpu")
    out = Path(a.out); seed_all(cfg.get("seed", 42), rank)
    if main_proc:
        out.mkdir(parents=True, exist_ok=True); stl10.download(a.data, unlabeled=bool(cfg.get("ssl")))
        (out / "config.yaml").write_text(yaml.safe_dump(cfg)); 
    if world > 1: dist.barrier()
    if main_proc: (out / "data_sha256.json").write_text(json.dumps(stl10.verify(a.data), indent=1))

    size = cfg["data"]["img_size"]; mean, std = (IMAGENET_MEAN, IMAGENET_STD) if cfg["data"].get("norm", "imagenet") == "imagenet" \
        else (cfg["data"]["mean"], cfg["data"]["std"])
    Xtr, ytr = stl10.load_split(a.data, "train"); Xva, yva = stl10.load_split(a.data, "val")
    ttf = train_transform(size, mean, std, cfg.get("aug", {})); etf = eval_transform(size, mean, std, cfg["data"].get("eval_mode", "resize_crop"))
    tcfg = cfg["train"]; bs = tcfg["batch_per_gpu"]; nw = tcfg.get("workers", 4)
    ds_tr = ArrayDataset(Xtr, ytr, ttf); dl_oiva = None
    if cfg["data"].get("openimages"):
        from datasets import openimages
        assert a.oi, "--oi <Open Images crops root> required when data.openimages is true"
        ptr, ptry = openimages.list_split(a.oi, "train"); pva, pvay = openimages.list_split(a.oi, "validation")
        ds_tr = ConcatDataset([ds_tr, PathDataset(ptr, ptry, ttf)])
        labels = np.concatenate([ytr, np.asarray(ptry)]); is_stl = np.r_[np.ones(len(ytr), bool), np.zeros(len(ptry), bool)]
        dl_oiva = DataLoader(PathDataset(pva, pvay, etf), 128, num_workers=nw, pin_memory=True)
        if main_proc: print(f"train: {len(ytr)} STL-10 + {len(ptry)} Open Images; OI val {len(pvay)}", flush=True)
    else:
        labels, is_stl = np.asarray(ytr), np.ones(len(ytr), bool)
    sc = cfg.get("sampling")
    if sc:
        samp = RebalancedSampler(labels, is_stl, sc.get("balance_power", 1.0), sc.get("stl_weight", 1.0),
                                 sc.get("samples_per_epoch"), rank, world, cfg.get("seed", 42))
    else:
        samp = DistributedSampler(ds_tr, world, rank, shuffle=True, seed=cfg.get("seed", 42), drop_last=True) if world > 1 else None
    dl_tr = DataLoader(ds_tr, bs, shuffle=samp is None, sampler=samp, num_workers=nw, pin_memory=True,
                       drop_last=True, persistent_workers=nw > 0)
    dl_va = DataLoader(ArrayDataset(Xva, yva, etf), 128, num_workers=nw, pin_memory=True)
    ssl = cfg.get("ssl"); dl_u = None
    if ssl:
        U, _ = stl10.load_split(a.data, "unlabeled"); weak, strong = strong_weak_pair(size, mean, std)
        ds_u = ArrayDataset(U, None, cwh=True, transforms=[weak, strong])
        su = DistributedSampler(ds_u, world, rank, shuffle=True, seed=cfg.get("seed", 42), drop_last=True) if world > 1 else None
        dl_u = DataLoader(ds_u, bs * ssl.get("mu", 3), shuffle=su is None, sampler=su, num_workers=nw, pin_memory=True,
                          drop_last=True, persistent_workers=nw > 0)

    model = build_model(cfg).to(dev)
    if cfg["model"].get("init_from"):   # e.g. warm start for SSL from supervised winner
        model.load_state_dict(ck.load(cfg["model"]["init_from"])["model"])
    if world > 1 and dev.type == "cuda" and tcfg.get("sync_bn", False):
        model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
    raw = model
    if world > 1:
        model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[local] if dev.type == "cuda" else None)
    o = tcfg["optim"]
    pg = raw.param_groups(o["lr_backbone"], o["lr_head"], o["weight_decay"], **({"layer_decay": o["layer_decay"]} if o.get("layer_decay") else {}))
    opt = torch.optim.AdamW(pg, betas=(0.9, 0.999))
    head_gi = [i for i, g in enumerate(opt.param_groups) if g.get("is_head", i >= 2)]
    bb_groups = [g for i, g in enumerate(opt.param_groups) if i not in head_gi]
    ema = None
    if tcfg.get("ema"):
        from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
        ema = AveragedModel(raw, multi_avg_fn=get_ema_multi_avg_fn(tcfg["ema"]), use_buffers=True)
    epochs = tcfg["epochs"]; steps_ep = tcfg.get("steps_per_epoch") or len(dl_tr); total = epochs * steps_ep
    warm = int(tcfg.get("warmup_epochs", 3) * steps_ep); freeze_steps = int(tcfg.get("freeze_epochs", 0) * steps_ep)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lr_lambda(s, warm, total, tcfg.get("min_lr_ratio", 0.01)))
    amp = tcfg.get("amp", True) and dev.type == "cuda"; scaler = torch.amp.GradScaler("cuda", enabled=amp)
    mix = None
    if cfg.get("aug", {}).get("mixup") or cfg.get("aug", {}).get("cutmix"):
        from torchvision.transforms import v2
        ms = []
        if cfg["aug"].get("mixup"): ms.append(v2.MixUp(alpha=cfg["aug"]["mixup"], num_classes=10))
        if cfg["aug"].get("cutmix"): ms.append(v2.CutMix(alpha=cfg["aug"]["cutmix"], num_classes=10))
        mix = v2.RandomChoice(ms); mix_p = cfg["aug"].get("mix_p", 0.8)

    start_ep, gstep, best, hist = 0, 0, {"metric": -1, "epoch": -1}, []
    resume = a.resume or (out / "last.pt" if (out / "last.pt").exists() else None)
    if resume:
        s = ck.load(resume, dev); raw.load_state_dict(s["model"]); opt.load_state_dict(s["optimizer"])
        sched.load_state_dict(s["scheduler"]); scaler.load_state_dict(s["scaler"]); ck.set_rng_state(s["rng"])
        if ema is not None and "ema" in s: ema.load_state_dict(s["ema"])
        start_ep, gstep, best, hist = s["epoch"] + 1, s["global_step"], s["best"], s["history"]
        if main_proc: print(f"resumed from {resume} at epoch {start_ep}", flush=True)
    sel = tcfg.get("select_metric", "accuracy"); patience = tcfg.get("early_stop_patience", 0); bad = 0
    clip = tcfg.get("grad_clip", 1.0); smooth = tcfg.get("label_smoothing", 0.1)
    u_iter = iter(dl_u) if dl_u else None; l_iter = None

    for ep in range(start_ep, epochs):
        if samp: samp.set_epoch(ep)
        model.train(); t0 = time.time(); tl = tc = tn = 0; seen = 0
        frozen = gstep < freeze_steps
        if frozen:
            raw.backbone.eval()           # BN statistics frozen during head warm-up
        if ssl:
            if l_iter is None: l_iter = iter(dl_tr)
            loop = range(steps_ep)
        else:
            loop = dl_tr
        for it in loop:
            if ssl:
                try: x, y = next(l_iter)
                except StopIteration:
                    if samp: samp.set_epoch(ep * 1000 + gstep)
                    l_iter = iter(dl_tr); x, y = next(l_iter)
                try: uw, us, _ = next(u_iter)
                except StopIteration: u_iter = iter(dl_u); uw, us, _ = next(u_iter)
            else:
                x, y = it
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True); yt = y
            if mix is not None and random.random() < mix_p: x, yt = mix(x, y)
            with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=amp):
                if ssl:
                    uw, us = uw.to(dev, non_blocking=True), us.to(dev, non_blocking=True)
                    logits_all = model(torch.cat([x, uw, us]))
                    lx = logits_all[:len(x)]; lw, ls = logits_all[len(x):].chunk(2)
                    loss_x = soft_ce(lx, yt, smooth)
                    pw = torch.softmax(lw.detach().float() / ssl.get("T", 1.0), 1); conf, pl = pw.max(1)
                    mask = (conf >= ssl.get("threshold", 0.95)).float()
                    loss_u = (torch.nn.functional.cross_entropy(ls.float(), pl, reduction="none") * mask).mean()
                    loss = loss_x + ssl.get("lambda_u", 1.0) * loss_u; logits = lx
                else:
                    logits = model(x); loss = soft_ce(logits, yt, smooth)
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward()
            if gstep < freeze_steps:   # head-only warm-up: drop backbone grads (AdamW skips params with grad=None)
                for g in bb_groups:
                    for p in g["params"]: p.grad = None
            scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(raw.parameters(), clip)
            scaler.step(opt); scaler.update(); sched.step(); gstep += 1
            if ema is not None:
                if gstep <= freeze_steps: ema.module.load_state_dict(raw.state_dict())   # start averaging after head warm-up
                else: ema.update_parameters(raw)
            tl += loss.item() * len(x); tc += (logits.argmax(1) == y).sum().item(); tn += len(x)
            if gstep == freeze_steps and main_proc: print(f"backbone unfrozen at step {gstep}", flush=True)
            if a.max_steps and gstep >= a.max_steps: break
        ep_time = time.time() - t0
        stats = torch.tensor([tl, tc, tn], device=dev, dtype=torch.float64)
        if world > 1: dist.all_reduce(stats)
        row = {"epoch": ep, "lr_head": opt.param_groups[head_gi[0]]["lr"], "lr_backbone": bb_groups[-1]["lr"],
               "train_loss": float(stats[0] / stats[2]), "train_acc": float(stats[1] / stats[2]),
               "epoch_s": ep_time, "img_per_s": float(stats[2] / ep_time),
               "max_mem_MB": torch.cuda.max_memory_allocated(dev) / 2**20 if dev.type == "cuda" else 0}
        if ssl: row["ssl_mask_rate"] = float(mask.mean())
        if main_proc:
            evm = ema.module if ema is not None else raw
            logits_v, yv = predict(evm, dl_va, dev, amp)
            mv = metrics(softmax(logits_v), yv, n_boot=0)
            row.update({"val_acc": mv["accuracy"], "val_macro_f1": mv["macro_f1"], "val_nll": mv["nll"], "val_ece": mv["ece"]})
            if dl_oiva is not None:
                lo, yo = predict(evm, dl_oiva, dev, amp); mo = metrics(softmax(lo), yo, n_boot=0)
                bal = float(np.mean([v["recall"] for v in mo["per_class"].values()]))
                row.update({"oi_val_acc": mo["accuracy"], "oi_val_bal_acc": bal, "oi_val_nll": mo["nll"]})
            hist.append(row); print(json.dumps(row), flush=True)
            score = {"accuracy": mv["accuracy"], "macro_f1": mv["macro_f1"], "neg_nll": -mv["nll"],
                     "mean_val_acc": (mv["accuracy"] + row.get("oi_val_bal_acc", mv["accuracy"])) / 2}[sel]
            improved = score > best["metric"]
            if improved:
                best = {"metric": score, "epoch": ep, "val": {k: v for k, v in mv.items() if k != "confusion"},
                        **({"oi_val": {k: row[k] for k in ("oi_val_acc", "oi_val_bal_acc", "oi_val_nll")}} if dl_oiva is not None else {})}; bad = 0
            else:
                bad += 1
            kw = dict(model=raw, optimizer=opt, scheduler=sched, scaler=scaler, epoch=ep, global_step=gstep,
                      best=best, cfg=cfg, history=hist)
            ck.save(out / "last.pt", **kw, extra={"ema": ema.state_dict()} if ema is not None else None)
            if improved:   # with EMA the selected/exported weights are the EMA weights
                ck.save(out / "best.pt", **{**kw, "model": evm})
            with open(out / "history.csv", "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(hist[-1].keys())); w.writeheader(); w.writerows(hist)
        stop = torch.tensor([int(main_proc and patience and bad >= patience)], device=dev)
        if world > 1: dist.broadcast(stop, 0)
        if stop.item() or (a.max_steps and gstep >= a.max_steps):
            if main_proc: print(f"stopping at epoch {ep} (early_stop={bool(stop.item())})", flush=True)
            break
    if main_proc:
        (out / "best_summary.json").write_text(json.dumps(best, indent=1))
    if world > 1: dist.barrier(); dist.destroy_process_group()


if __name__ == "__main__":
    main()
