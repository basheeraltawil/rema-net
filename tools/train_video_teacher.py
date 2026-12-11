#!/usr/bin/env python3
"""
fine-tune a Kinetics-400 pretrained X3D-M (or X3D-L) video teacher on the target dataset.
This is Algorithm 1, stage 1 of the paper; the teacher is then frozen and used by tools/train_dual.py --video_teacher.
--arch x3d_s224 is the control teacher: the student's own Kinetics-400 X3D-S weights at the same 16-frame, 224-px input.

Everything except the network is shared with tools/train_dual.py: the same leak-free splits (build_splits),
the same compact cache, the same per-clip augmentation (gpu_augment: random resized crop + horizontal flip),
the same optimiser (SGD, momentum 0.9), schedule (step, x0.1 every 10 epochs), epochs and model selection on
validation accuracy only. The teacher sees 16 of the 20 cached frames (uniform: round(linspace(0, 19, 16)))
at 224 px (X3D-M's native input).

Outputs in --out: config.json, log.csv, best.pth (val-selected), last.pth (resume),
val_logits.npz / test_logits.npz (keys: logits, feat, labels, paths), summary.json.
Usage: python tools/train_video_teacher.py --dataset hmdb51 --arch x3d_m --out runs/hmdb51/teacher_x3d_m_s0
"""
import argparse
import json
import os
import random
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train_dual as td  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# pytorchvideo hub definitions (Apache-2.0): (clip length, crop size, depth factor, weight file)
ARCH = {"x3d_m": (16, 224, 2.2, "X3D_M_kinetics400.pyth"), "x3d_l": (16, 312, 5.0, "X3D_L_kinetics400.pyth"),
        # Control teacher: the student's own Kinetics-400 X3D-S weights, fine-tuned at the X3D-M input (16 frames, 224 px).
        # X3D-S and X3D-M share the network definition, so this teacher differs from X3D-M only in its pretrained weights.
        "x3d_s224": (16, 224, 2.2, "X3D_S_kinetics400.pyth")}
FRAMES16 = np.round(np.linspace(0, 19, 16)).astype(int)


class VideoTeacher(nn.Module):
    """X3D with a new classification layer; forward returns (logits, pooled 2048-d feature)."""

    def __init__(self, arch, C, pretrained=True):
        super().__init__()
        from pytorchvideo.models.x3d import create_x3d
        T, S, depth, wfile = ARCH[arch]
        m = create_x3d(input_clip_length=T, input_crop_size=S, depth_factor=depth, model_num_class=400)
        if pretrained:
            sd = torch.load(os.path.join(ROOT, "checkpoints_pretrained", wfile), map_location="cpu", weights_only=False)
            m.load_state_dict(sd.get("model_state", sd))
        self.trunk = nn.Sequential(*m.blocks[:-1])
        h = m.blocks[-1]
        self.pool, self.dropout = h.pool, h.dropout
        self.proj = nn.Linear(h.proj.in_features, C)

    def forward(self, x):  # x: (B,T,3,H,W) normalised
        f = self.pool(self.trunk(x.permute(0, 2, 1, 3, 4)))          # (B,2048,t,h,w)
        f = f.mean(dim=(2, 3, 4))                                       # (B,2048) pooled feature
        return self.proj(self.dropout(f)), f


@torch.no_grad()
def run_eval(model, loader, dev, amp):
    model.eval()
    L, Fe, Y = [], [], []
    for rgb, _, y, _ in loader:
        x = td.to_input(rgb[:, FRAMES16].to(dev, non_blocking=True))
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            z, f = model(x)
        L.append(z.float().cpu()); Fe.append(f.float().cpu()); Y.append(y)
    L, Fe, Y = torch.cat(L), torch.cat(Fe), torch.cat(Y)
    return float((L.argmax(1) == Y).float().mean()), float(F.cross_entropy(L, Y)), L, Fe, Y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--arch", default="x3d_m", choices=list(ARCH))
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=0.001)
    ap.add_argument("--wd", type=float, default=5e-4)
    ap.add_argument("--step_size", type=int, default=10)
    ap.add_argument("--amp", type=int, default=1)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()

    T, S, _, _ = ARCH[args.arch]
    td.set_backbone_input("x3d_s", S)  # X3D normalisation (Kinetics), output size S
    os.makedirs(args.out, exist_ok=True)
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed); torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.benchmark = True
    dev = torch.device("cuda")
    C = td.NUM_CLASSES[args.dataset]
    train_items, val_items, test_items = td.build_splits(args.dataset, [8, 9])
    g = torch.Generator(); g.manual_seed(args.seed)
    kw = dict(num_workers=args.workers, pin_memory=True, persistent_workers=args.workers > 0)
    tr = DataLoader(td.Clips(train_items), batch_size=args.batch_size, shuffle=True, drop_last=True, generator=g, **kw)
    va = DataLoader(td.Clips(val_items), batch_size=16, shuffle=False, **kw)

    model = VideoTeacher(args.arch, C).to(dev)
    opt = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=args.step_size * len(tr), gamma=0.1)
    cfg = {**vars(args), "frames": FRAMES16.tolist(), "input_size": S, "n_train": len(train_items), "n_val": len(val_items),
           "n_test": len(test_items), "params": int(sum(p.numel() for p in model.parameters())),
           "command": " ".join(sys.argv), "start_time": time.strftime("%Y-%m-%d %H:%M:%S"),
           "host_gpu": torch.cuda.get_device_name(0), "torch": torch.__version__}
    json.dump(cfg, open(os.path.join(args.out, "config.json"), "w"), indent=1)

    start, best, log = 0, -1.0, []
    last = os.path.join(args.out, "last.pth")
    aug_gen = torch.Generator(device="cpu"); aug_gen.manual_seed(args.seed + 1000)
    if os.path.exists(last):
        ck = torch.load(last, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        start, best, log = ck["epoch"] + 1, ck["best"], ck["log"]
        g.set_state(ck["gen"]); aug_gen.set_state(ck["aug_gen"])
        print(f"resumed at epoch {start}")
    for ep in range(start, args.epochs):
        model.train(); t0 = time.time(); tl = tc = tn = 0
        for rgb, _, y, _ in tr:
            y = y.to(dev)
            x = td.gpu_augment(rgb[:, FRAMES16].to(dev, non_blocking=True), aug_gen)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bool(args.amp)):
                z, _ = model(x)
            loss = F.cross_entropy(z.float(), y)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
            tl += loss.item() * len(y); tc += (z.argmax(1) == y).sum().item(); tn += len(y)
        vacc, vloss, *_ = run_eval(model, va, dev, bool(args.amp))
        row = {"epoch": ep, "lr": opt.param_groups[0]["lr"], "train_loss": tl / tn, "train_acc": tc / tn,
               "val_loss": vloss, "val_acc": vacc, "epoch_time_s": time.time() - t0}
        log.append(row); pd.DataFrame(log).to_csv(os.path.join(args.out, "log.csv"), index=False)
        if vacc > best:
            best = vacc
            torch.save({"model": model.state_dict(), "epoch": ep, "val_acc": vacc, "arch": args.arch}, os.path.join(args.out, "best.pth"))
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "epoch": ep, "best": best,
                    "log": log, "gen": g.get_state(), "aug_gen": aug_gen.get_state()}, last)
        print(f"ep {ep:3d} lr {row['lr']:.2e} train_loss {row['train_loss']:.4f} train_acc {row['train_acc']:.4f} "
              f"val_loss {vloss:.4f} val_acc {vacc:.4f}  {row['epoch_time_s']:.0f}s", flush=True)

    ck = torch.load(os.path.join(args.out, "best.pth"), map_location="cpu", weights_only=False)
    model.load_state_dict(ck["model"])
    te = DataLoader(td.Clips(test_items), batch_size=16, shuffle=False, num_workers=args.workers)
    res = {}
    for name, loader, items in (("val", va, val_items), ("test", te, test_items)):
        acc, _, L, Fe, Y = run_eval(model, loader, dev, bool(args.amp))
        paths = np.array([it[0].meta.clip_path[it[1]] for it in items], dtype=object)
        np.savez(os.path.join(args.out, f"{name}_logits.npz"), logits=L.numpy(), feat=Fe.numpy().astype(np.float16),
                 labels=Y.numpy(), paths=paths)
        res[name] = acc
    json.dump({"best_epoch": ck["epoch"], "val_acc": res["val"], "test_acc": res["test"],
               "end_time": time.strftime("%Y-%m-%d %H:%M:%S")}, open(os.path.join(args.out, "summary.json"), "w"), indent=1)
    print("SUMMARY", json.dumps(res))


if __name__ == "__main__":
    main()
