#!/usr/bin/env python3
"""
Unified training script for the REMA-Net student, its caption-guided variant and the ablations.

READING GUIDE
-------------
The REMA-Net student of the paper is trained with
    --config rgb_nokd --backbone x3d_s --video_teacher <teacher run> --vt_alpha 0.5 --vt_tau 4 --vt_beta 1.0
i.e. the RGB student alone plus distillation from a frozen video teacher (Equation 6, Algorithm 1 stage 2).
Without --video_teacher the same command trains the RGB student without a teacher (the reference of every paired
difference). The other --config values train the caption-guided variant and its ablations (list below).

The file is ordered as the data flows:
    1. data            Split, Clips, build_splits   compact uint8 cache -> leak-free train / val / test items
    2. input           gpu_augment, to_input        random resized crop + flip on the GPU (train), resize (eval)
    3. model and loss  make_model, forward_heads,   REMADual (models/rema_dual.py); kd() is the KL term of Eq. 6
                       kd, compute_loss
    4. evaluation      evaluate, save_val_logits    accuracy and logits per head
    5. main()          numbered steps 1-8           arguments, data, model, teachers, optimiser, resume,
                                                    training loop (Eq. 6 assembled in step 7), single test run
Equation 6 in code (main(), step 7): loss = CE (compute_loss) + vt_alpha * kd(student, teacher, vt_tau)
+ vt_beta * ||normalize(vt_proj(F_rgb)) - normalize(f_v)||^2.

Every configuration uses the identical pipeline: same compact caches, same
frame sampling (20 frames), same optimiser and schedule, same epochs, same
augmentation, same seed handling, model selection on the VALIDATION split only,
and a single test evaluation of the selected checkpoint at the end.

Configurations (--config):
    full          RGB + caption: CE on student, teacher and fused heads + KD teacher->student and teacher->fused
    rgb_nokd      RGB stream only, CE only (no caption stream, no distillation)
    caption_only  caption stream only (teacher alone), CE only
    no_kd         full model with alpha = 0
    no_sa         full model without self-attention (RGB transformer encoder and caption MHA removed)
    no_pe         full model without positional encoding
    no_gate       full model with sigma fixed to 0.5 (equal-weight feature fusion)
    no_fused      full model without the gated fused head (prediction rule: (S_o+T_o)/2)

Loss (full):  L = CE(S,y) + CE(T,y) + CE(F,y) + alpha * tau^2 * [KL(sg(T_p) || S_p) + KL(sg(T_p) || F_p)]
with T_p = softmax(T/tau) and sg = stop-gradient (teacher is not updated by the KD terms).

Outputs in --out: config.json, log.csv (per epoch: train/val loss + acc per head, lr, time),
best.pth (val-selected), last.pth (resume), test_logits.npz (format of tools/eval_checkpoint.py),
summary.json.
"""
import argparse
import json
import math
import os
import random
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models.rema_dual import REMADual, count_parameters  # noqa: E402

CACHE = "/data/Datasets/rema_cache_u8"
NUM_CLASSES = {"hmdb51": 51, "ucf101": 101, "haa500": 500}
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 1, 3, 1, 1)
HEADS_BY_CONFIG = {
    "full": ["spatial", "caption", "fused"], "no_kd": ["spatial", "caption", "fused"],
    "no_sa": ["spatial", "caption", "fused"], "no_pe": ["spatial", "caption", "fused"],
    "no_gate": ["spatial", "caption", "fused"], "no_fused": ["spatial", "caption"],
    "rgb_nokd": ["spatial"], "caption_only": ["caption"],
}


# ----------------------------------------------------------------------------- data
SEM_FILE = {"caption": ("emb.npy", 128), "clip": ("clip_vitb32.npy", 512),
            "zeros": (None, 128)}  # control: semantic stream gets constant zeros (same heads/losses, no information)
SEM = "caption"


class Split:
    def __init__(self, ds, split):
        d = os.path.join(CACHE, ds, split)
        self.rgb = np.load(os.path.join(d, "rgb.npy"), mmap_mode="r")
        # semantic-stream input: BLIP-caption BERT-tiny embeddings (original) or frozen CLIP ViT-B/32 image embeddings
        if SEM_FILE[SEM][0] is None:
            self.emb = np.zeros((self.rgb.shape[0], self.rgb.shape[1], SEM_FILE[SEM][1]), np.float32)
        else:
            self.emb = np.load(os.path.join(d, SEM_FILE[SEM][0]), mmap_mode="r")
        self.meta = pd.read_csv(os.path.join(d, "meta.csv"))
        assert len(self.meta) == self.rgb.shape[0] == self.emb.shape[0]


class Clips(Dataset):
    """Items are (split_obj, row) pairs, so train/val can be re-partitioned (UCF101 grouped split)."""

    def __init__(self, items, load_rgb=True):
        self.items, self.load_rgb = items, load_rgb

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        sp, r = self.items[i]
        rgb = torch.from_numpy(np.ascontiguousarray(sp.rgb[r])) if self.load_rgb else torch.zeros(1, dtype=torch.uint8)
        emb = torch.from_numpy(np.ascontiguousarray(sp.emb[r], dtype=np.float32))
        return rgb, emb, int(sp.meta.label[r]), i


def build_splits(ds, ucf_val_groups):
    tr, va, te = Split(ds, "train"), Split(ds, "val"), Split(ds, "test")
    if ds == "ucf101":
        # Re-partition official trainlist01 into train / val by SOURCE GROUP (gXX), so clips cut from the
        # same long video never appear in both (the default config split is a random per-clip split).
        allitems = [(tr, r) for r in range(len(tr.meta))] + [(va, r) for r in range(len(va.meta))]
        grp = lambda it: int(it[0].meta.clip_path[it[1]].split("_g")[-1][:2])  # noqa: E731
        train = [it for it in allitems if grp(it) not in ucf_val_groups]
        val = [it for it in allitems if grp(it) in ucf_val_groups]
    elif ds == "hmdb51":
        # The config val split (val1.csv) shares source videos with train for 319/357 clips (checked
        # 2026-12-10), which made validation accuracy ~27 pp higher than test. Re-partition the official
        # split-1 training pool by SOURCE VIDEO (file-name prefix before _<action>_), class-stratified,
        # ~7 clips per class as validation: per class (random order, fixed seed 0, independent of the
        # training seed) whole source videos are moved to validation until the class has >= 7 val clips;
        # a moved source takes ALL its clips (in any class) with it, so no source is on both sides.
        allitems = [(tr, r) for r in range(len(tr.meta))] + [(va, r) for r in range(len(va.meta))]

        def src(it):
            p = it[0].meta.clip_path[it[1]]
            return os.path.basename(p).split("_" + p.split("/")[-2] + "_")[0]
        y = np.array([int(it[0].meta.label[it[1]]) for it in allitems])
        g = np.array([src(it) for it in allitems])
        rng = np.random.RandomState(0)
        val_src = set()
        for c in rng.permutation(int(y.max()) + 1):
            srcs = sorted(set(g[y == c]))
            rng.shuffle(srcs)
            for s in srcs:
                if np.isin(g[y == c], list(val_src)).sum() >= 7:
                    break
                if (g == s).sum() <= 15:  # skip very large sources (keep them for training)
                    val_src.add(s)
        isval = np.isin(g, list(val_src))
        train = [it for it, v in zip(allitems, isval) if not v]
        val = [it for it, v in zip(allitems, isval) if v]
        assert not (set(g[~isval]) & set(g[isval]))
    else:
        train = [(tr, r) for r in range(len(tr.meta))]
        val = [(va, r) for r in range(len(va.meta))]
    test = [(te, r) for r in range(len(te.meta))]
    return train, val, test


NORM = {"resnet18": ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),   # ImageNet
        "x3d_s": ([0.45, 0.45, 0.45], [0.225, 0.225, 0.225])}         # pytorchvideo Kinetics models
SIZE = {"resnet18": 224, "x3d_s": 160}


def set_backbone_input(backbone, size):
    global MEAN, STD, OUT
    m, s_ = NORM[backbone]
    MEAN, STD = torch.tensor(m).view(1, 1, 3, 1, 1), torch.tensor(s_).view(1, 1, 3, 1, 1)
    OUT = size


OUT = 224


def gpu_augment(x, gen, flips=None, out2=None):
    """x: (B,T,H,W,3) uint8 on GPU -> (B,T,3,OUT,OUT) float normalised.
    Per clip (same for all frames): random resized crop (scale 0.6-1, ratio 3/4-4/3) + horizontal flip.
    out2: also return the same crop and flip resized to out2 x out2 (teacher view); the random numbers drawn
    and the student view are identical with or without it."""
    B, T, H, W, _ = x.shape
    x = x.permute(0, 1, 4, 2, 3).float().div_(255)
    out = torch.empty(B, T, 3, OUT, OUT, device=x.device)
    view2 = torch.empty(B, T, 3, out2, out2, device=x.device) if out2 else None
    for b in range(B):
        for _ in range(10):
            s = torch.empty(1).uniform_(0.6, 1.0, generator=gen).item() * H * W
            ar = math.exp(torch.empty(1).uniform_(math.log(3 / 4), math.log(4 / 3), generator=gen).item())
            w, h = int(round(math.sqrt(s * ar))), int(round(math.sqrt(s / ar)))
            if w <= W and h <= H:
                break
        else:
            w, h = W, H
        i0 = int(torch.randint(0, H - h + 1, (1,), generator=gen))
        j0 = int(torch.randint(0, W - w + 1, (1,), generator=gen))
        crop = x[b, :, :, i0:i0 + h, j0:j0 + w]
        c = F.interpolate(crop, size=(OUT, OUT), mode="bilinear", align_corners=False)
        flip = torch.rand(1, generator=gen).item() < 0.5
        if flip:
            c = c.flip(-1)
        if flips is not None:
            flips.append(flip)
        out[b] = c
        if out2:
            c2 = F.interpolate(crop, size=(out2, out2), mode="bilinear", align_corners=False)
            view2[b] = c2.flip(-1) if flip else c2
    out = (out - MEAN.to(x.device)) / STD.to(x.device)
    if out2:
        return out, (view2 - MEAN.to(x.device)) / STD.to(x.device)
    return out


def to_input(x):
    x = x.permute(0, 1, 4, 2, 3).float().div_(255)
    if x.shape[-1] != OUT:
        B, T = x.shape[:2]
        x = F.interpolate(x.flatten(0, 1), size=(OUT, OUT), mode="bilinear", align_corners=False).view(B, T, 3, OUT, OUT)
    return (x - MEAN.to(x.device)) / STD.to(x.device)


# ----------------------------------------------------------------------------- model/loss
def make_model(cfg, C, pretrained=True):
    """pretrained=False skips loading the Kinetics-400 initialisation (used when a trained checkpoint is loaded next)."""
    c = cfg["config"]
    return REMADual(C, pretrained=pretrained, backbone=cfg["backbone"], sem_dim=SEM_FILE[cfg["sem"]][1],
                    use_pe=c != "no_pe", use_sa=c != "no_sa",
                    use_gate=c != "no_gate", use_fused=c not in ("no_fused", "rgb_nokd", "caption_only"))


def forward_heads(model, cfg, rgb, emb):
    c = cfg["config"]
    if c == "rgb_nokd":
        s, feat = model.student(rgb)
        return {"spatial": s, "rgb_feat": feat}
    if c == "caption_only":
        cf = model.caption_features(emb)
        return {"caption": model.caption_classifier(cf), "cap_feat": cf}
    return model(rgb, emb)


def kd(student, teacher, tau, w=None):
    """KL(teacher || student) at temperature tau, teacher detached. w: optional per-sample weights (mean over batch)."""
    kl = F.kl_div(F.log_softmax(student / tau, 1), F.softmax(teacher.detach() / tau, 1), reduction="none").sum(1)
    if w is not None:
        kl = kl * w
    return kl.mean() * tau * tau


def rkd_distance(fs, ft):
    """Relational KD: SmoothL1 between the in-batch pairwise distances of student and teacher features,
    each divided by its mean over distinct pairs (teacher detached)."""
    def nd(f):
        d = torch.cdist(f.float(), f.float())
        off = ~torch.eye(len(f), dtype=torch.bool, device=f.device)
        return d[off] / d[off].mean().clamp_min(1e-8)
    return F.smooth_l1_loss(nd(fs), nd(ft.detach()))


class FeatKD(torch.nn.Module):
    """CLIP-KD-style feature distillation (Yang et al., CVPR 2024; own implementation, no code copied).
    Teacher: frozen CLIP ViT-B/32 frame embeddings, averaged over the clip's frames and L2-normalised.
    Student: pooled RGB feature -> training-only linear projection -> L2-normalised (not part of the deployed model).
    FD  = mse(s, t) (mean over elements, as in the reference code), weight lambda_fd.
    ICL = InfoNCE with the student embedding as anchor and the teachers of the batch as keys, learnable scale."""
    def __init__(self, d_s, d_t):
        super().__init__()
        self.proj = torch.nn.Linear(d_s, d_t)
        self.logit_scale = torch.nn.Parameter(torch.tensor(math.log(1 / 0.07)))

    def forward(self, feat, temb):
        s = F.normalize(self.proj(feat.float()), dim=1)
        t = F.normalize(temb.float().mean(1), dim=1)
        fd = F.mse_loss(s, t)
        icl = F.cross_entropy(self.logit_scale.exp().clamp(max=100) * s @ t.t(), torch.arange(len(s), device=s.device))
        return fd, icl


def std_logits(z):
    """Logit standardisation (Sun et al., CVPR 2024): per-sample z-score."""
    return (z - z.mean(1, keepdim=True)) / (z.std(1, keepdim=True) + 1e-7)


def nckd_loss(student, teacher, y, tau):
    """Non-target class KD (NCKD term of DKD, Zhao et al., CVPR 2022; own implementation of the published formula):
    KL between teacher and student distributions over the non-target classes only, times tau^2 (per-sample mean)."""
    mask = F.one_hot(y, student.shape[1]).bool()
    t = F.softmax(teacher.detach().masked_fill(mask, -1e4) / tau, 1)
    ls = F.log_softmax(student.masked_fill(mask, -1e4) / tau, 1)
    return (t * (torch.log(t.clamp_min(1e-12)) - ls)).masked_fill(mask, 0).sum(1).mean() * tau * tau


def tckd_loss(student, teacher, y, tau):
    """Target class KD (binary target / non-target), DKD; used only for the unit test."""
    mask = F.one_hot(y, student.shape[1]).bool()
    pt = F.softmax(teacher.detach() / tau, 1)
    ps = F.softmax(student / tau, 1)
    bt = torch.stack([(pt * mask).sum(1), (pt * ~mask).sum(1)], 1)
    bs = torch.stack([(ps * mask).sum(1), (ps * ~mask).sum(1)], 1)
    return (bt * (torch.log(bt.clamp_min(1e-12)) - torch.log(bs.clamp_min(1e-12)))).sum(1)


def teacher_kd(student, teacher, y, kind, tau, standardise):
    if standardise:
        student, teacher = std_logits(student), std_logits(teacher)
    if kind == "nckd":
        return 2.0 * nckd_loss(student, teacher, y, tau)      # beta = 2
    return kd(student, teacher, tau)


def selective_weights(teacher, y):
    """Teacher-correct gating: weight = p_teacher(true class) if the teacher's top-1 is correct, else 0."""
    with torch.no_grad():
        p = F.softmax(teacher.float(), 1)
        return (p.argmax(1) == y).float() * p.gather(1, y[:, None]).squeeze(1)


def compute_loss(out, y, cfg):
    heads = HEADS_BY_CONFIG[cfg["config"]]
    ce = {h: F.cross_entropy(out[h].float(), y, label_smoothing=cfg["label_smoothing"]) for h in heads}
    loss = sum(ce.values())
    alpha = 0.0 if cfg["config"] in ("no_kd", "rgb_nokd", "caption_only") else cfg["alpha"]
    kdl = torch.zeros((), device=y.device)
    if alpha > 0:
        if cfg["kd_teacher"] == "fused":
            # teacher = gated RGB+semantic head (stop-gradient) -> deployed RGB student
            kdl = kd(out["spatial"].float(), out["fused"].float(), cfg["tau"])
        else:
            # original: teacher = semantic (caption) head -> student and fused head
            mode = cfg.get("kd_mode", "standard")
            w = selective_weights(out["caption"], y) if mode in ("selective", "mutual") else None
            kdl = kd(out["spatial"].float(), out["caption"].float(), cfg["tau"], w)
            if "fused" in heads:
                kdl = kdl + kd(out["fused"].float(), out["caption"].float(), cfg["tau"], w)
            if mode == "mutual":   # reverse direction: the caption head learns from the (detached) student
                kdl = kdl + kd(out["caption"].float(), out["spatial"].float(), cfg["tau"])
        loss = loss + alpha * kdl
    return loss, ce, kdl


def save_val_logits(model, cfg, va_loader, dev, val_items, C, heads, out_dir):
    """Validation logits of the loaded (best) checkpoint, same format as test_logits.npz."""
    _, vacc, logits, labels, gate, _ = evaluate(model, cfg, va_loader, dev, len(val_items), C)
    blank = np.zeros((len(val_items), C), np.float32)
    np.savez_compressed(os.path.join(out_dir, "val_logits.npz"), labels=labels,
                        paths=np.array([it[0].meta.clip_path[it[1]] for it in val_items]),
                        spatial=logits.get("spatial", blank), caption=logits.get("caption", blank),
                        fused=logits.get("fused", blank), heads=np.array(heads), split="val")
    return vacc


def predict_rule(out, rule):
    if rule == "logit_avg":
        return (out["spatial"] + out["caption"]) / 2
    return out[rule]


# ----------------------------------------------------------------------------- loops
@torch.no_grad()
def evaluate(model, cfg, loader, dev, n, C, keep_feats=False):
    model.eval()
    heads = HEADS_BY_CONFIG[cfg["config"]]
    logits = {h: np.zeros((n, C), np.float32) for h in heads}
    gate = np.full(n, np.nan, np.float32)
    feats = {"rgb_feat": None, "cap_feat": None}  # allocated on first batch (cap_feat is 128-d caption or 512-d CLIP)
    labels = np.zeros(n, np.int64)
    loss_sum, cnt = 0.0, 0
    ce_sum, kd_sum = {h: 0.0 for h in heads}, 0.0   # per-head validation CE and KD term (logged from 2026-12-10 14:10)
    for rgb, emb, y, idx in loader:
        rgb, emb, y = rgb.to(dev, non_blocking=True), emb.to(dev), y.to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bool(cfg["amp"])):
            out = forward_heads(model, cfg, to_input(rgb) if rgb.dim() == 5 else rgb, emb)
        loss, ce_b, kd_b = compute_loss(out, y, cfg)
        loss_sum += loss.item() * len(y)
        kd_sum += kd_b.item() * len(y)
        for h in heads:
            ce_sum[h] += ce_b[h].item() * len(y)
        cnt += len(y)
        idx = idx.numpy()
        labels[idx] = y.cpu().numpy()
        for h in heads:
            logits[h][idx] = out[h].float().cpu().numpy()
        if out.get("gate") is not None:
            gate[idx] = out["gate"].float().cpu().numpy()
        if keep_feats:
            for k in feats:
                if k in out:
                    if feats[k] is None:
                        feats[k] = np.zeros((n, out[k].shape[1]), np.float32)
                    feats[k][idx] = out[k].float().cpu().numpy()
    acc = {h: float((logits[h].argmax(1) == labels).mean()) for h in heads}
    if "spatial" in heads and "caption" in heads:
        acc["logit_avg"] = float((((logits["spatial"] + logits["caption"]) / 2).argmax(1) == labels).mean())
    feats = {k: v for k, v in feats.items() if v is not None}
    evaluate.last_terms = {**{f"val_ce_{h}": ce_sum[h] / max(cnt, 1) for h in heads}, "val_kd": kd_sum / max(cnt, 1)}
    return loss_sum / max(cnt, 1), acc, logits, labels, gate, feats


def main():
    # ---- 1. arguments -> cfg (cfg is stored in config.json of the run)
    ap = argparse.ArgumentParser()
    # run, data and optimisation
    ap.add_argument("--dataset", required=True, choices=list(NUM_CLASSES))
    ap.add_argument("--config", required=True, choices=list(HEADS_BY_CONFIG))
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=5e-4)
    ap.add_argument("--sched", default="step", choices=["step", "cosine"])
    ap.add_argument("--step_size", type=int, default=10)
    ap.add_argument("--warmup", type=int, default=0, help="warm-up epochs (cosine)")
    # caption-guided variant: weight and temperature of the caption-head distillation (compute_loss)
    ap.add_argument("--alpha", type=float, default=0.3)
    ap.add_argument("--tau", type=float, default=3.0)
    ap.add_argument("--label_smoothing", type=float, default=0.0)
    ap.add_argument("--augment", type=int, default=1)
    ap.add_argument("--amp", type=int, default=1)
    ap.add_argument("--select", default="auto", help="head used for val model selection (auto: fused>spatial>caption)")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--ucf_val_groups", default="8,9")
    # model
    ap.add_argument("--backbone", default="resnet18", choices=["resnet18", "x3d_s"])
    ap.add_argument("--sem", default="caption", choices=["caption", "clip", "zeros"], help="semantic-stream input")
    ap.add_argument("--kd_teacher", default="caption", choices=["caption", "fused"])
    # video teacher of the paper (Equation 6): logit KD (vt_alpha, vt_tau) and feature KD (vt_beta)
    ap.add_argument("--video_teacher", default=None, help="run dir of tools/train_video_teacher.py (best.pth), run online")
    ap.add_argument("--vt_alpha", type=float, default=0.5, help="logit KD weight (KL, tau --vt_tau)")
    ap.add_argument("--vt_tau", type=float, default=4.0)
    ap.add_argument("--vt_beta", type=float, default=0.0, help="feature KD weight (projected student feature vs teacher feature)")
    ap.add_argument("--vt_gamma", type=float, default=0.0, help="relational KD weight")
    ap.add_argument("--vt_dual", type=int, default=0, help="mix the video teacher with the --teacher_file logits per sample "
                    "(weights proportional to each teacher's true-class probability); needs --teacher_file, use --kd_alpha 0")
    # other teachers studied in the paper (CLIP features, precomputed vision-language teacher logits, zero-shot CLIP)
    ap.add_argument("--fd_weight", type=float, default=0.0, help="CLIP-KD feature distillation weight (needs --sem clip)")
    ap.add_argument("--icl_weight", type=float, default=0.0, help="CLIP-KD interactive contrastive weight (needs --sem clip)")
    ap.add_argument("--teacher_file", default=None,
                    help="precomputed teacher logits prefix, e.g. results/c13_teacher/hmdb51_l14; train = out-of-fold "
                         "(<prefix>_teacher_logits_train[_flip].npy + _teacher_paths_train.npy), matched by clip_path")
    ap.add_argument("--kd_loss", default="kl", choices=["kl", "nckd"])
    ap.add_argument("--logit_std", action="store_true", help="z-score student and teacher logits per sample (Sun et al. 2024)")
    ap.add_argument("--kd_alpha", type=float, default=0.0, help="weight of the --teacher_file KD term")
    ap.add_argument("--kd_tau", type=float, default=2.0, help="temperature of the --teacher_file KD term")
    ap.add_argument("--val_logits_only", action="store_true",
                    help="load best.pth of --out, write val_logits.npz (validation split), exit; nothing else is changed")
    ap.add_argument("--zs_kd", type=float, default=0.0,
                    help="weight of KD from CLIP zero-shot class scores (frozen CLIP image embeddings . class-name text "
                         "embeddings, MobileCLIP-style stored similarity scores); needs --sem clip; uses --tau")
    ap.add_argument("--zs_text", default="results/clip_zeroshot/{ds}_text_W.npy")
    ap.add_argument("--kd_mode", default="standard", choices=["standard", "selective", "mutual"],
                    help="standard: KL(T||S) on every clip (paper). selective: only clips the teacher classifies "
                         "correctly, weighted by the teacher's probability of the true class. mutual: selective "
                         "teacher->student plus student->teacher (bidirectional, deep mutual learning)")
    # re-evaluation and input size
    ap.add_argument("--eval_only", action="store_true", help="skip training; test-evaluate existing best.pth")
    ap.add_argument("--input_size", type=int, default=0, help="0 = backbone default (224 resnet18, 160 x3d_s)")
    args = ap.parse_args()
    cfg = vars(args).copy()
    cfg["ucf_val_groups"] = [int(g) for g in args.ucf_val_groups.split(",")]
    cfg["input_size"] = args.input_size or SIZE[args.backbone]
    set_backbone_input(args.backbone, cfg["input_size"])
    global SEM
    SEM = args.sem
    heads = HEADS_BY_CONFIG[args.config]
    if args.select == "auto":
        cfg["select"] = "fused" if "fused" in heads else ("logit_avg" if "caption" in heads and "spatial" in heads else heads[0])
    elif cfg["select"] not in heads:  # e.g. --select spatial for caption_only: use the run's only head
        print(f"select head {cfg['select']} not in {heads}; using {heads[0]}")
        cfg["select"] = heads[0]

    # ---- 2. seeds, device, data (validation split re-partitioned by source video, see build_splits)
    os.makedirs(args.out, exist_ok=True)
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed); torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.benchmark = True
    dev = torch.device("cuda")
    C = NUM_CLASSES[args.dataset]

    train_items, val_items, test_items = build_splits(args.dataset, cfg["ucf_val_groups"])
    need_rgb = args.config != "caption_only"
    g = torch.Generator(); g.manual_seed(args.seed)
    dl_kw = dict(num_workers=args.workers, pin_memory=True, persistent_workers=args.workers > 0)
    tr_loader = DataLoader(Clips(train_items, need_rgb), batch_size=args.batch_size, shuffle=True, drop_last=True, generator=g, **dl_kw)
    va_loader = DataLoader(Clips(val_items, need_rgb), batch_size=32, shuffle=False, **dl_kw)
    cfg.update(n_train=len(train_items), n_val=len(val_items), n_test=len(test_items))

    # ---- 3. model and the parameters that are optimised
    model = make_model(cfg, C).to(dev)
    if args.config == "caption_only":   # only caption parameters are trained
        params = [p for n, p in model.named_parameters() if n.startswith(("caption_attention", "caption_classifier"))]
    elif args.config == "rgb_nokd":
        # every parameter on the student path: spatial_stream (+ the X3D encoder modules, which live on the model
        # root, not inside spatial_stream). Before 2026-12-10 13:00 only spatial_stream was optimised, i.e. the X3D
        # encoder and the x3d_to_d projection stayed frozen.
        params = list(model.spatial_stream.parameters())
        for n_, m_ in model.named_children():
            if n_.startswith("x3d_"):
                params += list(m_.parameters())
    else:
        params = list(model.parameters())
    # ---- 4. optional teachers: precomputed logits (--teacher_file), CLIP zero-shot (--zs_kd), CLIP features
    #         (--fd_weight/--icl_weight), and the online video teacher of the paper (--video_teacher)
    T_orig = T_flip = None
    if args.teacher_file:
        tp = np.load(args.teacher_file + "_teacher_paths_train.npy", allow_pickle=True)
        pos = {p: i for i, p in enumerate(tp)}
        order = np.array([pos[it[0].meta.clip_path[it[1]]] for it in train_items])   # KeyError = mismatch
        T_orig = torch.tensor(np.load(args.teacher_file + "_teacher_logits_train.npy")[order], device=dev)
        fp = args.teacher_file + "_teacher_logits_train_flip.npy"
        T_flip = torch.tensor(np.load(fp)[order], device=dev) if os.path.exists(fp) else T_orig
        cfg["teacher_flip_consistent"] = os.path.exists(fp)
        tl_acc = float((T_orig.argmax(1).cpu() == torch.tensor([int(it[0].meta.label[it[1]]) for it in train_items])).float().mean())
        cfg["teacher_train_oof_acc"] = tl_acc
        print(f"teacher {args.teacher_file}: OOF train acc {tl_acc:.4f}, flip-consistent {cfg['teacher_flip_consistent']}")
    zs_W = None
    if args.zs_kd > 0:
        assert args.sem == "clip", "zero-shot KD needs the CLIP frame embeddings"
        zs_W = torch.tensor(np.load(args.zs_text.format(ds=args.dataset)), dtype=torch.float32, device=dev)
        cfg["zs_text_file"] = args.zs_text.format(ds=args.dataset)
    feat_kd = None
    if args.fd_weight > 0 or args.icl_weight > 0:
        assert args.sem == "clip", "feature KD uses the CLIP frame embeddings as teacher"
        feat_kd = FeatKD(512, SEM_FILE["clip"][1]).to(dev)
    vt = vt_proj = None
    if args.video_teacher:   # frozen video teacher, run online on the student's own augmented clip
        import train_video_teacher as tvt
        vcfg = json.load(open(os.path.join(args.video_teacher, "config.json")))
        vt = tvt.VideoTeacher(vcfg["arch"], C, pretrained=False).to(dev)
        vt.load_state_dict(torch.load(os.path.join(args.video_teacher, "best.pth"), map_location="cpu", weights_only=False)["model"])
        vt.eval().requires_grad_(False)
        vt_size, vt_frames = int(vcfg["input_size"]), torch.tensor(vcfg["frames"])
        cfg["video_teacher_val_acc"] = json.load(open(os.path.join(args.video_teacher, "summary.json")))["val_acc"]
        if args.vt_beta > 0:   # training-only projector, not part of the deployed student
            vt_proj = torch.nn.Linear(512, vt.proj.in_features).to(dev)
    cfg["trainable_params"] = int(sum(p.numel() for p in params))  # deployed-path parameters only
    if vt_proj is not None:
        params = params + list(vt_proj.parameters())
    if feat_kd is not None:
        params = params + list(feat_kd.parameters())
    cfg["model_params_total"] = int(count_parameters(model))
    # ---- 5. optimiser and learning-rate schedule (SGD, momentum 0.9; step decay x0.1 every --step_size epochs)
    opt = torch.optim.SGD(params, lr=args.lr, momentum=0.9, weight_decay=args.wd)
    steps_per_epoch = len(tr_loader)
    if args.sched == "step":
        sched = torch.optim.lr_scheduler.StepLR(opt, step_size=args.step_size * steps_per_epoch, gamma=0.1)
    else:
        total, warm = args.epochs * steps_per_epoch, args.warmup * steps_per_epoch
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: (s + 1) / max(warm, 1) if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(total - warm, 1))))
    cfg["command"] = " ".join(sys.argv)
    cfg["start_time"] = time.strftime("%Y-%m-%d %H:%M:%S")
    cfg["host_gpu"] = torch.cuda.get_device_name(0)
    cfg["torch"] = torch.__version__

    # ---- 6. resume from last.pth if the run was interrupted
    start_epoch, best, log = 0, -1.0, []
    last_path = os.path.join(args.out, "last.pth")
    if os.path.exists(last_path):
        ck = torch.load(last_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        if feat_kd is not None and ck.get("feat_kd") is not None:
            feat_kd.load_state_dict(ck["feat_kd"])
        if vt_proj is not None and ck.get("vt_proj") is not None:
            vt_proj.load_state_dict(ck["vt_proj"])
        start_epoch, best, log = ck["epoch"] + 1, ck["best"], ck["log"]
        g.set_state(ck["gen"]); torch.set_rng_state(ck["torch_rng"])
        print(f"resumed at epoch {start_epoch}")
    if not (args.eval_only or args.val_logits_only):  # keep the original training config/command when only re-testing
        json.dump(cfg, open(os.path.join(args.out, "config.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in cfg.items() if k != "command"}))

    aug_gen = torch.Generator(device="cpu"); aug_gen.manual_seed(args.seed + 1000)
    if args.val_logits_only:
        ck = torch.load(os.path.join(args.out, "best.pth"), map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        vacc = save_val_logits(model, cfg, va_loader, dev, val_items, C, heads, args.out)
        print("VAL_LOGITS", json.dumps({"epoch": ck["epoch"], "val_acc": vacc, "stored_val_acc": ck["val_acc"]}))
        return
    if args.eval_only:  # training finished earlier; only (re)run the single test evaluation of best.pth
        start_epoch = args.epochs
        log = pd.read_csv(os.path.join(args.out, "log.csv")).to_dict("records")
    # ---- 7. training loop: per batch augment, forward, loss (CE + distillation terms), SGD step; per epoch validate
    #         and keep the checkpoint with the best validation accuracy of the --select head as best.pth
    for ep in range(start_epoch, args.epochs):
        model.train()
        t0 = time.time()
        tl, tn, tcorr = 0.0, 0, {h: 0 for h in heads}
        tce = {h: 0.0 for h in heads}
        tkd = 0.0
        for rgb, emb, y, idx in tr_loader:
            rgb, emb, y = rgb.to(dev, non_blocking=True), emb.to(dev, non_blocking=True), y.to(dev)
            flips = []
            tview = None
            if need_rgb and vt is not None:
                if args.augment:
                    rgb, tview = gpu_augment(rgb, aug_gen, flips, out2=vt_size)
                else:
                    raw = rgb; rgb = to_input(raw)
                    tview = F.interpolate(raw.permute(0, 1, 4, 2, 3).float().div(255).flatten(0, 1), size=(vt_size, vt_size),
                                          mode="bilinear", align_corners=False).view(*raw.shape[:2], 3, vt_size, vt_size)
                    tview = (tview - MEAN.to(dev)) / STD.to(dev)
                tview = tview[:, vt_frames.to(dev)]
            elif need_rgb:
                rgb = gpu_augment(rgb, aug_gen, flips) if args.augment else to_input(rgb)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bool(args.amp)):
                out = forward_heads(model, cfg, rgb, emb)
            loss, ce, kdl = compute_loss(out, y, cfg)
            if T_orig is not None:   # precomputed out-of-fold teacher, flipped logits for flipped clips
                fl = torch.tensor(flips if flips else [False] * len(y), device=dev)
                tz = torch.where(fl[:, None], T_flip[idx.to(dev)], T_orig[idx.to(dev)])
                tk = args.kd_alpha * teacher_kd(out["spatial"].float(), tz, y, args.kd_loss, args.kd_tau, args.logit_std)
                loss = loss + tk; kdl = kdl + tk.detach()
            if vt is not None:   # logit KD (+ feature KD, + relational KD) from the online video teacher
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=bool(args.amp)):
                    vz, vf = vt(tview)
                vz, vf = vz.float(), vf.float()
                if args.vt_dual:   # simplified DATW: per-sample logit mix, weight ~ teacher's softmax probability of the true class
                    z1, z2 = std_logits(vz), std_logits(tz)   # both standardised so that neither teacher dominates by logit scale
                    p1 = F.softmax(vz, 1).gather(1, y[:, None]); p2 = F.softmax(tz.float(), 1).gather(1, y[:, None])
                    w1 = p1 / (p1 + p2).clamp_min(1e-8)
                    vz = w1 * z1 + (1 - w1) * z2
                vk = args.vt_alpha * kd(out["spatial"].float(), vz, args.vt_tau)
                if vt_proj is not None:   # squared L2 between L2-normalised projected student and teacher features (= 2 - 2 cos)
                    sp = F.normalize(vt_proj(out["rgb_feat"].float()), dim=1)
                    vk = vk + args.vt_beta * (sp - F.normalize(vf, dim=1)).pow(2).sum(1).mean()
                if args.vt_gamma > 0:
                    vk = vk + args.vt_gamma * rkd_distance(out["rgb_feat"], vf)
                loss = loss + vk; kdl = kdl + vk.detach()
            if zs_W is not None:   # teacher: CLIP zero-shot logits, 100 * cos(mean frame embedding, class text)
                with torch.no_grad():
                    e = F.normalize(F.normalize(emb.float(), dim=2).mean(1), dim=1)
                    zs_logits = 100.0 * e @ zs_W.t()
                zk = args.zs_kd * kd(out["spatial"].float(), zs_logits, cfg["tau"])
                loss = loss + zk; kdl = kdl + zk.detach()
            if feat_kd is not None:
                fd, icl = feat_kd(out["rgb_feat"], emb)
                fkd = args.fd_weight * fd + args.icl_weight * icl
                loss = loss + fkd; kdl = kdl + fkd.detach()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            bs = len(y)
            tl += loss.item() * bs; tn += bs; tkd += kdl.item() * bs
            for h in heads:
                tce[h] += ce[h].item() * bs
                tcorr[h] += (out[h].argmax(1) == y).sum().item()
        train_time = time.time() - t0
        vl, vacc, *_ = evaluate(model, cfg, va_loader, dev, len(val_items), C)
        row = {"epoch": ep, "lr": opt.param_groups[0]["lr"], "train_loss": tl / tn, "train_kd": tkd / tn,
               **{f"train_ce_{h}": tce[h] / tn for h in heads}, **{f"train_acc_{h}": tcorr[h] / tn for h in heads},
               "val_loss": vl, **getattr(evaluate, "last_terms", {}), **{f"val_acc_{h}": v for h, v in vacc.items()},
               "train_time_s": train_time, "epoch_time_s": time.time() - t0}
        log.append(row)
        pd.DataFrame(log).to_csv(os.path.join(args.out, "log.csv"), index=False)
        sel = vacc[cfg["select"]]
        if sel > best:
            best = sel
            torch.save({"model": model.state_dict(), "epoch": ep, "val_acc": sel, "select": cfg["select"]},
                       os.path.join(args.out, "best.pth"))
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "epoch": ep,
                    "feat_kd": feat_kd.state_dict() if feat_kd is not None else None,
                    "vt_proj": vt_proj.state_dict() if vt_proj is not None else None,
                    "best": best, "log": log, "gen": g.get_state(), "torch_rng": torch.get_rng_state()}, last_path)
        print(f"ep {ep:3d} lr {row['lr']:.2e} train_loss {tl/tn:.4f} val_loss {vl:.4f} val_acc "
              + " ".join(f"{h}={v:.4f}" for h, v in vacc.items()) + f"  {row['epoch_time_s']:.0f}s", flush=True)

    # ---- 8. single test evaluation of the val-selected checkpoint; writes test_logits.npz, val_logits.npz, summary.json
    ck = torch.load(os.path.join(args.out, "best.pth"), map_location="cpu", weights_only=False)
    model.load_state_dict(ck["model"])
    te_loader = DataLoader(Clips(test_items, need_rgb), batch_size=32, shuffle=False, num_workers=args.workers)
    tl_, tacc, logits, labels, gate, feats = evaluate(model, cfg, te_loader, dev, len(test_items), C, keep_feats=True)
    blank = np.zeros((len(test_items), C), np.float32)
    np.savez_compressed(os.path.join(args.out, "test_logits.npz"), labels=labels,
                        paths=np.array([it[0].meta.clip_path[it[1]] for it in test_items]),
                        spatial=logits.get("spatial", blank), caption=logits.get("caption", blank),
                        fused=logits.get("fused", blank), gate=np.nan_to_num(gate, nan=-1), fill_frac=np.zeros(len(test_items)),
                        train_dataset=args.dataset, eval_dataset=args.dataset, split="test",
                        checkpoint=os.path.abspath(os.path.join(args.out, "best.pth")), meta=str({"epoch": ck["epoch"]}),
                        heads=np.array(heads), **feats)
    save_val_logits(model, cfg, va_loader, dev, val_items, C, heads, args.out)
    summ = {"best_epoch": ck["epoch"], "val_select": cfg["select"], "val_acc_selected": ck["val_acc"],
            "test_acc": tacc, "total_train_time_h": sum(r["epoch_time_s"] for r in log) / 3600,
            "end_time": time.strftime("%Y-%m-%d %H:%M:%S")}
    json.dump(summ, open(os.path.join(args.out, "summary.json"), "w"), indent=1)
    print("SUMMARY", json.dumps(summ))


if __name__ == "__main__":
    main()
