#!/usr/bin/env python3
"""
Evaluate a released REMA-Net student checkpoint on the test split of its dataset.

Reads the compact clip cache written by tools/build_compact_cache.py (20 frames per clip) and reports top-1 / top-5
accuracy, macro-F1, and the expected calibration error (15 bins) before and after temperature scaling with the
temperature stored in the checkpoint (fitted on the validation split).

Usage:
  python tools/evaluate_released.py --dataset ucf101 --checkpoint checkpoints/ucf101/rema_student_ucf101.pth \
      [--cache /data/Datasets/rema_cache_u8] [--out results/eval_ucf101.json]
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
from scipy.special import softmax
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train_dual as td  # noqa: E402
from metrics import classification_metrics, ece_score, topk  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=list(td.NUM_CLASSES))
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--cache", default=td.CACHE)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--amp", type=int, default=-1, help="-1: as in training (bf16 autocast), 0: float32")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    td.CACHE = args.cache
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = dict(ck["config"])
    assert cfg["dataset"] == args.dataset, f"checkpoint was trained on {cfg['dataset']}"
    td.set_backbone_input(cfg["backbone"], cfg["input_size"])
    td.SEM = cfg["sem"]
    C = td.NUM_CLASSES[args.dataset]
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type == "cpu" or args.amp == 0:
        cfg["amp"] = 0
    model = td.make_model(cfg, C, pretrained=False)   # every weight comes from the checkpoint
    model.load_state_dict(ck["model"], strict=True)
    model.to(dev)

    _, _, test_items = td.build_splits(args.dataset, cfg.get("ucf_val_groups", [8, 9]))
    loader = DataLoader(td.Clips(test_items, True), batch_size=args.batch_size, shuffle=False, num_workers=args.workers)
    with torch.no_grad():
        _, acc, logits, labels, _, _ = td.evaluate(model, cfg, loader, dev, len(test_items), C)
    z = logits["spatial"].astype(np.float64)
    T = float(ck.get("temperature", 1.0))
    p, pT = softmax(z, 1), softmax(z / T, 1)
    m = classification_metrics(p, labels, C)
    res = {"dataset": args.dataset, "checkpoint": os.path.basename(args.checkpoint), "n_test": int(len(labels)),
           "top1": 100 * topk(p, labels, 1), "top5": 100 * topk(p, labels, 5),
           "macro_f1": 100 * m["macro_F1"], "temperature": T,
           "ece_T1": 100 * ece_score(p, labels)[0], "ece_T": 100 * ece_score(pT, labels)[0],
           "mean_conf_T": 100 * float(pT.max(1).mean()), "amp_bf16": bool(cfg["amp"]), "torch": torch.__version__,
           "device": torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu"}
    print(json.dumps(res, indent=1))
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        json.dump(res, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
