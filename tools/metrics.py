#!/usr/bin/env python3
"""
Offline metrics from saved logits (output of tools/eval_checkpoint.py).

Prediction rules (heads of the dual-stream checkpoint):
    student   : RGB spatial head only (deployed, caption-free)
    caption   : caption-teacher head only
    fused     : gated RGB+caption head
    ens3      : mean softmax of student, caption, fused  (= training-code ensemble without the flow stream)
    logit_avg : (S_o + T_o)/2 of student and caption logits (Algorithm 1, Stage 5)

Metrics: top-1/3/5 accuracy, macro / weighted / micro precision, recall, F1
(sklearn, zero_division=0; macro = unweighted mean of per-class scores),
"active classes" (per-class F1 > 0.5), ECE (15 equal-width bins on max-softmax
confidence), NLL, Brier, mean max-softmax confidence and mean predictive entropy (nats).

Usage:
    python tools/metrics.py results/<dir>/*_test.npz --out results/<dir>/metrics.csv
"""
import argparse
import json
import os

import numpy as np
from scipy.special import log_softmax, softmax
from sklearn.metrics import precision_recall_fscore_support


def official_labels(d):
    """Labels from the clip path via the official class index (fixes the UCF101 test-label
    swap of HammerThrow/Hammering and JumpRope/JumpingJack in the pre-2026-12-10 config)."""
    ev = str(d["eval_dataset"])
    y = np.array(d["labels"])
    if ev != "ucf101":
        return y
    ci = {}
    for line in open("/data/Datasets/ucf101/classInd.txt"):
        if line.strip():
            i, n = line.split()
            ci[n] = int(i) - 1
    y2 = np.array([ci[str(p).split("/")[0]] for p in d["paths"]])
    return y2


def rule_probs(d):
    s, c, f = d["spatial"], d["caption"], d["fused"]
    return {
        "student": softmax(s, 1),
        "caption": softmax(c, 1),
        "fused": softmax(f, 1),
        "ens3": (softmax(s, 1) + softmax(c, 1) + softmax(f, 1)) / 3.0,
        "logit_avg": softmax((s + c) / 2.0, 1),
    }


def topk(p, y, k):
    idx = np.argsort(-p, 1)[:, :k]
    return float((idx == y[:, None]).any(1).mean())


def ece_score(p, y, n_bins=15):
    conf = p.max(1)
    pred = p.argmax(1)
    correct = (pred == y).astype(float)
    edges = np.linspace(0, 1, n_bins + 1)
    ece, bins = 0.0, []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.sum() == 0:
            bins.append((lo, hi, 0, np.nan, np.nan))
            continue
        acc_b, conf_b = correct[m].mean(), conf[m].mean()
        ece += m.mean() * abs(acc_b - conf_b)
        bins.append((lo, hi, int(m.sum()), acc_b, conf_b))
    return float(ece), bins


def entropy(p):
    return -(p * np.log(np.clip(p, 1e-12, 1))).sum(1)


def classification_metrics(p, y, n_classes):
    pred = p.argmax(1)
    labels = np.arange(n_classes)
    out = {"n": int(len(y)), "top1": float((pred == y).mean()),
           "top3": topk(p, y, 3), "top5": topk(p, y, 5)}
    for avg in ("macro", "weighted", "micro"):
        P, R, F, _ = precision_recall_fscore_support(y, pred, labels=labels, average=avg, zero_division=0)
        out[f"{avg}_P"], out[f"{avg}_R"], out[f"{avg}_F1"] = float(P), float(R), float(F)
    _, _, f_c, sup = precision_recall_fscore_support(y, pred, labels=labels, average=None, zero_division=0)
    out["classes_in_test"] = int((sup > 0).sum())
    out["active_F1>0.5"] = int((f_c > 0.5).sum())
    out["hm_of_macroP_macroR"] = float(2 * out["macro_P"] * out["macro_R"] / max(out["macro_P"] + out["macro_R"], 1e-12))
    out["ece15"], _ = ece_score(p, y)
    out["nll"] = float(-np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1)).mean())
    oh = np.eye(n_classes)[y]
    out["brier"] = float(((p - oh) ** 2).sum(1).mean())
    out["mean_conf"] = float(p.max(1).mean())
    out["mean_entropy"] = float(entropy(p).mean())
    return out


def uncertainty_metrics(p):
    C = p.shape[1]
    return {"n": int(len(p)), "mean_conf": float(p.max(1).mean()), "median_conf": float(np.median(p.max(1))),
            "mean_entropy": float(entropy(p).mean()), "max_entropy_logC": float(np.log(C)),
            "norm_entropy": float(entropy(p).mean() / np.log(C))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    rows = []
    for fpath in args.files:
        d = np.load(fpath, allow_pickle=True)
        tr, ev = str(d["train_dataset"]), str(d["eval_dataset"])
        y = official_labels(d)
        n_fixed = int((y != np.array(d["labels"])).sum())
        if n_fixed:
            print(f"[{os.path.basename(fpath)}] relabelled {n_fixed} clips to the official class index")
        C = d["spatial"].shape[1]
        for rule, p in rule_probs(d).items():
            row = {"file": os.path.basename(fpath), "train": tr, "eval": ev, "rule": rule}
            row.update(classification_metrics(p, y, C) if tr == ev else uncertainty_metrics(p))
            rows.append(row)
        row = {"file": os.path.basename(fpath), "train": tr, "eval": ev, "rule": "gate"}
        row.update({"gate_mean": float(d["gate"].mean()), "gate_min": float(d["gate"].min()),
                    "gate_max": float(d["gate"].max()), "fill_frac_mean": float(d["fill_frac"].mean()),
                    "fill_frac_gt5pct": int((d["fill_frac"] > 0.05).sum())})
        rows.append(row)
    import pandas as pd
    df = pd.DataFrame(rows)
    df.to_csv(args.out, index=False)
    with open(os.path.splitext(args.out)[0] + ".json", "w") as fh:
        json.dump(rows, fh, indent=1)
    pd.set_option("display.width", 250, "display.max_columns", 40)
    print(df.to_string(float_format=lambda v: f"{v:.4f}"))


if __name__ == "__main__":
    main()
