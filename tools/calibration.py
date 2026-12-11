#!/usr/bin/env python3
"""
calibration analysis from saved logits (tools/eval_checkpoint.py or tools/train_dual.py npz files).

For each test npz (native pairs only: train dataset == eval dataset):
  - ECE (15 equal-width bins), MCE, NLL, Brier, accuracy, mean confidence, per head
  - optional temperature scaling: T fitted by minimising NLL on the matching VALIDATION npz
    (--val_dir, same file naming with _val instead of _test); never fitted on test
  - reliability diagram (one panel per dataset, deployed student head by default) -> PDF + PNG

Usage:
  python tools/calibration.py --test_dir results/<run> --out_dir results/<date>_calibration [--val_dir ...]
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax, softmax

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from metrics import official_labels  # noqa: E402

NB = 15
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE = "#257de0", "#f47230"
NAMES = {"ucf101": "UCF101", "hmdb51": "HMDB51", "haa500": "HAA500"}


def bins(conf, correct, nb=NB):
    edges = np.linspace(0, 1, nb + 1)
    idx = np.clip(np.digitize(conf, edges[1:-1], right=True), 0, nb - 1)
    out = []
    for b in range(nb):
        m = idx == b
        out.append((edges[b], edges[b + 1], int(m.sum()),
                    float(conf[m].mean()) if m.any() else np.nan,
                    float(correct[m].mean()) if m.any() else np.nan))
    return out


def calib(logits, y, T=1.0):
    p = softmax(logits / T, 1)
    conf, pred = p.max(1), p.argmax(1)
    correct = (pred == y).astype(float)
    bs = bins(conf, correct)
    n = len(y)
    gaps = [(c / n) * abs(a - cf) for _, _, c, cf, a in bs if c > 0]
    onehot = np.eye(p.shape[1])[y]
    return {"T": T, "n": n, "acc": 100 * correct.mean(), "mean_conf": 100 * conf.mean(),
            "ece": 100 * float(sum(gaps)),
            "mce": 100 * float(max(abs(a - cf) for _, _, c, cf, a in bs if c > 0)),
            "nll": float(-log_softmax(logits / T, 1)[np.arange(n), y].mean()),
            "brier": float(((p - onehot) ** 2).sum(1).mean())}, bs


def fit_T(logits, y):
    f = lambda t: float(-log_softmax(logits / t, 1)[np.arange(len(y)), y].mean())
    return float(minimize_scalar(f, bounds=(0.05, 20), method="bounded").x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test_dir", required=True)
    ap.add_argument("--val_dir", default="")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--heads", default="spatial,caption,fused")
    ap.add_argument("--plot_head", default="spatial")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    rows, diag = [], {}
    for f in sorted(glob.glob(os.path.join(args.test_dir, "*_test.npz"))):
        d = np.load(f, allow_pickle=True)
        tr, ev = str(d["train_dataset"]), str(d["eval_dataset"])
        if tr != ev:
            continue
        y = official_labels(d)
        vf = os.path.join(args.val_dir, os.path.basename(f).replace("_test.npz", "_val.npz")) if args.val_dir else ""
        dv = np.load(vf, allow_pickle=True) if vf and os.path.exists(vf) else None
        for h in args.heads.split(","):
            if h not in d.files:
                continue
            r, bs = calib(d[h].astype(np.float64), y)
            rows.append({"dataset": tr, "head": h, "scaling": "none", **r, "file": f})
            if h == args.plot_head:
                diag[tr] = (bs, r)
            if dv is not None and h in dv.files:
                T = fit_T(dv[h].astype(np.float64), official_labels(dv))
                r2, bs2 = calib(d[h].astype(np.float64), y, T)
                rows.append({"dataset": tr, "head": h, "scaling": "temperature(val)", **r2, "file": f})
                if h == args.plot_head:
                    diag[tr + "_T"] = (bs2, r2)
    df = pd.DataFrame(rows)
    stem = os.path.join(args.out_dir, f"calibration{args.tag}")
    df.to_csv(stem + ".csv", index=False)
    pd.set_option("display.width", 220)
    print(df.drop(columns="file").to_string(float_format=lambda v: f"{v:.3f}"))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                         "ytick.color": INK2, "font.family": "DejaVu Sans"})
    order = [k for k in ["ucf101", "hmdb51", "haa500"] if k in diag]
    if not order:
        return
    fig, axes = plt.subplots(1, len(order), figsize=(2.4 * len(order), 2.5), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, k in zip(axes, order):
        bs, r = diag[k]
        lo = np.array([b[0] for b in bs]); w = 1 / NB
        acc = np.array([b[4] for b in bs]); cnt = np.array([b[2] for b in bs])
        m = cnt > 0
        ax.plot([0, 1], [0, 1], color=INK2, lw=1, ls="--", zorder=1)
        ax.bar(lo[m] + w / 2, acc[m], width=w * 0.86, color=BLUE, zorder=2, label="accuracy")
        cf = np.array([b[3] for b in bs])
        ax.scatter(cf[m], acc[m], s=0, zorder=3)
        ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        ax.set_xlabel("Confidence")
        ax.grid(color=GRID, lw=0.6, zorder=0); ax.set_axisbelow(True)
        for s in ["top", "right"]:
            ax.spines[s].set_visible(False)
        ax.set_title(f"{NAMES[k]}  acc {r['acc']:.1f}%  ECE {r['ece']:.1f}", fontsize=8, color=INK)
        ax2 = ax.inset_axes([0.05, 0.62, 0.38, 0.33])
        ax2.bar(lo + w / 2, cnt / cnt.sum(), width=w * 0.86, color=INK2)
        ax2.set_xticks([]); ax2.set_yticks([]); ax2.set_title("share of clips", fontsize=6, color=INK2, pad=1)
        for s in ax2.spines.values():
            s.set_color(GRID)
    axes[0].set_ylabel("Accuracy in bin")
    fig.tight_layout()
    fig.savefig(stem + f"_{args.plot_head}.pdf"); fig.savefig(stem + f"_{args.plot_head}.png", dpi=200)
    json.dump({"bins": NB, "plot_head": args.plot_head}, open(stem + "_meta.json", "w"))
    print("wrote", stem + f"_{args.plot_head}.pdf")


if __name__ == "__main__":
    main()
