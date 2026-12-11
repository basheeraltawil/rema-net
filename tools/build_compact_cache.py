#!/usr/bin/env python3
"""
Build compact, augmentation-free clip caches for fast, reproducible training.

Per clip (identical sampling to data/dataset.py::_extract_frames_and_flow):
    rgb : 20 x 224 x 224 x 3 uint8   (frames resized to 224x224, NOT normalised, NOT augmented)
    emb : 20 x 128 float32           (BLIP caption -> BERT-tiny [CLS]; caption assignment as in data/dataset.py)

Embeddings are taken from the existing `<video>_cache.pt` when it exists (they
are computed from un-augmented PIL frames, so they are valid regardless of the
transform that was used for the cached RGB tensors).  For clips without an old
cache, motion scores (Farneback, full resolution) select the top-25% frames that
are captioned with BLIP exactly as in data/dataset.py; caption strings are saved.

RGB is always re-decoded, because old training caches may contain augmented
frames (the old cache key ignored the transform).

Output (outside the project, derived data, ~3 MB/clip):
    <out_root>/<dataset>/<split>/rgb.u8      memmap [N,20,224,224,3]
    <out_root>/<dataset>/<split>/emb.npy     [N,20,128]
    <out_root>/<dataset>/<split>/meta.csv    clip_path,label,emb_source,captions,rgb_check
"""
import argparse
import heapq
import pickle
import os
import sys
import time

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config.datasets import get_dataset_config  # noqa: E402

T = 20
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def decode_clip(video_path, need_motion):
    """Verbatim frame-access logic of data/dataset.py (incl. its off-by-one
    retrieve semantics) so frames are identical to the original caches."""
    cap = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    ret, first = cap.read()
    if not ret or total <= 0:
        cap.release()
        return None, None, None
    idxs = sorted(np.linspace(0, total - 1, T, dtype=int))
    cur = 0
    prev_gray = cv2.cvtColor(first, cv2.COLOR_BGR2GRAY)
    frames, pils, motion = [], [], []
    for t in idxs:
        while cur < t:
            if not cap.grab():
                break
            cur += 1
        ret, frame = cap.retrieve()
        if not ret:
            ret, frame = cap.read()
        if not ret:
            continue
        cur += 1
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pil = Image.fromarray(rgb)
        frames.append(np.asarray(pil.resize((224, 224), Image.BILINEAR)))  # == T.Resize((224,224)) on PIL
        if need_motion:
            pils.append(pil)
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            fl = cv2.calcOpticalFlowFarneback(prev_gray, gray, None, 0.5, 3, 15, 3, 5, 1.2, 0)
            motion.append(float(np.sqrt(fl[..., 0] ** 2 + fl[..., 1] ** 2).mean()))
            prev_gray = gray
    cap.release()
    if not frames:
        return None, None, None
    n_real = len(frames)
    while len(frames) < T:
        frames.append(np.zeros((224, 224, 3), np.uint8))
    return np.stack(frames[:T]), (pils, motion, n_real), n_real


class Clips(Dataset):
    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        vpath, label, old = self.rows[i]
        emb, rgb_old = None, None
        if os.path.exists(old):
            try:
                c = torch.load(old, weights_only=False, map_location="cpu", mmap=True)
                emb = c["embeddings"].reshape(T, -1).float().numpy().copy()
                rgb_old = c["rgb_frames"][[0, T // 2, T - 1]].float().numpy().copy()
            except Exception:
                emb = None
        frames, aux, n_real = decode_clip(vpath, need_motion=emb is None)
        return i, frames, emb, rgb_old, aux


def collate(b):
    return b


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--split", required=True, choices=["train", "val", "test"])
    ap.add_argument("--out_root", default="/data/Datasets/rema_cache_u8")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--save_every", type=int, default=200)
    args = ap.parse_args()

    cfg = get_dataset_config(args.dataset)
    df = cfg[f"{args.split}_df"].reset_index(drop=True)
    if args.limit:
        df = df.iloc[: args.limit]
    ddir = cfg["test_data_dir"] if args.split == "test" else cfg["data_dir"]
    rows = []
    for _, r in df.iterrows():
        vp = os.path.join(ddir, r["clip_path"].lstrip("/"))
        rows.append((vp, int(r["label"]), vp + "_cache.pt"))
    N = len(rows)
    out = os.path.join(args.out_root, args.dataset, args.split)
    os.makedirs(out, exist_ok=True)
    rgb_path, prog_path = os.path.join(out, "rgb.npy"), os.path.join(out, "progress.pkl")
    if os.path.exists(os.path.join(out, "meta.csv")):
        print(f"SKIP {args.dataset}/{args.split}: already complete", flush=True)
        return
    if os.path.exists(prog_path) and os.path.exists(rgb_path):
        # resume: rows marked done were fully written (rgb flushed before the progress file is saved)
        with open(prog_path, "rb") as fh:
            prog = pickle.load(fh)
        assert prog["N"] == N
        rgb_mm = np.lib.format.open_memmap(rgb_path, mode="r+")
        emb_all, meta, done = prog["emb"], prog["meta"], prog["done"]
        print(f"RESUME {args.dataset}/{args.split}: {int(done.sum())}/{N} done", flush=True)
    else:
        rgb_mm = np.lib.format.open_memmap(rgb_path, mode="w+", dtype=np.uint8, shape=(N, T, 224, 224, 3))
        emb_all = np.zeros((N, T, 128), np.float32)
        meta = [None] * N
        done = np.zeros(N, bool)

    def save_progress():
        rgb_mm.flush()
        tmp = prog_path + ".tmp"
        with open(tmp, "wb") as fh:
            pickle.dump({"N": N, "emb": emb_all, "meta": meta, "done": done}, fh)
        os.replace(tmp, prog_path)

    todo = [r for j, r in enumerate(rows) if not done[j]]
    todo_idx = [j for j in range(N) if not done[j]]

    cap_model = None
    dl = DataLoader(Clips(todo), batch_size=1, num_workers=args.workers, collate_fn=collate, prefetch_factor=4)
    t0 = time.time()
    n_blip = 0
    for k, batch in enumerate(dl):
        i, frames, emb, rgb_old, aux = batch[0]
        i = todo_idx[i]
        vp, label, _ = rows[i]
        captions = ""
        if frames is None:
            raise RuntimeError(f"cannot decode {vp}")
        rgb_mm[i] = frames
        check = np.nan
        if rgb_old is not None:
            # compare with old cached (normalised) frames 0, T/2, T-1: 0 => identical, unaugmented
            new = (frames[[0, T // 2, T - 1]].astype(np.float32) / 255.0 - MEAN) / STD
            check = float(np.abs(new.transpose(0, 3, 1, 2) - rgb_old).mean())
        if emb is None:
            if cap_model is None:
                from data.dataset import get_caption_model
                cap_model = get_caption_model()
            pils, motion, n_real = aux
            kk = max(1, len(motion) // 4)
            top = set(heapq.nlargest(kk, range(len(motion)), key=lambda j: motion[j]))
            embs, caps, last, last_cap = [], [], None, None
            for j in range(len(pils)):
                if j in top or last is None:
                    with torch.no_grad():
                        e, cap_txt = cap_model(pils[j])
                    last, last_cap = e.reshape(-1).float().cpu().numpy(), cap_txt
                    n_blip += 1
                embs.append(last)
                caps.append(last_cap)
            while len(embs) < T:
                embs.append(np.zeros_like(embs[0]))
                caps.append("")
            emb = np.stack(embs[:T])
            captions = " | ".join(f"{j}:{c}" for j, c in enumerate(caps[:T]) if j == 0 or c != caps[j - 1])
            src = "blip_new"
        else:
            src = "old_cache"
        emb_all[i] = emb
        meta[i] = {"clip_path": os.path.relpath(vp, ddir), "label": label, "emb_source": src,
                   "captions": captions, "rgb_check_vs_oldcache": check}
        done[i] = True
        if k % args.save_every == 0:
            save_progress()
            el = time.time() - t0
            print(f"[{args.dataset}/{args.split}] {k+1}/{len(todo)}  {el:.0f}s  eta {el/(k+1)*(len(todo)-k-1)/60:.1f} min  blip_calls={n_blip}", flush=True)
    rgb_mm.flush()
    np.save(os.path.join(out, "emb.npy"), emb_all)
    assert done.all()
    pd.DataFrame(meta).to_csv(os.path.join(out, "meta.csv"), index=False)
    if os.path.exists(prog_path):
        os.remove(prog_path)
    m = pd.DataFrame(meta)
    print(f"DONE {args.dataset}/{args.split} N={N} {time.time()-t0:.0f}s  emb_source={m.emb_source.value_counts().to_dict()} "
          f" rgb_check: n={m.rgb_check_vs_oldcache.notna().sum()} identical(<1e-3)={(m.rgb_check_vs_oldcache<1e-3).sum()} "
          f"median={m.rgb_check_vs_oldcache.median():.4f}")


if __name__ == "__main__":
    main()
