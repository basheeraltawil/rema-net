#!/usr/bin/env python3
"""
Frozen CLIP ViT-B/32 (OpenAI weights via timm, locally cached) image embeddings for the 20 cached
frames of every clip: <cache>/<ds>/<split>/clip_vitb32.npy, float16 [N, 20, 512].

Used only as a candidate stronger, language-aligned *training-time* teacher input (the deployed RGB
student is unchanged). Frames are the same uint8 224x224 frames as the RGB stream (no augmentation).

Usage: python tools/extract_clip_feats.py --dataset hmdb51 --split train
"""
import argparse
import os
import time

import numpy as np
import torch

CACHE = "/data/Datasets/rema_cache_u8"
MEAN = torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(1, 3, 1, 1)
STD = torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(1, 3, 1, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--bs", type=int, default=32, help="clips per batch")
    args = ap.parse_args()
    import timm
    import glob
    f = glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--timm--vit_base_patch32_clip_224.openai/"
                                     "snapshots/*/open_clip_model.safetensors"))[0]  # local OpenCLIP file (OpenAI weights)
    m = timm.create_model("vit_base_patch32_clip_224.openai", pretrained=True,
                          pretrained_cfg_overlay=dict(file=f)).cuda().eval().half()
    d = os.path.join(CACHE, args.dataset, args.split)
    out = os.path.join(d, "clip_vitb32.npy")
    if os.path.exists(out):
        print("exists", out)
        return
    rgb = np.load(os.path.join(d, "rgb.npy"), mmap_mode="r")
    N, T = rgb.shape[:2]
    feats = np.zeros((N, T, 512), np.float16)
    t0 = time.time()
    with torch.no_grad():
        for i in range(0, N, args.bs):
            x = torch.from_numpy(np.ascontiguousarray(rgb[i:i + args.bs])).cuda()  # (b,T,224,224,3)
            b = x.shape[0]
            x = x.flatten(0, 1).permute(0, 3, 1, 2).half().div(255)
            x = (x - MEAN.cuda().half()) / STD.cuda().half()
            f = m(x)  # (b*T, 512): CLIP image embedding (timm head = CLIP visual projection)
            feats[i:i + b] = f.view(b, T, -1).float().cpu().numpy()
            if (i // args.bs) % 50 == 0:
                print(f"{args.dataset}/{args.split} {i + b}/{N} {time.time() - t0:.0f}s", flush=True)
    np.save(out + ".tmp.npy", feats)
    os.replace(out + ".tmp.npy", out)
    print("DONE", out, feats.shape, f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
