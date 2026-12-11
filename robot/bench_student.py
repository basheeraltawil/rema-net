#!/usr/bin/env python3
"""Stand-alone latency benchmark of the exported student (no ROS needed). Run the SAME script on the
desktop GPU and on the Jetson so both numbers use identical definitions (paper, latency section):

  model latency   one forward pass, batch 1, T=20 frames, uint8 224x224 input (normalisation + resize to
                  160 included), CUDA-synchronised, after warm-up; median and p90 over --iters runs
  preprocessing   per camera frame: BGR->RGB + resize of the full frame to 224x224 on the CPU (cv2)
  peak GPU memory torch.cuda.max_memory_allocated during the timed runs

  python3 bench_student.py --model_dir model_ucf101 --out stats_bench_<device>.json
On Jetson, set max clocks first for stable numbers:  sudo nvpmodel -m 0 && sudo jetson_clocks
"""
import argparse, json, os, platform, time
import numpy as np
import cv2
import torch


def bench_model(path, dev, T, S, iters, warm):
    m = torch.jit.load(path, map_location=dev).eval()
    x = torch.randint(0, 256, (1, T, S, S, 3), dtype=torch.uint8, device=dev)
    with torch.inference_mode():
        for _ in range(warm):
            m(x)
        if dev.type == "cuda":
            torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
        ts = []
        for _ in range(iters):
            if dev.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            m(x)
            if dev.type == "cuda":
                torch.cuda.synchronize()
            ts.append((time.perf_counter() - t0) * 1e3)
    mem = torch.cuda.max_memory_allocated() / 2**20 if dev.type == "cuda" else float("nan")
    return dict(median_ms=round(float(np.median(ts)), 3), p90_ms=round(float(np.percentile(ts, 90)), 3),
                mean_ms=round(float(np.mean(ts)), 3), peak_gpu_mem_mb=round(mem, 1), iters=iters)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_dir", default="model_ucf101")
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--warmup", type=int, default=30)
    ap.add_argument("--cam_w", type=int, default=640)
    ap.add_argument("--cam_h", type=int, default=480)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    here = os.path.dirname(os.path.abspath(__file__))
    md = a.model_dir if os.path.isabs(a.model_dir) else os.path.join(here, a.model_dir)
    meta = json.load(open(os.path.join(md, "rema_student_meta.json")))
    T, S = int(meta["num_frames"]), int(meta["cache_size"])
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    res = dict(device=torch.cuda.get_device_name(0) if dev.type == "cuda" else platform.processor(),
               host=platform.node(), torch=torch.__version__, model_dir=os.path.basename(md),
               source_run=meta.get("source_run"), T=T, date=time.strftime("%Y-%m-%d %H:%M"))
    for prec in ("fp32", "fp16"):
        p = os.path.join(md, f"rema_student_{prec}.ts")
        if os.path.exists(p) and not (prec == "fp16" and dev.type == "cpu"):
            res[prec] = bench_model(p, dev, T, S, a.iters, a.warmup)
            print(prec, res[prec])
    frame = np.random.randint(0, 256, (a.cam_h, a.cam_w, 3), np.uint8)
    ts = []
    for _ in range(300):
        t0 = time.perf_counter()
        cv2.resize(np.ascontiguousarray(frame[..., ::-1]), (S, S), interpolation=cv2.INTER_LINEAR)
        ts.append((time.perf_counter() - t0) * 1e3)
    res["preprocess_ms_per_frame_median"] = round(float(np.median(ts)), 3)
    res["camera_frame"] = f"{a.cam_w}x{a.cam_h}"
    print("preprocess per frame (ms):", res["preprocess_ms_per_frame_median"])
    out = a.out or os.path.join(here, f"bench_{platform.node()}.json")
    json.dump(res, open(out, "w"), indent=1)
    print("wrote", out)


if __name__ == "__main__":
    main()
