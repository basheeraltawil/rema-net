#!/usr/bin/env python3
"""Export the deployed REMA-Net student (RGB only) to TorchScript for the robot.

Run on the desktop (needs the training code + pytorchvideo). The Jetson then needs only PyTorch:
the exported file contains the X3D-S encoder, positional encoding, self-attention, the student head
AND the input normalisation, so the robot code cannot drift from the training preprocessing.

Input of the exported module : uint8 tensor [1, T, 224, 224, 3] (RGB, full frame resized to 224x224,
                               exactly as the training cache stores frames)
Output                        : logits [1, num_classes]

Writes to --out_dir:
  rema_student_fp32.ts, rema_student_fp16.ts   TorchScript (traced) models
  rema_student_meta.json                         classes, T, sizes, normalisation, source checkpoint,
                                                 softmax temperature fitted on the run's validation logits

Temperature: one scalar T fitted by minimising the NLL of the student head on <run>/val_logits.npz (never on test;
same fit as tools/calibration.py). rema_action_node.py divides the logits by T before its confidence threshold.
A run without val_logits.npz is refused unless --temperature is given explicitly.
--meta_only rewrites only the temperature fields of an existing rema_student_meta.json (no re-export).

Example:
  python robot/export_student.py \
      --run runs/ucf101/full_s0 --out_dir robot/model_ucf101
"""
import argparse, copy, json, os, sys
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


class DeployedStudent(nn.Module):
    """uint8 [B,T,224,224,3] -> logits. Same ops as tools/train_dual.py::to_input + REMADual.student."""

    def __init__(self, rema, size, mean, std, dtype):
        super().__init__()
        self.rema = rema
        self.size = size
        self.dtype = dtype
        self.register_buffer("mean", torch.tensor(mean, dtype=dtype).view(1, 1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(std, dtype=dtype).view(1, 1, 3, 1, 1))

    def forward(self, x):
        B, T = x.shape[0], x.shape[1]
        x = x.permute(0, 1, 4, 2, 3).to(self.dtype).div(255.0)
        x = F.interpolate(x.flatten(0, 1), size=(self.size, self.size), mode="bilinear", align_corners=False)
        x = (x.view(B, T, 3, self.size, self.size) - self.mean) / self.std
        return self.rema.student(x)[0]


def fit_temperature(run):
    """T minimising the validation NLL of the student head; returns (T, val_ece_before, val_ece_after, n)."""
    from scipy.optimize import minimize_scalar
    from scipy.special import log_softmax
    f = os.path.join(run, "val_logits.npz")
    if not os.path.exists(f):
        return None
    z = np.load(f, allow_pickle=True)
    L, y = z["spatial"].astype(np.float64), z["labels"].astype(int)
    nll = lambda t: float(-log_softmax(L / t, 1)[np.arange(len(y)), y].mean())
    T = float(minimize_scalar(nll, bounds=(0.05, 20), method="bounded").x)
    return T, nll(1.0), nll(T), len(y)


def temperature_fields(args):
    if args.temperature > 0:
        return {"temperature": args.temperature, "temperature_source": "set by hand (--temperature)"}
    r = fit_temperature(args.run)
    if r is None:
        sys.exit(f"{args.run} has no val_logits.npz: give --temperature explicitly (1.0 = uncalibrated)")
    T, n0, n1, n = r
    print(f"temperature {T:.3f} (val NLL {n0:.3f} -> {n1:.3f}, {n} clips)")
    return {"temperature": round(T, 4), "temperature_source": f"fitted on {os.path.relpath(args.run, ROOT)}/val_logits.npz "
            f"({n} clips, student head, NLL {n0:.3f} -> {n1:.3f})"}


def swap_swish(module):
    n = 0
    for name, child in module.named_children():
        if type(child).__name__ == "Swish":
            setattr(module, name, nn.SiLU()); n += 1
        else:
            n += swap_swish(child)
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="training run dir with best.pth, config.json, test_logits.npz")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--device", default="cpu", help="device used for tracing (cpu is fine)")
    ap.add_argument("--temperature", type=float, default=0.0, help="0 = fit on <run>/val_logits.npz")
    ap.add_argument("--meta_only", action="store_true", help="only update the temperature in an existing meta file")
    args = ap.parse_args()
    if args.meta_only:
        mf = os.path.join(args.out_dir, "rema_student_meta.json")
        meta = json.load(open(mf))
        assert os.path.normpath(meta["source_run"]) == os.path.normpath(os.path.relpath(args.run, ROOT)), \
            f"meta file was exported from {meta['source_run']}, not {args.run}"
        meta.update(temperature_fields(args))
        json.dump(meta, open(mf, "w"), indent=1)
        print("updated", mf); return
    tfields = temperature_fields(args)
    from models.rema_dual import REMADual
    sem_dim = {"caption": 128, "zeros": 128, "clip": 512}

    cfg = json.load(open(os.path.join(args.run, "config.json")))
    z = np.load(os.path.join(args.run, "test_logits.npz"))
    C = z["spatial"].shape[1]
    classes = [str(i) for i in range(C)]
    for p, l in zip(z["paths"], z["labels"]):  # class name = parent folder of the clip
        classes[int(l)] = str(p).split("/")[-2]
    size = int(cfg.get("input_size") or {"x3d_s": 160, "resnet18": 224}[cfg["backbone"]])
    mean, std = {"x3d_s": ([0.45] * 3, [0.225] * 3),
                 "resnet18": ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])}[cfg["backbone"]]
    T = 20

    rema = REMADual(C, pretrained=False, backbone=cfg["backbone"], sem_dim=sem_dim[cfg.get("sem", "caption")])
    ck = torch.load(os.path.join(args.run, "best.pth"), map_location="cpu", weights_only=False)
    rema.load_state_dict(ck["model"], strict=True)
    rema.eval()
    # pytorchvideo's Swish is a Python autograd.Function (not exportable); nn.SiLU computes the same x*sigmoid(x)
    probe = torch.randint(0, 256, (1, 20, 224, 224, 3), dtype=torch.uint8)
    with torch.no_grad():
        before = DeployedStudent(rema, size, mean, std, torch.float32).eval()(probe)
    n_sw = swap_swish(rema)
    with torch.no_grad():
        after = DeployedStudent(rema, size, mean, std, torch.float32).eval()(probe)
    print(f"replaced {n_sw} Swish -> SiLU, max |logit diff| = {float((before - after).abs().max()):.2e}")
    os.makedirs(args.out_dir, exist_ok=True)
    dev = torch.device(args.device)
    example = torch.randint(0, 256, (1, T, 224, 224, 3), dtype=torch.uint8, device=dev)
    ref = None
    for name, dt in (("fp32", torch.float32), ("fp16", torch.float16)):
        if dt == torch.float16 and dev.type == "cpu":
            # fp16 conv is not supported on CPU in all builds; trace on GPU if available
            if not torch.cuda.is_available():
                print("skip fp16 export (no CUDA)"); continue
            d = torch.device("cuda")
        else:
            d = dev
        m = DeployedStudent(copy.deepcopy(rema), size, mean, std, torch.float32).to(d).eval()
        if dt == torch.float16:
            m = m.half(); m.dtype = torch.float16
        with torch.no_grad():
            ts = torch.jit.trace(m, example.to(d), check_trace=False)
            ts = torch.jit.freeze(ts)
            out = ts(example.to(d)).float().cpu()
            if ref is None:
                ref = out
            print(f"{name}: max |logit diff| vs fp32 trace = {float((out - ref).abs().max()):.4f}")
        ts.save(os.path.join(args.out_dir, f"rema_student_{name}.ts"))

    # sanity: traced fp32 == eager student on the same input
    with torch.no_grad():
        eager = DeployedStudent(rema, size, mean, std, torch.float32).eval()(example.cpu())
        ts32 = torch.jit.load(os.path.join(args.out_dir, "rema_student_fp32.ts"), map_location="cpu")
        diff = float((ts32(example.cpu()) - eager).abs().max())
    print(f"traced vs eager (fp32, cpu): max |diff| = {diff:.2e}")
    meta = dict(classes=classes, num_frames=T, cache_size=224, input_size=size, mean=mean, std=std,
                input_format="uint8 [1,T,224,224,3] RGB, full frame resized to 224x224 (no crop)",
                source_run=os.path.relpath(args.run, ROOT), source_epoch=int(ck.get("epoch", -1)),
                source_val_acc=float(ck.get("val_acc", float("nan"))), backbone=cfg["backbone"],
                dataset=cfg.get("dataset"), trace_check_max_abs_diff=diff, exported_with_torch=torch.__version__, **tfields)
    json.dump(meta, open(os.path.join(args.out_dir, "rema_student_meta.json"), "w"), indent=1)
    print("wrote", args.out_dir)


if __name__ == "__main__":
    main()
