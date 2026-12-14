#!/usr/bin/env python3
"""
REMA-Net webcam demo for a desktop PC (no ROS needed): live camera window with the three most probable actions.

  python webcam_demo.py                        # finds the colour camera, UCF101 model
  python webcam_demo.py --model hmdb51         # ucf101 | hmdb51 | haa500
  python webcam_demo.py --list                 # shows the cameras and exits
  python webcam_demo.py --source 4             # camera number, or a video file

The window shows the camera image, the top-3 actions with calibrated probabilities, the camera rate, the prediction
rate, the model time and the delay from the newest frame to the label. Keys: q or Esc = quit, s = save a screenshot,
r = start / stop a video recording, space = clear the frame buffer (use it between two actions).
Nothing is saved unless you press s or r, or pass --stats.

Same processing as rema_action_node.py: full frame resized to 224x224, T=20 frames spread uniformly over the last
--window seconds, TorchScript student, temperature scaling, mean of the last --smooth predictions.
Needs an OpenCV with window support (opencv-python, not opencv-python-headless).
"""
import argparse
import glob
import json
import os
import subprocess
import threading
import time
from collections import deque

import cv2
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
WIN = "REMA-Net webcam demo"


def cameras():
    """[(number, name, has_colour)] of the Linux video devices; colour = offers YUYV or MJPG (depth/infrared do not)."""
    out = []
    for dev in sorted(glob.glob("/dev/video*"), key=lambda d: int(d[10:])):
        n = int(dev[10:])
        try:
            name = open(f"/sys/class/video4linux/video{n}/name").read().strip()
        except OSError:
            name = "?"
        try:
            f = subprocess.run(["v4l2-ctl", "-d", dev, "--list-formats"], capture_output=True, text=True, timeout=5).stdout
            colour = "'YUYV'" in f or "'MJPG'" in f
        except (OSError, subprocess.TimeoutExpired):
            colour = None                       # v4l2-ctl not installed: unknown
        out.append((n, name, colour))
    return out


class Recognizer:
    """Camera thread (reads and resizes frames) + inference thread (one prediction every 1/hz seconds)."""

    def __init__(self, a):
        self.a = a
        self.dev = torch.device("cuda" if torch.cuda.is_available() and not a.cpu else "cpu")
        self.prec = a.precision if self.dev.type == "cuda" else "fp32"
        md = os.path.join(HERE, f"model_{a.model}")
        ts = os.path.join(md, f"rema_student_{self.prec}.ts")
        if not os.path.exists(ts):
            raise SystemExit(f"model file not found: {ts}\nDownload the released models first "
                             f"(bash scripts/download_checkpoints.sh {a.model}).")
        meta = json.load(open(os.path.join(md, "rema_student_meta.json")))
        self.classes, self.T, self.S = meta["classes"], int(meta["num_frames"]), int(meta["cache_size"])
        self.temp = float(meta.get("temperature", 1.0))
        self.net = torch.jit.load(ts, map_location=self.dev).eval()
        with torch.inference_mode():            # warm-up
            for _ in range(10 if self.dev.type == "cuda" else 2):
                self.net(torch.zeros(1, self.T, self.S, self.S, 3, dtype=torch.uint8, device=self.dev))

        self.is_file = not str(a.source).isdigit()
        self.cap = cv2.VideoCapture(a.source) if self.is_file else cv2.VideoCapture(int(a.source), cv2.CAP_V4L2)
        if not self.is_file:
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, a.width); self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, a.height)
            self.cap.set(cv2.CAP_PROP_FPS, 30)
        ok, f = self.cap.read()
        if not ok:
            raise SystemExit(f"cannot read from source {a.source}; try --list, and close other programs using the camera")
        self.file_fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.frame, self.pred, self.error = f, None, None
        self.buf, self.hist = deque(), deque(maxlen=max(1, a.smooth))
        self.lock, self.run, self.generation = threading.Lock(), True, 0
        self.cam_t, self.pred_t = deque(maxlen=60), deque(maxlen=60)
        self.model_ms, self.delay_ms, self.n_frames = [], [], 0
        self.threads = [threading.Thread(target=t, daemon=True) for t in (self.camera_loop, self.predict_loop)]
        for t in self.threads:
            t.start()

    def camera_loop(self):
        fails, t_next = 0, time.monotonic()
        while self.run:
            ok, f = self.cap.read()
            if not ok:
                if self.is_file:                # video file: play again from the start
                    self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0); self.clear()
                fails += 1
                if fails > 30:
                    self.error = "camera stopped sending images"; return
                time.sleep(0.02); continue
            fails, t = 0, time.monotonic()
            small = cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2RGB), (self.S, self.S), interpolation=cv2.INTER_LINEAR)
            with self.lock:
                self.frame = f; self.buf.append((t, small)); self.cam_t.append(t); self.n_frames += 1
                while t - self.buf[0][0] > self.a.window + 0.5:
                    self.buf.popleft()
            if self.is_file:                    # video file: keep its own speed
                t_next = max(t_next + 1 / self.file_fps, time.monotonic() - 0.1)
                time.sleep(max(0.0, t_next - time.monotonic()))

    def clear(self):
        with self.lock:
            self.buf.clear(); self.hist.clear(); self.pred = None; self.generation += 1

    def filled(self):
        """share of the time window that is filled with frames (0-1)"""
        with self.lock:
            return min(1.0, (self.buf[-1][0] - self.buf[0][0]) / (0.9 * self.a.window)) if len(self.buf) > 1 else 0.0

    def predict_loop(self):
        try:
            t_next = time.monotonic()
            while self.run:
                t_next = max(t_next + 1 / self.a.hz, time.monotonic())
                time.sleep(max(0.0, t_next - time.monotonic()))
                if self.filled() >= 1.0:
                    self.predict()
        except Exception as e:                  # show the reason instead of a frozen label
            self.error = f"prediction failed: {e}"

    def predict(self):
        with self.lock:
            if not self.buf:
                return
            gen, t_end = self.generation, self.buf[-1][0]
            times = np.array([b[0] for b in self.buf])
            idx = np.clip(np.searchsorted(times, np.linspace(t_end - self.a.window, t_end, self.T)), 0, len(times) - 1)
            x = np.stack([self.buf[i][1] for i in idx])
        x = torch.from_numpy(x).unsqueeze(0).to(self.dev)
        sync = torch.cuda.synchronize if self.dev.type == "cuda" else (lambda: None)
        sync(); t0 = time.perf_counter()
        with torch.inference_mode():
            y = self.net(x)
        sync(); ms = (time.perf_counter() - t0) * 1e3
        p = torch.softmax(y.float() / self.temp, 1)[0].cpu().numpy()
        with self.lock:
            if gen != self.generation:          # buffer was cleared meanwhile
                return
            self.hist.append(p)
            ps = np.mean(self.hist, 0)
            now = time.monotonic()
            self.pred = [(self.classes[i], float(ps[i])) for i in np.argsort(-ps)[:3]]
            self.pred_t.append(now); self.model_ms.append(ms); self.delay_ms.append((now - t_end) * 1e3)

    @staticmethod
    def rate(t):
        return (len(t) - 1) / (t[-1] - t[0]) if len(t) > 1 and t[-1] > t[0] else 0.0

    def stats(self):
        med = lambda v: round(float(np.median(v)), 2) if v else None  # noqa: E731
        with self.lock:
            return dict(model=self.a.model, device=torch.cuda.get_device_name(0) if self.dev.type == "cuda" else "cpu",
                        precision=self.prec, torch=torch.__version__, source=str(self.a.source),
                        image=f"{self.frame.shape[1]}x{self.frame.shape[0]}", window_sec=self.a.window, frames_per_prediction=self.T,
                        frames=self.n_frames, predictions=len(self.model_ms), camera_fps=round(self.rate(self.cam_t), 1),
                        predictions_per_s=round(self.rate(self.pred_t), 2), model_ms_median=med(self.model_ms),
                        newest_frame_to_label_ms_median=med(self.delay_ms), date=time.strftime("%Y-%m-%d %H:%M"))

    def close(self):
        self.run = False
        for t in self.threads:
            t.join(timeout=3)
        self.cap.release()


def draw(r, recording):
    """camera image on top, black panel with the top-3 actions and the measurements below"""
    with r.lock:
        frame, pred = r.frame, r.pred
        cam, hz = r.rate(r.cam_t), r.rate(r.pred_t)
        ms = float(np.median(r.model_ms[-30:])) if r.model_ms else 0.0
        delay = float(np.median(r.delay_ms[-30:])) if r.delay_ms else 0.0
    W = 960
    img = cv2.resize(frame, (W, int(frame.shape[0] * W / frame.shape[1])))
    panel = np.full((200, W, 3), 28, np.uint8)
    F = cv2.FONT_HERSHEY_SIMPLEX

    def text(s, x, y, size=0.6, col=(235, 235, 235), th=1):
        cv2.putText(panel, s, (x, y), F, size, col, th, cv2.LINE_AA)
    if r.error:
        text(r.error[:85], 18, 60, 0.6, (80, 80, 255))
    elif pred is None:
        text(f"collecting {r.a.window:.0f} s of video ... {100 * r.filled():.0f} %", 18, 60, 0.8)
    else:
        for i, (name, p) in enumerate(pred):
            y = 38 + 40 * i
            sure = p >= r.a.min_conf
            col = [(90, 200, 90), (220, 170, 70), (170, 170, 170)][i] if sure or i else (60, 150, 240)
            cv2.rectangle(panel, (18, y - 22), (318, y + 8), (70, 70, 70), -1)
            cv2.rectangle(panel, (18, y - 22), (18 + int(300 * p), y + 8), col, -1)
            text(f"{100 * p:.0f} %", 26, y, 0.6, (255, 255, 255), 2)
            text(f"{i + 1}. {name.replace('_', ' ')}" + ("   (uncertain)" if i == 0 and not sure else ""), 335, y,
                 0.85 if i == 0 else 0.7, th=2 if i == 0 else 1)
    text(f"camera {cam:.0f} fps   |   {hz:.1f} predictions/s   |   model {ms:.1f} ms   |   newest frame to label {delay:.0f} ms",
         18, 158, 0.52, (200, 200, 200))
    text(f"{r.a.model.upper()} model, {len(r.classes)} classes, {r.prec.upper()} on {r.dev.type.upper()}   |   "
         f"q quit   s screenshot   r record   space clear", 18, 184, 0.52, (150, 150, 150))
    if recording:
        cv2.circle(img, (W - 28, 28), 10, (0, 0, 255), -1)
    out = np.vstack([img, panel])
    return out[:out.shape[0] // 2 * 2]          # even height for the video writer


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="ucf101", choices=["ucf101", "hmdb51", "haa500"])
    ap.add_argument("--source", default="auto", help="auto, camera number (see --list) or video file")
    ap.add_argument("--list", action="store_true", help="show the cameras and exit")
    ap.add_argument("--window", type=float, default=3.0, help="seconds of video per prediction")
    ap.add_argument("--hz", type=float, default=7.5, help="predictions per second")
    ap.add_argument("--smooth", type=int, default=3, help="average the last k predictions (1 = off)")
    ap.add_argument("--min_conf", type=float, default=0.3, help="below this probability the first action is marked uncertain")
    ap.add_argument("--precision", default="fp16", choices=["fp16", "fp32"])
    ap.add_argument("--cpu", action="store_true", help="run without the GPU")
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--out", default="webcam_demo_output", help="folder for screenshots and recordings")
    ap.add_argument("--stats", default="", help="write the timing numbers to this JSON file at the end")
    ap.add_argument("--seconds", type=float, default=0, help="stop after this many seconds (0 = until q)")
    a = ap.parse_args()
    cams = cameras()
    if a.list:
        for n, name, c in cams:
            print(f"{n}: {name}  [{'colour' if c else 'unknown' if c is None else 'no colour image'}]")
        if not cams:
            print("no camera found")
        return
    if a.source == "auto":
        good = [c for c in cams if c[2]] or [c for c in cams if c[2] is None]
        if not good:
            raise SystemExit("no colour camera found; connect one or give --source <number or video file>")
        good.sort(key=lambda c: "RealSense" in c[1])      # a normal webcam first, a depth camera only if it is the only one
        a.source = str(good[0][0]); print(f"camera {a.source}: {good[0][1]}")
    try:
        cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
    except cv2.error:
        raise SystemExit("this OpenCV cannot open windows; install opencv-python instead of opencv-python-headless")
    cv2.resizeWindow(WIN, 960, 920)
    r, video, t0 = Recognizer(a), None, time.monotonic()
    vid_t0, vid_n = 0.0, 0
    try:
        while not r.error or time.monotonic() - t0 < 5:
            img = draw(r, video is not None)
            cv2.imshow(WIN, img)
            if video is not None:               # constant 25 fps video that keeps real time
                while vid_n < (time.monotonic() - vid_t0) * 25:
                    video.write(img); vid_n += 1
            k = cv2.waitKey(15) & 0xFF
            if k in (ord("q"), 27) or (a.seconds and time.monotonic() - t0 > a.seconds):
                break
            stamp = time.strftime("%Y%m%d_%H%M%S")
            if k == ord(" "):
                r.clear()
            elif k == ord("s"):
                os.makedirs(a.out, exist_ok=True)
                f = os.path.join(a.out, f"{a.model}_{stamp}.png"); cv2.imwrite(f, img); print("saved", f)
            elif k == ord("r") and video is None:
                os.makedirs(a.out, exist_ok=True)
                f = os.path.join(a.out, f"{a.model}_{stamp}.mp4")
                video = cv2.VideoWriter(f, cv2.VideoWriter_fourcc(*"mp4v"), 25, (img.shape[1], img.shape[0]))
                vid_t0, vid_n = time.monotonic(), 0; print("recording", f)
            elif k == ord("r"):
                video.release(); video = None; print("recording stopped")
    except KeyboardInterrupt:
        pass
    finally:
        if video is not None:
            video.release()
        r.close(); cv2.destroyAllWindows()
    s = r.stats(); print(json.dumps(s, indent=1))
    if r.error:
        print(r.error)
    if a.stats:
        os.makedirs(os.path.dirname(os.path.abspath(a.stats)), exist_ok=True)
        json.dump(s, open(a.stats, "w"), indent=1); print("wrote", a.stats)


if __name__ == "__main__":
    main()
