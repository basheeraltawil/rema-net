#!/usr/bin/env python3
"""REMA-Net live action recognition node (ROS 2, rclpy). RGB only: no captions, no BLIP, no optical flow.

Subscribes : rgb_topic   (sensor_msgs/Image, default /head_front_camera/rgb/image_raw)
             or, with compressed:=true, <rgb_topic>/compressed (sensor_msgs/CompressedImage)
Publishes  : ~/action    (std_msgs/String, JSON: label, confidence, top-k, timing)

How it works
  1. Image callback: convert the frame to RGB, resize the FULL frame to 224x224 (as in training),
     store (timestamp, frame) in a time buffer. Cost per frame = "preprocessing".
  2. Timer at predict_hz: take T=20 frames spread uniformly over the last window_sec seconds
     (training clips are sampled uniformly over several seconds, not 20 consecutive frames),
     run the TorchScript student once (= "model latency", measured with CUDA sync),
     optionally average the softmax over the last `smooth` predictions, publish.
  3. Timing statistics are logged every 10 s and written to stats_path (JSON) on shutdown, with the
     definitions used in the paper (model latency, preprocessing per frame, peak GPU memory,
     prediction rate, camera frame rate, end-to-end delay from newest frame to published label).

Run (after `source /opt/ros/<distro>/setup.bash`):
  python3 rema_action_node.py --ros-args \
      -p model_dir:=model_ucf101 -p precision:=fp16 -p window_sec:=3.0 -p predict_hz:=7.5
"""
import json, os, threading, time
from collections import deque

import numpy as np
import cv2
import torch
import rclpy
from rclpy.node import Node
from rclpy.executors import MultiThreadedExecutor
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from sensor_msgs.msg import Image, CompressedImage
from std_msgs.msg import String


def image_to_rgb(msg):
    """sensor_msgs/Image -> HxWx3 uint8 RGB without cv_bridge."""
    enc = msg.encoding.lower()
    ch = {"rgb8": 3, "bgr8": 3, "rgba8": 4, "bgra8": 4, "mono8": 1}.get(enc)
    if ch is None:
        raise ValueError(f"unsupported encoding {msg.encoding}")
    a = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.step)[:, :msg.width * ch]
    a = a.reshape(msg.height, msg.width, ch)
    if enc == "rgb8":
        return a
    if enc == "bgr8":
        return a[..., ::-1]
    if enc == "rgba8":
        return a[..., :3]
    if enc == "bgra8":
        return a[..., 2::-1]
    return np.repeat(a, 3, axis=2)


def pct(v, q):
    return float(np.percentile(v, q)) if len(v) else float("nan")


class RemaActionNode(Node):
    def __init__(self):
        super().__init__("rema_action")
        here = os.path.dirname(os.path.abspath(__file__))
        P = self.declare_parameter
        self.rgb_topic = P("rgb_topic", "/head_front_camera/rgb/image_raw").value
        self.compressed = P("compressed", False).value
        model_dir = P("model_dir", os.path.join(here, "model_ucf101")).value
        self.precision = P("precision", "fp16").value          # fp16 | fp32
        self.window_sec = float(P("window_sec", 3.0).value)    # temporal extent of the T sampled frames
        self.predict_hz = float(P("predict_hz", 7.5).value)    # how often a label is produced
        self.smooth = int(P("smooth", 3).value)                # average softmax over last k predictions (1 = off)
        self.topk = int(P("topk", 3).value)
        self.min_conf = float(P("min_conf", 0.0).value)        # below this, label is published as "uncertain"
        # softmax temperature fitted on the validation split (tools/calibration.py --val_dir); min_conf is
        # compared with the calibrated probability. 0 = use "temperature" from rema_student_meta.json, else 1.
        self.temp_param = float(P("temperature", 0.0).value)
        self.stats_path = P("stats_path", os.path.join(here, "jetson_stats.json")).value
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if self.device.type == "cpu":
            self.precision = "fp32"

        if not os.path.isabs(model_dir):
            model_dir = os.path.join(here, model_dir)
        meta = json.load(open(os.path.join(model_dir, "rema_student_meta.json")))
        self.classes, self.T, self.S = meta["classes"], int(meta["num_frames"]), int(meta["cache_size"])
        self.temp = self.temp_param if self.temp_param > 0 else float(meta.get("temperature", 1.0))
        self.model = torch.jit.load(os.path.join(model_dir, f"rema_student_{self.precision}.ts"),
                                    map_location=self.device).eval()
        self.get_logger().info(f"model {model_dir} ({self.precision}, {len(self.classes)} classes) on {self.device}")
        self._warmup()

        self.buf = deque()                 # (t_receive, t_stamp, frame224)
        self.lock = threading.Lock()
        self.prob_hist = deque(maxlen=max(1, self.smooth))
        self.st = dict(pre_ms=[], model_ms=[], e2e_ms=[], n_frames=0, n_pred=0, t0=time.monotonic(), t_first_pred=None,
                       frame_t=deque(maxlen=300))

        qos = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST, depth=2)
        g_img, g_inf = MutuallyExclusiveCallbackGroup(), MutuallyExclusiveCallbackGroup()
        if self.compressed:
            self.create_subscription(CompressedImage, self.rgb_topic + "/compressed", self.on_image, qos, callback_group=g_img)
        else:
            self.create_subscription(Image, self.rgb_topic, self.on_image, qos, callback_group=g_img)
        self.pub = self.create_publisher(String, "~/action", 10)
        self.create_timer(1.0 / self.predict_hz, self.on_timer, callback_group=g_inf)
        self.create_timer(10.0, self.log_stats)
        self.get_logger().info(f"listening on {self.rgb_topic}{'/compressed' if self.compressed else ''}; "
                               f"T={self.T} frames over {self.window_sec}s, {self.predict_hz} Hz")

    # ------------------------------------------------------------------ model
    def _warmup(self, n=20):
        x = torch.zeros(1, self.T, self.S, self.S, 3, dtype=torch.uint8, device=self.device)
        with torch.inference_mode():
            for _ in range(n):
                self.model(x)
        if self.device.type == "cuda":
            torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()

    # ------------------------------------------------------------------ input
    def on_image(self, msg):
        t_rx = time.monotonic()
        t0 = time.perf_counter()
        if self.compressed:
            rgb = cv2.imdecode(np.frombuffer(msg.data, np.uint8), cv2.IMREAD_COLOR)[..., ::-1]
        else:
            rgb = image_to_rgb(msg)
        f = cv2.resize(np.ascontiguousarray(rgb), (self.S, self.S), interpolation=cv2.INTER_LINEAR)
        pre = (time.perf_counter() - t0) * 1e3
        stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        with self.lock:
            self.buf.append((t_rx, stamp, f))
            while self.buf and t_rx - self.buf[0][0] > self.window_sec + 0.5:
                self.buf.popleft()
            self.st["pre_ms"].append(pre); self.st["n_frames"] += 1; self.st["frame_t"].append(t_rx)

    def sample_window(self):
        """T frames spread uniformly (by receive time) over the last window_sec seconds."""
        with self.lock:
            if len(self.buf) < self.T:
                return None
            t_end = self.buf[-1][0]
            if t_end - self.buf[0][0] < 0.9 * self.window_sec:
                return None                                  # window not filled yet
            times = np.array([b[0] for b in self.buf])
            targets = np.linspace(t_end - self.window_sec, t_end, self.T)
            idx = np.clip(np.searchsorted(times, targets), 0, len(times) - 1)
            frames = np.stack([self.buf[i][2] for i in idx])
            newest = self.buf[-1][0]
        return frames, newest

    # ------------------------------------------------------------------ inference
    def on_timer(self):
        w = self.sample_window()
        if w is None:
            return
        frames, t_newest = w
        x = torch.from_numpy(frames).unsqueeze(0).to(self.device, non_blocking=True)
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.inference_mode():
            logits = self.model(x)
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        model_ms = (time.perf_counter() - t0) * 1e3
        p = torch.softmax(logits.float() / self.temp, 1)[0].cpu().numpy()
        self.prob_hist.append(p)
        ps = np.mean(self.prob_hist, 0)
        top = np.argsort(-ps)[:self.topk]
        conf = float(ps[top[0]])
        label = self.classes[top[0]] if conf >= self.min_conf else "uncertain"
        e2e_ms = (time.monotonic() - t_newest) * 1e3
        if self.st["t_first_pred"] is None:
            self.st["t_first_pred"] = time.monotonic()
        self.st["model_ms"].append(model_ms); self.st["e2e_ms"].append(e2e_ms); self.st["n_pred"] += 1
        self.pub.publish(String(data=json.dumps(dict(
            label=label, confidence=round(conf, 4),
            topk=[[self.classes[i], round(float(ps[i]), 4)] for i in top],
            model_ms=round(model_ms, 2), e2e_ms=round(e2e_ms, 1)))))

    # ------------------------------------------------------------------ statistics
    def summary(self):
        s = self.st
        el = time.monotonic() - s["t0"]
        ft = list(s["frame_t"])
        cam_fps = (len(ft) - 1) / (ft[-1] - ft[0]) if len(ft) > 1 and ft[-1] > ft[0] else float("nan")
        mem = torch.cuda.max_memory_allocated() / 2**20 if self.device.type == "cuda" else float("nan")
        return dict(
            device=torch.cuda.get_device_name(0) if self.device.type == "cuda" else "cpu",
            precision=self.precision, T=self.T, window_sec=self.window_sec, predict_hz_target=self.predict_hz,
            smooth=self.smooth, elapsed_s=round(el, 1), frames=s["n_frames"], predictions=s["n_pred"],
            camera_fps=round(cam_fps, 2),
            # predictions per second, counted from the first prediction (the window-filling time is excluded)
            prediction_rate_hz=round((s["n_pred"] - 1) / (time.monotonic() - s["t_first_pred"]), 2)
            if s["n_pred"] > 1 else None,
            model_latency_ms_median=round(pct(s["model_ms"], 50), 2), model_latency_ms_p90=round(pct(s["model_ms"], 90), 2),
            preprocess_ms_per_frame_median=round(pct(s["pre_ms"], 50), 2),
            newest_frame_to_label_ms_median=round(pct(s["e2e_ms"], 50), 1),
            peak_gpu_mem_mb=round(mem, 1), torch=torch.__version__)

    def log_stats(self):
        s = self.summary()
        self.get_logger().info(
            f"cam {s['camera_fps']} fps | pred {s['prediction_rate_hz']} Hz | model {s['model_latency_ms_median']} ms "
            f"(p90 {s['model_latency_ms_p90']}) | pre {s['preprocess_ms_per_frame_median']} ms/frame | "
            f"frame->label {s['newest_frame_to_label_ms_median']} ms | GPU {s['peak_gpu_mem_mb']} MB")

    def save_stats(self):
        s = self.summary()
        json.dump(s, open(self.stats_path, "w"), indent=1)
        self.get_logger().info(f"stats written to {self.stats_path}")


def main():
    rclpy.init()
    node = RemaActionNode()
    ex = MultiThreadedExecutor(num_threads=3)
    ex.add_node(node)
    try:
        ex.spin()
    except KeyboardInterrupt:
        pass
    finally:
        node.save_stats()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
