#!/usr/bin/env python3
"""
REMA-Net live viewer (ROS 2): shows the camera image with the three most probable actions overlaid.

Subscribes : <rgb_topic>                (sensor_msgs/Image, or <rgb_topic>/compressed with compressed:=true)
             <action_topic>             (std_msgs/String, JSON published by rema_action_node.py)
Displays   : an OpenCV window: camera frame, top-3 actions with calibrated probability bars, the published label
             ("uncertain" below min_conf of the action node), model time, end-to-end delay and prediction rate.

It is a separate process from rema_action_node.py, so drawing the window never delays inference; do not run it
during the latency measurement (run_measurement.sh does not start it). Needs a display (on the robot: X forwarding,
or run it on a laptop in the same ROS_DOMAIN_ID and use compressed:=true over Wi-Fi).

  python3 rema_viewer_node.py --ros-args -p rgb_topic:=/head_front_camera/rgb/image_raw
Keys in the window: q or Esc = quit (or Ctrl-C in the terminal), s = save a screenshot (viewer_<time>.png in the current folder).
"""
import json
import time
from collections import deque

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import CompressedImage, Image
from std_msgs.msg import String


def image_to_bgr(msg):
    """sensor_msgs/Image -> HxWx3 uint8 BGR without cv_bridge (same encodings as rema_action_node.py)."""
    enc = msg.encoding.lower()
    ch = {"rgb8": 3, "bgr8": 3, "rgba8": 4, "bgra8": 4, "mono8": 1}.get(enc)
    if ch is None:
        raise ValueError(f"unsupported encoding {msg.encoding}")
    a = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.step)[:, :msg.width * ch].reshape(msg.height, msg.width, ch)
    if enc == "bgr8":
        return a
    if enc == "rgb8":
        return a[..., ::-1]
    if enc == "rgba8":
        return a[..., 2::-1]
    if enc == "bgra8":
        return a[..., :3]
    return np.repeat(a, 3, axis=2)


class RemaViewer(Node):
    def __init__(self):
        super().__init__("rema_viewer")
        P = self.declare_parameter
        self.rgb_topic = P("rgb_topic", "/head_front_camera/rgb/image_raw").value
        self.compressed = P("compressed", False).value
        self.action_topic = P("action_topic", "/rema_action/action").value
        self.width = int(P("window_width", 960).value)      # displayed width in pixels (height keeps the aspect ratio)
        self.stale_sec = float(P("stale_sec", 2.0).value)   # grey out the overlay if no prediction for this long
        self.save_after = float(P("save_after_sec", 0.0).value)  # >0: save one screenshot after this many seconds
        self.save_path = P("save_path", "viewer_snapshot.png").value
        self.t_start = time.monotonic()
        self.frame, self.pred, self.t_pred = None, None, 0.0
        self.pred_t = deque(maxlen=30)
        qos = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST, depth=1)
        if self.compressed:
            self.create_subscription(CompressedImage, self.rgb_topic + "/compressed", self.on_compressed, qos)
        else:
            self.create_subscription(Image, self.rgb_topic, self.on_image, qos)
        self.create_subscription(String, self.action_topic, self.on_action, 10)
        self.win = "REMA-Net: top-3 actions"
        try:
            cv2.namedWindow(self.win, cv2.WINDOW_NORMAL)
        except cv2.error:
            raise SystemExit("this OpenCV build has no window support (pip 'opencv-python-headless'); run the viewer "
                             "with a Python whose OpenCV has GTK/Qt, e.g. /usr/bin/python3 (apt python3-opencv), "
                             "or set VIEWER_PY in run_demo.sh")
        self.get_logger().info(f"camera {self.rgb_topic}{'/compressed' if self.compressed else ''}, "
                               f"actions {self.action_topic}")

    def on_image(self, msg):
        self.frame = image_to_bgr(msg)

    def on_compressed(self, msg):
        self.frame = cv2.imdecode(np.frombuffer(msg.data, np.uint8), cv2.IMREAD_COLOR)

    def on_action(self, msg):
        self.pred, self.t_pred = json.loads(msg.data), time.monotonic()
        self.pred_t.append(self.t_pred)

    def render(self):
        if self.frame is None:
            img = np.zeros((360, 640, 3), np.uint8)
            cv2.putText(img, f"waiting for {self.rgb_topic} ...", (20, 180), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (255, 255, 255), 1, cv2.LINE_AA)
            return img
        h, w = self.frame.shape[:2]
        img = cv2.resize(self.frame, (self.width, int(h * self.width / w)), interpolation=cv2.INTER_AREA)
        H, W = img.shape[:2]
        s = W / 960.0                                         # scale fonts and boxes with the window width
        panel_h = int(150 * s)
        over = img.copy()
        cv2.rectangle(over, (0, 0), (W, panel_h), (0, 0, 0), -1)
        img = cv2.addWeighted(over, 0.55, img, 0.45, 0)
        if self.pred is None:
            cv2.putText(img, f"waiting for {self.action_topic} ...", (int(15 * s), int(45 * s)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8 * s, (255, 255, 255), 2, cv2.LINE_AA)
            return img
        stale = time.monotonic() - self.t_pred > self.stale_sec
        colors = [(80, 200, 80), (60, 170, 230), (200, 160, 60)] if not stale else [(130, 130, 130)] * 3
        x0, bar_w, row = int(15 * s), int(300 * s), int(38 * s)
        for i, (name, p) in enumerate(self.pred.get("topk", [])[:3]):
            y = int(35 * s) + i * row
            cv2.rectangle(img, (x0, y - int(22 * s)), (x0 + bar_w, y + int(6 * s)), (70, 70, 70), -1)
            cv2.rectangle(img, (x0, y - int(22 * s)), (x0 + int(bar_w * float(p)), y + int(6 * s)), colors[i], -1)
            cv2.putText(img, f"{i + 1}. {name.replace('_', ' ')}", (x0 + bar_w + int(12 * s), y),
                        cv2.FONT_HERSHEY_SIMPLEX, (0.85 if i == 0 else 0.7) * s, (255, 255, 255),
                        2 if i == 0 else 1, cv2.LINE_AA)
            cv2.putText(img, f"{100 * float(p):.0f}%", (x0 + int(6 * s), y), cv2.FONT_HERSHEY_SIMPLEX, 0.6 * s,
                        (255, 255, 255), 1, cv2.LINE_AA)
        rate = (len(self.pred_t) - 1) / (self.pred_t[-1] - self.pred_t[0]) if len(self.pred_t) > 1 else 0.0
        info = (f"label: {self.pred.get('label', '?')}   model {self.pred.get('model_ms', float('nan')):.1f} ms   "
                f"newest frame -> label {self.pred.get('e2e_ms', float('nan')):.0f} ms   {rate:.1f} predictions/s"
                + ("   (no recent prediction)" if stale else ""))
        cv2.putText(img, info, (x0, panel_h - int(12 * s)), cv2.FONT_HERSHEY_SIMPLEX, 0.5 * s, (230, 230, 230), 1,
                    cv2.LINE_AA)
        return img


def main():
    rclpy.init()
    node = RemaViewer()
    try:
        while rclpy.ok():
            try:
                rclpy.spin_once(node, timeout_sec=0.01)
            except Exception:   # context shut down by a signal (Ctrl-C / kill)
                break
            img = node.render()
            cv2.imshow(node.win, img)
            k = cv2.waitKey(1) & 0xFF
            # quit with q / Esc / Ctrl-C (window-visibility queries are unreliable on remote displays such as xrdp)
            if k in (ord("q"), 27):
                break
            if node.save_after > 0 and time.monotonic() - node.t_start > node.save_after:
                cv2.imwrite(node.save_path, img); node.get_logger().info(f"saved {node.save_path}"); node.save_after = 0
            if k == ord("s"):
                f = f"viewer_{time.strftime('%Y%m%d_%H%M%S')}.png"
                cv2.imwrite(f, img); node.get_logger().info(f"saved {f}")
    except KeyboardInterrupt:
        pass
    finally:
        cv2.destroyAllWindows()
        try:
            node.destroy_node()
            rclpy.try_shutdown()
        except Exception:
            pass


if __name__ == "__main__":
    main()
