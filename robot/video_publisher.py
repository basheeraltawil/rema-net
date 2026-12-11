#!/usr/bin/env python3
"""Test helper: publish a video file as sensor_msgs/Image on the TIAGo camera topic, so the action node
can be tested without the robot. Loops the video at its native frame rate (or --fps).

  python3 video_publisher.py --video v_Biking_g01_c01.avi [--topic /head_front_camera/rgb/image_raw] [--fps 30]
"""
import argparse, array, time
import cv2
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--topic", default="/head_front_camera/rgb/image_raw")
    ap.add_argument("--fps", type=float, default=0, help="0 = use the video's own frame rate")
    ap.add_argument("--loops", type=int, default=0, help="0 = loop forever")
    a = ap.parse_args()
    rclpy.init()
    node = Node("video_publisher")
    pub = node.create_publisher(Image, a.topic, 2)
    cap = cv2.VideoCapture(a.video)
    fps = a.fps or cap.get(cv2.CAP_PROP_FPS) or 30.0
    node.get_logger().info(f"publishing {a.video} on {a.topic} at {fps:.1f} fps")
    period, loops, nxt = 1.0 / fps, 0, time.monotonic()
    try:
        while rclpy.ok():
            ok, bgr = cap.read()
            if not ok:
                loops += 1
                if a.loops and loops >= a.loops:
                    break
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                continue
            msg = Image()
            msg.header.stamp = node.get_clock().now().to_msg()
            msg.header.frame_id = "head_front_camera_rgb_frame"
            msg.height, msg.width = bgr.shape[:2]
            msg.encoding, msg.step = "bgr8", bgr.shape[1] * 3
            msg.data = array.array("B", bgr.tobytes())  # fast path in rclpy
            pub.publish(msg)
            nxt += period
            time.sleep(max(0.0, nxt - time.monotonic()))
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
