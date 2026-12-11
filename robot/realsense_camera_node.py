#!/usr/bin/env python3
"""Minimal RealSense (pyrealsense2) camera node that publishes on the SAME topic names as the TIAGo head
camera, so rema_action_node.py runs unchanged on the desktop test rig and on the robot.

  rgb_topic         /head_front_camera/rgb/image_raw       sensor_msgs/Image (rgb8)
  camera_info_topic /head_front_camera/rgb/camera_info     sensor_msgs/CameraInfo
  depth_topic       /head_front_camera/depth/image_raw     sensor_msgs/Image (16UC1, mm)  [only if publish_depth]
  frame_id          head_front_camera_rgb_frame

  python3 realsense_camera_node.py --ros-args -p width:=640 -p height:=480 -p fps:=30
"""
import array
import numpy as np
import pyrealsense2 as rs
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from sensor_msgs.msg import Image, CameraInfo


class RealSenseNode(Node):
    def __init__(self):
        super().__init__("realsense_head_camera")
        P = self.declare_parameter
        self.w, self.h, self.fps = int(P("width", 640).value), int(P("height", 480).value), int(P("fps", 30).value)
        self.frame_id = P("frame_id", "head_front_camera_rgb_frame").value
        self.depth = bool(P("publish_depth", False).value)
        qos = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST, depth=2)
        self.pub_rgb = self.create_publisher(Image, P("rgb_topic", "/head_front_camera/rgb/image_raw").value, qos)
        self.pub_info = self.create_publisher(CameraInfo, P("camera_info_topic", "/head_front_camera/rgb/camera_info").value, qos)
        self.pub_depth = self.create_publisher(Image, P("depth_topic", "/head_front_camera/depth/image_raw").value, qos) if self.depth else None

        self.pipe, cfg = rs.pipeline(), rs.config()
        cfg.enable_stream(rs.stream.color, self.w, self.h, rs.format.rgb8, self.fps)
        if self.depth:
            cfg.enable_stream(rs.stream.depth, self.w, self.h, rs.format.z16, self.fps)
        prof = self.pipe.start(cfg)
        if bool(P("keep_fps", True).value):
            # by default the RGB sensor may lower the frame rate to expose longer in dim light; keep the requested fps
            for sensor in prof.get_device().query_sensors():
                if sensor.supports(rs.option.auto_exposure_priority):
                    sensor.set_option(rs.option.auto_exposure_priority, 0)
        self.align = rs.align(rs.stream.color) if self.depth else None
        intr = prof.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
        self.info = CameraInfo(width=intr.width, height=intr.height, distortion_model="plumb_bob")
        self.info.k = [intr.fx, 0.0, intr.ppx, 0.0, intr.fy, intr.ppy, 0.0, 0.0, 1.0]
        self.info.p = [intr.fx, 0.0, intr.ppx, 0.0, 0.0, intr.fy, intr.ppy, 0.0, 0.0, 0.0, 1.0, 0.0]
        self.info.r = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
        self.info.d = list(map(float, intr.coeffs))
        self.get_logger().info(f"RealSense {self.w}x{self.h}@{self.fps} -> TIAGo topic names, frame {self.frame_id}")

    def spin_camera(self):
        while rclpy.ok():
            fs = self.pipe.wait_for_frames(timeout_ms=2000)
            if self.align:
                fs = self.align.process(fs)
            c = fs.get_color_frame()
            if not c:
                continue
            stamp = self.get_clock().now().to_msg()
            img = Image(height=self.h, width=self.w, encoding="rgb8", is_bigendian=0, step=self.w * 3)
            img.header.stamp, img.header.frame_id = stamp, self.frame_id
            img.data = array.array("B", np.asanyarray(c.get_data()).tobytes())  # array.array: avoids rclpy per-byte check (52 ms -> 0.1 ms)
            self.pub_rgb.publish(img)
            self.info.header.stamp, self.info.header.frame_id = stamp, self.frame_id
            self.pub_info.publish(self.info)
            if self.depth:
                d = fs.get_depth_frame()
                if d:
                    dm = Image(height=self.h, width=self.w, encoding="16UC1", is_bigendian=0, step=self.w * 2)
                    dm.header.stamp, dm.header.frame_id = stamp, self.frame_id
                    dm.data = array.array("B", np.asanyarray(d.get_data()).tobytes())
                    self.pub_depth.publish(dm)
            rclpy.spin_once(self, timeout_sec=0)

    def close(self):
        self.pipe.stop()


def main():
    rclpy.init()
    n = RealSenseNode()
    try:
        n.spin_camera()
    except KeyboardInterrupt:
        pass
    finally:
        n.close(); n.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
