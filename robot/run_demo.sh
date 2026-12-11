#!/bin/bash
# Live demo on the robot (or desktop): action node + viewer window with the top-3 actions over the camera image.
# Usage:  bash run_demo.sh [rgb_topic=/head_front_camera/rgb/image_raw] [model_dir=model_ucf101] [precision=fp16] [compressed=false]
# Examples:
#   bash run_demo.sh                                            # TIAGo head camera, UCF101 model
#   bash run_demo.sh /xtion/rgb/image_raw model_hmdb51           # another camera topic and model
#   bash run_demo.sh /head_front_camera/rgb/image_raw model_ucf101 fp16 true   # compressed images (over Wi-Fi)
# Find the camera topic with:  ros2 topic list | grep -i image
# Close the window (or press q / Esc) to stop both nodes. For latency numbers use run_measurement.sh instead
# (the window costs CPU time and is not part of the measured pipeline).
HERE="$(cd "$(dirname "$0")" && pwd)"
TOPIC="${1:-/head_front_camera/rgb/image_raw}"; MODEL="${2:-model_ucf101}"; PREC="${3:-fp16}"; COMP="${4:-false}"
source /opt/ros/${ROS_DISTRO:-humble}/setup.bash
cd "$HERE"
python3 rema_action_node.py --ros-args -p model_dir:=$MODEL -p precision:=$PREC -p rgb_topic:=$TOPIC -p compressed:=$COMP \
    -p stats_path:="$HERE/demo_stats.json" &
NODE=$!
trap 'kill -INT $NODE 2>/dev/null; wait $NODE 2>/dev/null' EXIT
# the viewer needs no torch, only rclpy + an OpenCV with window support (apt python3-opencv); pip "headless" builds have none
${VIEWER_PY:-/usr/bin/python3} rema_viewer_node.py --ros-args -p rgb_topic:=$TOPIC -p compressed:=$COMP
