#!/bin/bash
# Full latency measurement of the deployed student on THIS machine (desktop RTX 4090 + RealSense D435, or the
# Jetson on the robot): 1) stand-alone benchmark, 2) live ROS 2 run (camera node + action node) in FP16 and FP32.
# Usage:  bash run_measurement.sh <out_dir> [model_dir=model_ucf101] [live_seconds=120] [camera=realsense|robot] \
#                                  [rgb_topic=/head_front_camera/rgb/image_raw] [compressed=false]
#   camera=realsense : starts realsense_camera_node.py (desktop test rig)
#   camera=robot     : uses the robot's own camera topic (default /head_front_camera/rgb/image_raw on the TIAGo;
#                      pass another topic as the 5th argument, find it with: ros2 topic list | grep -i image)
# GPU should be idle (no training jobs); on Jetson run `sudo nvpmodel -m 0 && sudo jetson_clocks` first.
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
OUT="$(mkdir -p "$1" && cd "$1" && pwd)"; MODEL="${2:-model_ucf101}"; SECS="${3:-120}"; CAM="${4:-realsense}"
TOPIC="${5:-/head_front_camera/rgb/image_raw}"; COMP="${6:-false}"
if [ -f "$OUT/live_fp32.json" ] && [ "${FORCE:-0}" != 1 ]; then
  echo "a finished measurement exists in $OUT (live_fp32.json); not overwritten. Use FORCE=1 to repeat it."; exit 0; fi
echo "model=$MODEL camera=$CAM topic=$TOPIC compressed=$COMP seconds=$SECS ${MEASURE_NOTE:-}" > "$OUT/settings.txt"
source /opt/ros/${ROS_DISTRO:-humble}/setup.bash
export ROS_DOMAIN_ID=${ROS_DOMAIN_ID:-77}
[ "$CAM" = realsense ] && export ROS_LOCALHOST_ONLY=1
cd "$HERE"
nvidia-smi --query-gpu=name,utilization.gpu,memory.used --format=csv > "$OUT/gpu_state_before.csv" 2>/dev/null || true
python3 bench_student.py --model_dir "$MODEL" --out "$OUT/bench.json" > "$OUT/bench.log" 2>&1
for PREC in fp16 fp32; do
  if [ "$CAM" = realsense ]; then
    python3 realsense_camera_node.py > "$OUT/camera_$PREC.log" 2>&1 & CAMPID=$!
    sleep 4
  fi
  python3 rema_action_node.py --ros-args -p model_dir:=$MODEL -p precision:=$PREC -p rgb_topic:=$TOPIC -p compressed:=$COMP \
      -p stats_path:="$OUT/live_$PREC.json" > "$OUT/node_$PREC.log" 2>&1 & NODE=$!
  sleep "$SECS"
  kill -INT $NODE; wait $NODE || true
  [ "$CAM" = realsense ] && { kill -INT $CAMPID; wait $CAMPID || true; }
  sleep 3
done
nvidia-smi --query-gpu=name,utilization.gpu,memory.used --format=csv > "$OUT/gpu_state_after.csv" 2>/dev/null || true
echo "done: $OUT"; ls "$OUT"
