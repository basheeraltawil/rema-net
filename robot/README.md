# REMA-Net on a robot (ROS 2)

Only the RGB student runs at inference time: no teacher, captions or optical flow. The TorchScript files contain the
whole model including input normalisation, so neither the training code nor PyTorchVideo is needed here.

| File | What it does |
|---|---|
| `rema_action_node.py` | subscribes to a camera topic, keeps the frames of the last few seconds, predicts the action and publishes JSON on `/rema_action/action` |
| `rema_viewer_node.py` | window with the camera image and the three most probable actions (calibrated probabilities), model time, delay and prediction rate |
| `run_demo.sh` | starts the action node and the viewer with one command |
| `run_measurement.sh` | latency measurement: stand-alone benchmark and two live runs (FP16, FP32) |
| `webcam_demo.py` | webcam window with the top-3 actions, without ROS (see the main README) |
| `bench_student.py` | stand-alone latency benchmark (no ROS) |
| `realsense_camera_node.py` | publishes an Intel RealSense D435 on `/head_front_camera/rgb/image_raw` (test without a robot) |
| `video_publisher.py` | plays a video file on the camera topic (test without a camera) |
| `export_student.py` | exports a trained run (`runs/<dataset>/student_s<seed>`) to TorchScript |
| `model_<dataset>/` | TorchScript models (downloaded by `scripts/download_checkpoints.sh`) and `rema_student_meta.json` |

Requirements: ROS 2 (Humble or later), Python 3, PyTorch with CUDA (on a Jetson, the JetPack wheel), `numpy`, and for
the viewer an OpenCV with window support (`sudo apt install python3-opencv`; pip "headless" builds cannot open windows,
so `run_demo.sh` starts the viewer with `/usr/bin/python3`; change it with `VIEWER_PY=...`).

## Live demo

```bash
ros2 topic list | grep -i image                                  # find the camera topic
bash run_demo.sh /head_front_camera/rgb/image_raw model_ucf101 fp16          # topic, model, precision
bash run_demo.sh /head_front_camera/rgb/image_raw model_ucf101 fp16 true     # <topic>/compressed (e.g. over Wi-Fi)
```

Keys: `q`/`Esc` quit, `s` save a screenshot. The first label appears once the model has warmed up and the frame window
(3 s by default) is full. The models recognise the classes of their training dataset (`model_ucf101`: 101 classes,
`model_hmdb51`: 51, `model_haa500`: 500); confidence is low in poorly lit scenes.

## Action node only

```bash
source /opt/ros/humble/setup.bash
python3 rema_action_node.py --ros-args -p model_dir:=model_ucf101 -p precision:=fp16 -p rgb_topic:=<camera topic>
ros2 topic echo /rema_action/action      # {"label": ..., "confidence": ..., "topk": ..., "model_ms": ..., "e2e_ms": ...}
```

| Parameter | Default | Meaning |
|---|---|---|
| `rgb_topic` | `/head_front_camera/rgb/image_raw` | camera topic |
| `compressed` | `false` | subscribe to `<rgb_topic>/compressed` |
| `precision` | `fp16` | `fp16` or `fp32` |
| `window_sec` | `3.0` | the 20 input frames are sampled uniformly from the last `window_sec` seconds |
| `predict_hz` | `7.5` | predictions per second |
| `smooth` | `3` | average the probabilities over the last k predictions (1 = off) |
| `min_conf` | `0.0` | publish `"uncertain"` below this calibrated confidence |
| `temperature` | `0.0` | softmax temperature; 0 reads the validation-fitted value from `rema_student_meta.json` |
| `stats_path` | `jetson_stats.json` | timing summary written on Ctrl-C |

## Latency measurement

The GPU should be idle; on a Jetson set maximum clocks first (`sudo nvpmodel -m 0 && sudo jetson_clocks`).

```bash
bash run_measurement.sh results/my_device model_ucf101 120 robot <camera topic>   # robot camera
bash run_measurement.sh results/my_device model_ucf101 120 realsense             # RealSense D435 on a PC
```

The script writes `bench.json` (model only) and `live_fp16.json`, `live_fp32.json` (camera → label) with the
quantities below. An existing measurement is not overwritten unless `FORCE=1` is set.

- **model latency**: one forward pass, batch 1, 20 frames, including resizing and normalisation, CUDA-synchronised, after warm-up.
- **preprocessing**: per camera frame, colour conversion and resizing on the CPU.
- **camera rate**: frames received by the node per second.
- **prediction rate**: labels published per second.
- **newest frame → label**: time from the arrival of the newest frame in the window to publishing the label.

## Export your own model

From the repository root, after training (Section 4 of the main README):

```bash
python robot/export_student.py --run runs/ucf101/student_s0 --out_dir robot/model_ucf101_mine
```

The export writes `rema_student_fp32.ts`, `rema_student_fp16.ts` and `rema_student_meta.json` (class names,
preprocessing, and the softmax temperature fitted on the run's validation logits).
