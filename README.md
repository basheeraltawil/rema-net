# REMA-Net: Real-Time Human Action Recognition on a Service Robot via Cross-Resolution Distillation

Basheer Al-Tawil, Magnus Jung, Ayoub Al-Hamadi  
Neuro-Information Technology, Otto-von-Guericke University Magdeburg, Germany

Paper: Array (Elsevier); link added on publication · Project page: https://basheeraltawil.github.io/rema-net/

REMA-Net trains a compact video model for human action recognition on a service robot. A frozen video teacher, which
sees each clip at a higher resolution, is used only during training. The student that runs on the robot is a
Kinetics-400 pretrained X3D-S encoder with sinusoidal positional encoding and one Transformer self-attention layer:
5.63 M parameters and 6.1 GFLOPs per 20-frame clip at 160 × 160 pixels.

![REMA-Net training and deployment](docs/assets/framework.png)

This repository contains the code to prepare the data, train the teacher and the student, evaluate the released
checkpoints, and run the student on a robot with ROS 2.

## Results

Test accuracy of the REMA-Net student (mean ± standard deviation over three training seeds; validation clips share
no source video with training clips; official test splits):

| Dataset | Student, top-1 (%) | Top-3 (%) | Macro-F1 | Without teacher (%) | Gain from the teacher (points) | X3D-M teacher (%) |
|---|---|---|---|---|---|---|
| UCF101 | 93.9 ± 0.8 | 98.5 ± 0.1 | 0.937 ± 0.008 | 93.6 ± 0.0 | +0.3 ± 0.8 | 94.8 |
| HMDB51 | 70.7 ± 0.9 | 88.4 ± 0.6 | 0.705 ± 0.009 | 68.6 ± 0.4 | +2.1 ± 1.1 | 71.7 |
| HAA500 | 65.0 ± 0.7 | 83.9 ± 0.2 | 0.631 ± 0.006 | 63.1 ± 0.8 | +2.0 ± 0.5 | 67.1 |

"Gain from the teacher" is the paired difference to the same student trained without a teacher, seed by seed.
On UCF101 this difference is within the variation between seeds.

## Released models

One student per dataset, the seed with the highest **validation** accuracy (the test split was not used to choose):

| Dataset | Seed | Validation top-1 (%) | Test top-1 (%), training run | Test top-1 (%), re-evaluated | Macro-F1 (%) | Temperature | Checkpoint (MB) |
|---|---|---|---|---|---|---|---|
| UCF101 | 1 | 95.29 | 94.58 | 94.58 | 94.36 | 1.162 | 32.4 |
| HMDB51 | 1 | 70.49 | 71.70 | 71.63 | 71.37 | 1.321 | 32.3 |
| HAA500 | 0 | 67.60 | 64.27 | 64.20 | 62.49 | 0.970 | 33.6 |

Re-evaluating a checkpoint with `tools/evaluate_released.py` reproduces the test accuracy of the training run within
three test clips (0.2 points); the small differences come from bf16 versus float32 arithmetic on borderline clips.

Download the files of the [latest release](https://github.com/basheeraltawil/rema-net/releases) with

```bash
bash scripts/download_checkpoints.sh            # all datasets
bash scripts/download_checkpoints.sh hmdb51     # one dataset
```

The script checks every file against `checkpoints/SHA256SUMS`, puts the PyTorch checkpoints in
`checkpoints/<dataset>/` and the TorchScript models in `robot/model_<dataset>/`.

| File | Use |
|---|---|
| `rema_student_<dataset>.pth` | PyTorch checkpoint: state dict, training configuration, validation-fitted softmax temperature |
| `rema_student_<dataset>_fp16.ts`, `_fp32.ts` | TorchScript exports for real-time inference (no training code needed) |
| `rema_student_meta.json` | class names, preprocessing and temperature of the TorchScript models |

## Code overview

| Paper | Code |
|---|---|
| Student network (X3D-S encoder, positional encoding, self-attention, mean pooling, head) | `models/rema_dual.py`: `REMADual.student` (path described at the top of the file) |
| Video teacher, Algorithm 1 stage 1 | `tools/train_video_teacher.py`: `VideoTeacher`, fine-tuning loop |
| Training objective (Equation 6), Algorithm 1 stage 2 | `tools/train_dual.py`: reading guide at the top; the loss is assembled in step 7 of `main()` (`compute_loss` for cross-entropy, `kd` for the KL term, projector `vt_proj` for the feature term) |
| Leak-free validation split | `tools/train_dual.py`: `build_splits` |
| Augmentation (same crop and flip for student and teacher) | `tools/train_dual.py`: `gpu_augment` |
| Temperature scaling, Algorithm 1 stage 3 | `tools/calibration.py`: `fit_T` |
| Inference with calibrated confidence, Algorithm 1 stage 4 | `robot/rema_action_node.py` |
| Metrics (top-k, macro-F1, ECE) | `tools/metrics.py` |
| Clip cache (20 frames per clip) | `tools/build_compact_cache.py` |

```
REMA-Net/
├── models/          network definitions (student, caption-guided variant)
├── config/          dataset paths and constants
├── data/            dataset classes; data/annotation/ writes the split and class-index files
├── tools/           cache building, training, evaluation, calibration, metrics
├── robot/           ROS 2 nodes, viewer, latency measurement, TorchScript export
├── scripts/         download of the released models and of the Kinetics-400 X3D weights
├── checkpoints/     released checkpoints (downloaded), SHA256SUMS
└── docs/            project page (GitHub Pages)
```

## 1. Installation

Python 3.10 and an NVIDIA GPU. Install PyTorch for your CUDA version (we used torch 2.7.1 with CUDA 12.6), then

```bash
pip install -r requirements.txt
```

## 2. Data

Download the datasets and place them under `/data/Datasets` (or edit `config/datasets.py`):
- UCF101: we used the copy on [Kaggle](https://www.kaggle.com/datasets/matthewjansen/ucf101-action-recognition)
  (original release: [UCF101](https://www.crcv.ucf.edu/data/UCF101.php)). We use the videos in `UCF-101/` with the
  official split 1, `trainlist01.txt` and `testlist01.txt` (from the "Train/Test Splits" archive on the original page),
  not the `train.csv` / `val.csv` / `test.csv` split of the Kaggle copy;
- HMDB51: [HMDB51](https://serre.lab.brown.edu/hmdb51.html);
- HAA500 v1.1: [HAA500](https://www.cse.ust.hk/haa/).

| Dataset | Folder | Split files |
|---|---|---|
| UCF101 | `ucf101/UCF-101/` | official split 1: `trainlist01.txt`, `testlist01.txt`, `classInd.txt` |
| HMDB51 | `hmd51/` | official split 1, converted by `data/annotation/hmd_new_annotation.py` to `train1.csv`, `val1.csv`, `test1.csv` |
| HAA500 v1.1 | `haa500_v1_1/` | `train.csv`, `val.csv`, `test.csv`; `classInd.txt` from `data/annotation/haa_classindexing.py` |

Validation clips never share a source video with training clips. `build_splits` in `tools/train_dual.py` re-partitions
the official training list by source video (UCF101: group `gXX`, HMDB51: source video name) with a fixed seed that does
not depend on the training seed. The official test splits are used unchanged.

Build the clip cache once (20 uniformly sampled frames per clip, stored as uint8):

```bash
for ds in ucf101 hmdb51 haa500; do for sp in train val test; do
  python tools/build_compact_cache.py --dataset $ds --split $sp --out_root /data/Datasets/rema_cache_u8
done; done
```

The training and evaluation scripts read the cache from `CACHE` at the top of `tools/train_dual.py`
(`--cache` in `tools/evaluate_released.py`).

## 3. Evaluate the released checkpoints

```bash
python tools/evaluate_released.py --dataset ucf101 --checkpoint checkpoints/ucf101/rema_student_ucf101.pth
python tools/evaluate_released.py --dataset hmdb51 --checkpoint checkpoints/hmdb51/rema_student_hmdb51.pth
python tools/evaluate_released.py --dataset haa500 --checkpoint checkpoints/haa500/rema_student_haa500.pth
```

The script prints top-1 and top-5 accuracy, macro-F1, and the expected calibration error (15 bins) before and after
temperature scaling with the temperature stored in the checkpoint. `--amp 0` evaluates in float32.

## 4. Training

Download the Kinetics-400 X3D weights of the PyTorchVideo model zoo once (X3D-S initialises the student, X3D-M the
teacher; the script checks their SHA-256):

```bash
bash scripts/download_pretrained.sh
```

The commands below are those used for the paper (shown for HMDB51; replace the dataset name for UCF101 and HAA500).

**Step 1: video teacher** (X3D-M, Kinetics-400 initialisation, 16 of the 20 frames at 224 × 224 pixels, fine-tuned once
per dataset):

```bash
python tools/train_video_teacher.py --dataset hmdb51 --arch x3d_m --seed 0 --out runs/hmdb51/teacher_x3d_m_s0
```

`--arch x3d_s224` trains the control teacher of the paper: the student's own X3D-S weights at the same 224-pixel,
16-frame input.

**Step 2: student** (seeds 0, 1, 2). Cross-entropy, logit distillation (λ = 0.5, τ = 4) and feature distillation
(β = 1) from the frozen teacher, which runs on the same augmented clip:

```bash
for s in 0 1 2; do
  python tools/train_dual.py --dataset hmdb51 --config rgb_nokd --backbone x3d_s --sem caption --select spatial \
    --seed $s --lr 0.001 --epochs 30 --video_teacher runs/hmdb51/teacher_x3d_m_s0 \
    --vt_alpha 0.5 --vt_tau 4 --vt_beta 1.0 --out runs/hmdb51/student_s$s
done
```

**Reference without a teacher:** the same command without `--video_teacher` and the `--vt_*` options.

Each run writes `config.json` (with the full command and the torch version), `log.csv` (per epoch), `best.pth`
(selected on validation accuracy), `val_logits.npz`, `test_logits.npz` and `summary.json`. The test split is evaluated
once, with the checkpoint selected on validation data.

**Caption-guided variant and ablations.** `--config full` trains the student jointly with the caption stream (BLIP
captions encoded by BERT-tiny) and distils the caption head into it; `no_kd`, `caption_only`, `no_sa`, `no_pe`,
`no_gate` and `no_fused` are the ablations, `--sem zeros` gives the semantic stream no information, and `--sem clip` uses
frozen CLIP ViT-B/32 frame embeddings (`tools/extract_clip_feats.py`).

**Calibration.** `tools/calibration.py` fits the softmax temperature by negative log-likelihood on the validation
logits of a run and reports reliability bins and the expected calibration error on the test logits.

## 5. Webcam demo on a desktop PC (no ROS)

Download the models once, then start the demo from the repository folder:

```bash
bash scripts/download_checkpoints.sh ucf101   # also: hmdb51, haa500
```

```bash
python robot/webcam_demo.py --list              # show the connected cameras
python robot/webcam_demo.py                     # find the colour camera, UCF101 model
python robot/webcam_demo.py --model hmdb51      # or haa500
python robot/webcam_demo.py --source 4          # use camera 4 (or give a video file)
python robot/webcam_demo.py --stats webcam_demo_output/stats.json   # also save the timing numbers when you quit
```

The window shows the camera image, the three most probable actions with their probabilities, the camera rate, the
prediction rate, the model time and the delay from the newest frame to the label. The first label appears after about 3 seconds.

| Key | Action |
|---|---|
| `q` or `Esc` | quit and print the timing summary |
| `s` | save a screenshot in `webcam_demo_output/` |
| `r` | start or stop a video recording in `webcam_demo_output/` |
| `space` | clear the stored frames, useful between two actions |

Camera images are saved only when you press `s` or `r`. The models know only the actions of their training dataset, so every
other movement is also given one of these labels; below 30 % probability the first action is marked as uncertain.
Automatic camera selection needs Linux with `v4l2-ctl` (`sudo apt install v4l-utils`); otherwise use `--source <number>`.

The demo uses the GPU if there is one and otherwise runs on the CPU (`--cpu` forces this). The window needs an OpenCV with window
support: `opencv-python`, not `opencv-python-headless`.

## 6. Real-time use on a robot (ROS 2)

`robot/` contains a ROS 2 node that runs the TorchScript student on a camera topic and publishes the predicted action,
a viewer that shows the camera image with the three most probable actions, and a latency measurement script. See
[`robot/README.md`](robot/README.md).

```bash
bash robot/run_demo.sh <camera topic> model_ucf101 fp16     # find the topic: ros2 topic list | grep -i image
```

## Citation

```bibtex
@article{altawil_remanet,
  title   = {REMA-Net: Real-Time Human Action Recognition on a Service Robot via Cross-Resolution Distillation},
  author  = {Al-Tawil, Basheer and Jung, Magnus and Al-Hamadi, Ayoub},
  journal = {Array},
  note    = {Volume, year and DOI will be added on publication}
}
```

## License

Code: Apache License 2.0 (`LICENSE`). The released models were trained on UCF101, HMDB51 and HAA500, starting from
Kinetics-400 pretrained X3D weights (PyTorchVideo); their use is also subject to the terms of these datasets. They are
intended for research use.

## Acknowledgements

X3D models and Kinetics-400 weights from [PyTorchVideo](https://github.com/facebookresearch/pytorchvideo) (Apache-2.0).
