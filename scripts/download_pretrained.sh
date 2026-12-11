#!/bin/bash
# Kinetics-400 X3D weights of the PyTorchVideo model zoo (Apache-2.0), needed for training only:
# X3D-S initialises the student (models/rema_dual.py), X3D-M the video teacher (tools/train_video_teacher.py).
set -e
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; D="$ROOT/checkpoints_pretrained"; mkdir -p "$D"
ZOO=https://dl.fbaipublicfiles.com/pytorchvideo/model_zoo/kinetics
while read -r sum src dst; do
  [ -f "$D/$dst" ] || { echo "downloading $src"; curl -fL --retry 3 -o "$D/$dst.part" "$ZOO/$src"; mv "$D/$dst.part" "$D/$dst"; }
  echo "$sum  $D/$dst" | sha256sum -c -
done <<LIST
26b95f1605d49650b54049db40ba3a56e023b86b58c3b3e0e10e0992a9c8682f X3D_S.pyth X3D_S_kinetics400.pyth
eb9583d5f5a988a5c5f06f75760b070a5c9715794bd3b0536b78bd30595dcf67 X3D_M.pyth X3D_M_kinetics400.pyth
LIST
