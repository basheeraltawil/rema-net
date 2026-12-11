#!/bin/bash
# Download the released REMA-Net students and check them against checkpoints/SHA256SUMS.
# Usage: bash scripts/download_checkpoints.sh [ucf101|hmdb51|haa500 ...]   (default: all three)
# PyTorch checkpoints go to checkpoints/<dataset>/, TorchScript models to robot/model_<dataset>/.
set -e
URL="${REMA_RELEASE_URL:-https://github.com/basheeraltawil/rema-net/releases/download/v1.0}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SUMS="$ROOT/checkpoints/SHA256SUMS"
DATASETS="${*:-ucf101 hmdb51 haa500}"
get() {  # <asset name> <destination>
  mkdir -p "$(dirname "$2")"
  if [ ! -f "$2" ]; then echo "downloading $1"; curl -fL --retry 3 -o "$2.part" "$URL/$1"; mv "$2.part" "$2"; fi
  want="$(grep "  $1\$" "$SUMS" | cut -d' ' -f1)"
  have="$(sha256sum "$2" | cut -d' ' -f1)"
  if [ "$want" != "$have" ]; then echo "SHA-256 mismatch for $1: delete $2 and download again"; exit 1; fi
  echo "ok  $2"
}
for ds in $DATASETS; do
  get "rema_student_${ds}.pth"      "$ROOT/checkpoints/$ds/rema_student_${ds}.pth"
  get "rema_student_${ds}_fp16.ts"  "$ROOT/robot/model_$ds/rema_student_fp16.ts"
  get "rema_student_${ds}_fp32.ts"  "$ROOT/robot/model_$ds/rema_student_fp32.ts"
done
