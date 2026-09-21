#!/bin/bash
#SBATCH --job-name=gelants-hyenandop-hybrid-concat
#SBATCH --account=aglandgraf
#SBATCH --partition=scavenger
#SBATCH --qos=standard
#SBATCH --nodelist=g016
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=72:00:00
#SBATCH --requeue
#SBATCH --output=slurm-%x-%j.out
#SBATCH --error=slurm-%x-%j.err

set -eo pipefail

set +eu
source ~/.bashrc
conda activate seq-obj
set -eu

echo "conda env active: $CONDA_DEFAULT_ENV"

cd /home/denis93/seq-mods-vid-obj-detection/models/yolov9

# Full COCO, 300 epochs. Same architecture and widths as the companion
# gelan-ts-hyena-hybrid-concat run (dual-path CNN+Hyena at every backbone and
# neck site, gelan-ts's Mamba-YOLO-T-matched widths, unstacked). ONLY change:
# our own HyenaBlock is replaced by HyenaNDBlock -- a thin wrapper around the
# REFERENCE HyenaOperator2d (models/hyenand/.../timm/models/layers/hyena2d.py),
# used as-is with its own real run defaults (order=2, filter_order=64,
# directional_mode='standard' -- confirmed directly from main.py's argparse),
# wrapped exactly the way their own reference Block class deploys it (prenorm
# -> operator -> residual, then prenorm -> MLP -> residual, using their own
# timm Mlp class). Same single-variable isolation methodology already used at
# coco_small scale, now at the properly Mamba-YOLO-T-matched budget.
#
# Params: 6,063,781 (vs our own HyenaBlock's 6,031,381 at these same widths,
# +32,400, +0.5% -- vs Mamba-YOLO-T's real 6,131,704, still -1.1% smaller).
# All three (ours, reference HyenaND, Mamba-YOLO-T) within ~1.6% of each
# other at this scale -- genuinely comparable capacity across the board.
#
# Verified before submitting: real model build, a full forward + backward
# pass at 640x640 (this operator is pure PyTorch, no CUDA dependency, so this
# was fully verified end-to-end, not just construction-checked), zero dead/
# frozen parameters other than model.22.dfl.conv.weight (the standard frozen
# DFL conv present in every DDetect config in this repo). Training settings
# pulled directly from an already-completed gelan-ts family run's own
# opt.yaml (train/gelan-ts-baseline-300ep-cocofull), not guessed.
CKPT=train/gelan-ts-hyenandop-hybrid-concat-300ep-cocofull/weights/last.pt
if [ -f "$CKPT" ]; then
  echo "Found existing checkpoint at $CKPT -- resuming"
  python train_backup.py --resume "$CKPT"
else
  echo "No existing checkpoint -- starting fresh"
  python train_backup.py \
    --cfg models/detect/gelan-ts-hyenandop-hybrid-concat.yaml \
    --data ../../data/coco/coco.yaml \
    --hyp ../../data/hyps/hyp.scratch-high.yaml \
    --epochs 300 --batch-size 32 --imgsz 640 \
    --device 0 --workers 8 \
    --name gelan-ts-hyenandop-hybrid-concat-300ep-cocofull \
    --project train
fi
