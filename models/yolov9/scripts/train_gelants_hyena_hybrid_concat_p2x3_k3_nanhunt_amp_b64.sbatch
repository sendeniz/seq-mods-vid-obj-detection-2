#!/bin/bash
#SBATCH --job-name=g300-hyena-p2x3-k3-nanhunt-amp-b64
#SBATCH --account=aglandgraf
#SBATCH --partition=scavenger
#SBATCH --qos=standard
#SBATCH --nodelist=g016
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=24:00:00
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

# Diagnostic run: same model (gelan-ts-hyena-hybrid-concat-p2x3-k3.yaml,
# n_kernels=3, concat fusion) and same recipe as the earlier AMP run that
# went NaN at epoch 3/batch 56, EXCEPT HYENA_NAN_HUNT=1 is set. This enables
# temporary instrumentation in hyena_model.py (zero effect when unset, see
# that file's _nan_hunt_check) that checks finiteness after every major step
# inside HyenaBlock.forward (in_proj, short_conv, each fftconv2d output,
# fuse_norm, fuse_bi, final gate multiply, out_proj, residual, channel_mix_ffn)
# and the moment any of them first goes non-finite, prints exactly which
# step, saves that op's input, and replays it through the same op forced to
# fp32 to directly test whether it's a precision-specific edge case -- then
# raises immediately to stop training right there (no point continuing once
# caught). Own run name/dir so this never touches or resumes any other run's
# checkpoint; starts fresh.
CKPT=train/gelan-ts-hyena-p2x3-k3-nanhunt-amp-b64/weights/last.pt
if [ -f "$CKPT" ]; then
  echo "Found existing checkpoint at $CKPT -- resuming"
  HYENA_NAN_HUNT=1 python train_backup.py --resume "$CKPT"
else
  echo "No existing checkpoint -- starting fresh"
  HYENA_NAN_HUNT=1 python train_backup.py \
    --cfg models/detect/gelan-ts-hyena-hybrid-concat-p2x3-k3.yaml \
    --data ../../data/coco/coco.yaml \
    --hyp ../../data/hyps/hyp.scratch-mambamatch.yaml \
    --epochs 300 --batch-size 64 --imgsz 640 \
    --min-items 0 --close-mosaic 10 \
    --device 0 --workers 8 \
    --name gelan-ts-hyena-p2x3-k3-nanhunt-amp-b64 \
    --project train --exist-ok \
    --amp
fi
