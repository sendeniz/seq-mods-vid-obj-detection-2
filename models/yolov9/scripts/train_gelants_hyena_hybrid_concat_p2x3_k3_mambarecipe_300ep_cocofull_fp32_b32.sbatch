#!/bin/bash
#SBATCH --job-name=g300-hyena-hybrid-p2x3-k3-mambarecipe-fp32-b32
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

# Same model (gelan-ts-hyena-hybrid-concat-p2x3-k3.yaml, 3/1/1/1 stacking,
# bidirectional=True, n_kernels=3, bi_fusion='concat') and same Mamba-YOLO-
# matched recipe as the AMP version
# (train_gelants_hyena_hybrid_concat_p2x3_k3_mambarecipe_300ep_cocofull_amp_b64.sbatch),
# EXCEPT no --amp (full fp32 throughout) and --batch-size 32 instead of 64
# (fp32 uses more GPU memory per sample). Gradient accumulation in
# train_backup.py (accumulate = round(nbs/batch_size)) keeps the EFFECTIVE
# batch size and optimizer-step cadence equal to the bs=64 run, so this is a
# clean precision-only comparison, not confounded by batch size.
#
# Diagnostic purpose: this exact config went NaN at epoch 3/batch 56 under
# AMP -- even faster than any of the single-kernel (n_kernels=1) AMP
# failures, despite using the long-proven 'concat' fusion mechanism. Mirrors
# the single-kernel fp32 diagnostic (which survived cleanly through 13+
# epochs, ~26K+ batches, before being cancelled -- no NaN at all). If this
# ALSO survives under fp32, that's strong evidence the issue is a genuine
# AMP/fp16 precision edge case in newly-added code (the n_kernels
# generalization's chunk-splitting / extra-kernel / wider fuse_norm+fuse_bi
# path, never exercised under real training before this week) rather than
# anything fundamental about kernel count itself. Own run name/dir so this
# never touches or resumes any other run's checkpoint; starts fresh.
CKPT=train/gelan-ts-hyena-hybrid-concat-p2x3-k3-mambarecipe-300ep-cocofull-fp32-b32/weights/last.pt
if [ -f "$CKPT" ]; then
  echo "Found existing checkpoint at $CKPT -- resuming"
  python train_backup.py --resume "$CKPT"
else
  echo "No existing checkpoint -- starting fresh"
  python train_backup.py \
    --cfg models/detect/gelan-ts-hyena-hybrid-concat-p2x3-k3.yaml \
    --data ../../data/coco/coco.yaml \
    --hyp ../../data/hyps/hyp.scratch-mambamatch.yaml \
    --epochs 300 --batch-size 32 --imgsz 640 \
    --min-items 0 --close-mosaic 10 \
    --device 0 --workers 8 \
    --name gelan-ts-hyena-hybrid-concat-p2x3-k3-mambarecipe-300ep-cocofull-fp32-b32 \
    --project train --exist-ok
fi
