#!/bin/bash
#SBATCH --job-name=g500-hyena-hybrid-amp-b128
#SBATCH --account=aglandgraf
#SBATCH --partition=scavenger
#SBATCH --qos=standard
#SBATCH --nodelist=g016
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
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

# BATCH-128 TRIAL of the AMP hybrid: identical to train_gelants_hyena_hybrid_concat_500ep_cocofull_amp.sbatch except
# --batch-size 128 (and --mem 48G, larger prefetch buffers) and its own run name (...-cocofull-amp-b128), so it never resumes the
# batch-32/64 checkpoints. On the trainer this batch equals the README's MULTI-GPU recipe on one GPU: accumulate = max(round(64/128),1) = 1
# so every optimizer update uses 128 images (924 steps per epoch instead of 1849), weight decay is scaled automatically to
# 5e-4 x 128/64 = 1e-3, lr0 stays 0.01, and BatchNorm statistics are over all 128 images (what --sync-bn gives across GPUs).
# Memory: extrapolated ~55 GB reserved from 26.9 GB (batch 32) and 36.2 GB (batch 64); an out-of-memory error shows within the first
# minute, but a very crowded batch later could still push it over -- check the reserved GB after epoch 0 (keep it under ~65 GB).
# COMPARE speed with batch 32 (~116 images/s, ~17.0 min/epoch) and batch 64 (~135 images/s, ~14.6 min/epoch): images/s = it/s x 128.
# If batch 128 is adopted, all five arms must use it. Check the log line "weight(decay=0.001)" at start-up.
#
# MIXED-PRECISION (fp16 AMP) TEST RUN of 1): same model and recipe as train_gelants_hyena_hybrid_concat_500ep_cocofull.sbatch,
# plus --amp. The Hyena FFT convolution and kernel generator run in float32 inside the model (hyena_model.py), everything
# else in fp16; validation stays fp32. Separate run name (...-cocofull-amp) so the fp32 run and this one never share a
# folder or wandb run. Watch: wandb losses for NaN/spikes, and the per-epoch log line "AMP: epoch N grad scale X,
# skipped optimizer steps K" in the .err log (a few skipped steps in epoch 0 are normal; a collapsing scale is not).
#
# 1) Our dual-path Hyena hybrid (our HyenaBlock in every backbone and neck block, concat aggregation) -- the current best model.
# Params: 6,031,381.
#
# RECIPE (all five 500-epoch runs share it): the official YOLOv9/GELAN training recipe from the YOLOv9 README --
# hyp.scratch-high.yaml, 500 epochs, --close-mosaic 15, --min-items 0, from scratch, image size 640, single GPU
# batch 32 (the README's single-GPU GELAN batch), SGD (the trainer's default; the README command does not set it).
# Full COCO (coco.yaml, 118,287 train / 5,000 val images). Widths are Mamba-YOLO-T's (P2=32/P3=64/P4=128/P5=256),
# not the official gelan-t widths.
#
# 500 epochs take about 5.7 days on one H100 at the speeds measured on g016, more than the 72 h partition limit, so the
# job will be killed at the limit: resubmit this same script and it resumes from weights/last.pt (see below).
CKPT=train/gelan-ts-hyena-hybrid-concat-500ep-cocofull-amp-b128/weights/last.pt
if [ -f "$CKPT" ]; then
  echo "Found existing checkpoint at $CKPT -- resuming"
  python train_backup.py --resume "$CKPT"
else
  echo "No existing checkpoint -- starting fresh"
  python train_backup.py \
    --cfg models/detect/gelan-ts-hyena-hybrid-concat.yaml \
    --data ../../data/coco/coco.yaml \
    --hyp ../../data/hyps/hyp.scratch-high.yaml \
    --epochs 500 --batch-size 128 --imgsz 640 \
    --min-items 0 --close-mosaic 15 \
    --device 0 --workers 8 \
    --name gelan-ts-hyena-hybrid-concat-500ep-cocofull-amp-b128 \
    --project train --exist-ok \
    --amp
fi
