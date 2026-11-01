#!/bin/bash
#SBATCH --job-name=g500-cnnstack-p5x2-amp-b64-night
#SBATCH --account=aglandgraf
#SBATCH --partition=scavenger
#SBATCH --qos=standard
#SBATCH --nodelist=g016
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=07:30:00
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

# OVERNIGHT WINDOW RUN: batch-64 AMP version of train_gelants_cnnstack_p5x2_500ep_cocofull_amp.sbatch, time-capped so it stops by ~07:00 CEST
# (this cap set relative to submission at 2026-09-22 02:25 CEST -- recompute --time if submitting later).
# Slurm kills the job at the time limit; it is NOT requeued automatically past that point (no --requeue tag
# relied on for this purpose). Resubmit the same script later to continue from weights/last.pt.
#
# MIXED-PRECISION (fp16 AMP) VERSION of train_gelants_cnnstack_p5x2_500ep_cocofull.sbatch: identical model and recipe, plus --amp, own run name (...-cocofull-amp).
# Stacked-P5 CNN control (no FFT, nothing precision-sensitive): standard AMP; not yet run under --amp here.
# Validation stays fp32. Watch wandb losses for NaN/spikes and the per-epoch log line "AMP: epoch N grad scale X, skipped
# optimizer steps K" in the .err log (a few skipped steps in epoch 0 are normal; a collapsing scale is not).
#
# 5) Plain GELAN CNN at the same widths with the P5 backbone block stacked x2 -- the size-matched control.
# Params: 6,048,816 (+0.3% vs the Hyena hybrid).
#
# RECIPE (all five 500-epoch runs share it): the official YOLOv9/GELAN training recipe from the YOLOv9 README --
# hyp.scratch-high.yaml, 500 epochs, --close-mosaic 15, --min-items 0, from scratch, image size 640, single GPU
# batch 32 (the README's single-GPU GELAN batch), SGD (the trainer's default; the README command does not set it).
# Full COCO (coco.yaml, 118,287 train / 5,000 val images). Widths are Mamba-YOLO-T's (P2=32/P3=64/P4=128/P5=256),
# not the official gelan-t widths.
#
# 500 epochs take about 4.5 days on one H100 at the speeds measured on g016, more than the 72 h partition limit, so the
# job will be killed at the limit: resubmit this same script and it resumes from weights/last.pt (see below).
CKPT=train/gelan-ts-cnnstack-p5x2-500ep-cocofull-amp-b64/weights/last.pt
if [ -f "$CKPT" ]; then
  echo "Found existing checkpoint at $CKPT -- resuming"
  python train_backup.py --resume "$CKPT"
else
  echo "No existing checkpoint -- starting fresh"
  python train_backup.py \
    --cfg models/detect/gelan-ts-cnnstack-p5x2.yaml \
    --data ../../data/coco/coco.yaml \
    --hyp ../../data/hyps/hyp.scratch-high.yaml \
    --epochs 500 --batch-size 64 --imgsz 640 \
    --min-items 0 --close-mosaic 15 \
    --device 0 --workers 8 \
    --name gelan-ts-cnnstack-p5x2-500ep-cocofull-amp-b64 \
    --project train --exist-ok \
    --amp
fi
