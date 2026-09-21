#!/bin/bash
#SBATCH --job-name=g500-hyenand-ref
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

# 2) Same architecture with Zimerman & Wolf's HyenaND operator (seq + 2D filter, order 2, filter order 64) in place of our Hyena block.
# Params: 5,962,917.
#
# RECIPE (all five 500-epoch runs share it): the official YOLOv9/GELAN training recipe from the YOLOv9 README --
# hyp.scratch-high.yaml, 500 epochs, --close-mosaic 15, --min-items 0, from scratch, image size 640, single GPU
# batch 32 (the README's single-GPU GELAN batch), SGD (the trainer's default; the README command does not set it).
# Full COCO (coco.yaml, 118,287 train / 5,000 val images). Widths are Mamba-YOLO-T's (P2=32/P3=64/P4=128/P5=256),
# not the official gelan-t widths.
#
# 500 epochs take about 5.7 days on one H100 at the speeds measured on g016, more than the 72 h partition limit, so the
# job will be killed at the limit: resubmit this same script and it resumes from weights/last.pt (see below).
CKPT=train/gelan-ts-hyenandop-seq-2dfilter-hybrid-concat-500ep-cocofull/weights/last.pt
if [ -f "$CKPT" ]; then
  echo "Found existing checkpoint at $CKPT -- resuming"
  python train_backup.py --resume "$CKPT"
else
  echo "No existing checkpoint -- starting fresh"
  python train_backup.py \
    --cfg models/detect/gelan-ts-hyenandop-hybrid-concat.yaml \
    --data ../../data/coco/coco.yaml \
    --hyp ../../data/hyps/hyp.scratch-high.yaml \
    --epochs 500 --batch-size 32 --imgsz 640 \
    --min-items 0 --close-mosaic 15 \
    --device 0 --workers 8 \
    --name gelan-ts-hyenandop-seq-2dfilter-hybrid-concat-500ep-cocofull \
    --project train --exist-ok
fi
