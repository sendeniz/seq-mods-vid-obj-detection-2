#!/bin/bash
#SBATCH --job-name=gelan-ts-baseline-300ep-full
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

# gelan-ts CNN baseline (5.68M params, P4-widened to match/slightly exceed the
# Hyena T-scale variant's 5.56M), full COCO (118,287 train images), 300
# epochs, matching Mamba-YOLO's own training protocol for a fair comparison.
#
# --requeue + self-resume: the scavenger partition supports PreemptMode=REQUEUE
# (confirmed via `scontrol show partition scavenger`) -- when the owning group
# needs the node back, SLURM automatically re-runs this exact script rather
# than just killing the job outright. On re-run (whether via automatic
# preemption-requeue or a manual resubmission after the 72h walltime cap),
# this checks for an existing checkpoint first and resumes from it instead of
# starting over from scratch.
CKPT=train/gelan-ts-baseline-300ep-cocofull/weights/last.pt
if [ -f "$CKPT" ]; then
  echo "Found existing checkpoint at $CKPT -- resuming"
  python train_backup.py --resume "$CKPT"
else
  echo "No existing checkpoint -- starting fresh"
  python train_backup.py \
    --cfg models/detect/gelan-ts.yaml \
    --data ../../data/coco/coco.yaml \
    --hyp ../../data/hyps/hyp.scratch-high.yaml \
    --epochs 300 --batch-size 32 --imgsz 640 \
    --device 0 --workers 8 \
    --name gelan-ts-baseline-300ep-cocofull \
    --project train
fi
