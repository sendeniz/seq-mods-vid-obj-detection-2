#!/bin/bash
#SBATCH --job-name=hyena-structinit-noncausal-seed1
#SBATCH --account=aglandgraf
#SBATCH --partition=scavenger
#SBATCH --qos=standard
#SBATCH --nodelist=g016
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=18:00:00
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

# seed1 of the non-causal kernel test -- queued alongside seed0 from the start so the
# result is a 2-seed average directly comparable to structinit's own 2-seed anchor
# (0.3508 / 0.3535 -> 0.3522), rather than a single number judged against a noise band
# that was measured on the causal architecture.
#
# This is the question that gates the rest of the investigation (H x 2 reach, whether
# bi_fusion='concat' still earns its +7.66pt once kernels are genuinely two-sided,
# whether the fwd/bwd filter pair is still worth its params, and whether the T-scale
# Hyena-vs-CNN comparison needs redoing on a fixed architecture) -- so it is worth
# resolving properly in one round rather than in two.
CKPT=train/gelan-s-hyena-structinit-noncausal-100ep-cocosmall-seed1/weights/last.pt
if [ -f "$CKPT" ]; then
  echo "Found existing checkpoint at $CKPT -- resuming"
  python train_backup.py --resume "$CKPT"
else
  echo "No existing checkpoint -- starting fresh"
  python train_backup.py \
    --cfg models/detect/gelan-s-hyena-structinit-noncausal.yaml \
    --data ../../data/coco/coco_small.yaml \
    --hyp ../../data/hyps/hyp.scratch-high.yaml \
    --epochs 100 --batch-size 32 --imgsz 640 \
    --device 0 --workers 8 --seed 1 \
    --name gelan-s-hyena-structinit-noncausal-100ep-cocosmall-seed1 \
    --project train
fi
