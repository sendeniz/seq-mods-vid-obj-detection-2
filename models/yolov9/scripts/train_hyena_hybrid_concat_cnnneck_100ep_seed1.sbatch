#!/bin/bash
#SBATCH --job-name=hyena-hybrid-concat-cnnneck-seed1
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

# Seed 1. Same backbone as gelan-s-hyena-hybrid-noncausal-concat.yaml (the best
# result on record, 0.36804 2-seed avg: CNN+Hyena dual-path backbone AND neck).
# ONLY change: the 4 neck sites are reverted from HyenaRepNCSPELAN4 back to
# plain stock RepNCSPELAN4 -- not a capacity-matched control, the actual stock
# GELAN-S neck module, no Hyena branch at all. Backbone (dual-path, unstacked --
# hyena_depth=3 at P4 came back a null result, see
# train_hyena_hybrid_concat_hyenadepth3_100ep*.sbatch) is untouched.
#
# Motivation: the CNN-replace-control (passenger-check) result covered all 8
# sites together (backbone + neck), showing Hyena isn't just a passenger in
# aggregate -- but it doesn't say whether that holds separately in the neck.
# Separately, a fully CNN-free neck (no CNN branch at all, projection + bare
# HyenaBlock, with and without a local-conv pre-mixer) trained clearly worse
# than the dual-path neck on the same backbone at every checkpoint through
# epoch 80+ (both runs). That raises the opposite question: does the neck's
# Hyena branch matter at all, or would plain stock CNN alone do just as well
# there, for less?
#
# Params: 7,879,108 (vs 8,703,164 for the dual-path neck, -824,056, -9.5%).
#
# Verified before submitting: real model build, one forward + backward pass,
# zero dead/frozen parameters other than model.22.dfl.conv.weight (the
# standard frozen DFL conv present in every DDetect config in this repo).
CKPT=train/gelan-s-hyena-hybrid-concat-cnnneck-100ep-cocosmall-seed1/weights/last.pt
if [ -f "$CKPT" ]; then
  echo "Found existing checkpoint at $CKPT -- resuming"
  python train_backup.py --resume "$CKPT"
else
  echo "No existing checkpoint -- starting fresh"
  python train_backup.py \
    --cfg models/detect/gelan-s-hyena-hybrid-noncausal-concat-cnnneck.yaml \
    --data ../../data/coco/coco_small.yaml \
    --hyp ../../data/hyps/hyp.scratch-high.yaml \
    --epochs 100 --batch-size 32 --imgsz 640 \
    --device 0 --workers 8 --seed 1 \
    --name gelan-s-hyena-hybrid-concat-cnnneck-100ep-cocosmall-seed1 \
    --project train
fi
