#!/bin/bash
#SBATCH --job-name=hyena-hybrid-concat-stack1131-seed1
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

# Seed 1. Same architecture as gelan-s-hyena-hybrid-noncausal-concat.yaml (the
# best result on record, 0.36804 2-seed avg: CNN+Hyena dual-path at every
# backbone AND neck site, CNN branches fully intact everywhere). ONLY change:
# the backbone's P4 site (HyenaRepNCSPELAN4, backbone index 6) is repeated 3x
# instead of 1x -- same yaml n-field mechanism as
# gelan-s-hyena-structinit-noncausal-stack1131.yaml, zero code changes, three
# independent (non-shared-weight, verified) HyenaRepNCSPELAN4 instances chained
# via the generic parse_model repeat. Neck, P2/P3/P5 backbone sites, and every
# hyperparameter untouched.
#
# Motivation: P4-stacking was validated on the CNN-free single-path backbone
# (0.35491 -> 0.36282, +0.79pt) but has never been tested on the dual-path
# hybrid backbone, which still has the CNN branch present at every site. The
# dual-path hybrid is currently the best config on record (0.36804 > 0.36282),
# so this checks whether stacking helps further on top of the architecture
# that's already winning, rather than only on the one where CNN was removed.
#
# Params: 10,253,880 (vs 8,703,164 for the unstacked hybrid, +17.8% -- three
# full CNN+Hyena blocks at P4 instead of one, by construction). Not
# params-matched to anything -- exploratory signal first, same protocol as
# every other capacity test in this series.
#
# Verified before submitting: real model build, one forward + backward pass,
# zero dead/frozen parameters other than model.22.dfl.conv.weight (the
# standard frozen DFL conv present in every DDetect config in this repo).
CKPT=train/gelan-s-hyena-hybrid-concat-stack1131-100ep-cocosmall-seed1/weights/last.pt
if [ -f "$CKPT" ]; then
  echo "Found existing checkpoint at $CKPT -- resuming"
  python train_backup.py --resume "$CKPT"
else
  echo "No existing checkpoint -- starting fresh"
  python train_backup.py \
    --cfg models/detect/gelan-s-hyena-hybrid-noncausal-concat-stack1131.yaml \
    --data ../../data/coco/coco_small.yaml \
    --hyp ../../data/hyps/hyp.scratch-high.yaml \
    --epochs 100 --batch-size 32 --imgsz 640 \
    --device 0 --workers 8 --seed 1 \
    --name gelan-s-hyena-hybrid-concat-stack1131-100ep-cocosmall-seed1 \
    --project train
fi
