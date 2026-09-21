#!/bin/bash
#SBATCH --job-name=hyena-stack1131-seed1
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

# Backbone trunk depth 1,1,3,1 (P2,P3,P4,P5), seed 1. Base is the anchor
# (gelan-s-hyena-structinit-noncausal, 0.35491 2-seed avg, 8,058,136 params,
# depths 1,1,1,1); ONLY the backbone n fields change. Neck untouched.
#
# Motivation: a code-verified comparison against HyenaND, S4/SaShiMi and Mamba-YOLO
# found that all three scale capacity the same way -- more INDEPENDENT, residual-wrapped
# blocks stacked SERIALLY ON THE TRUNK, where each block's output is the next block's
# entire input. Mamba-YOLO's backbone is 3,3,9,3 in yaml, which at T-scale's
# depth_multiple=0.33 becomes 1,1,3,1: the classic 1:1:3:1 pattern concentrating depth
# at P4. Ours has always been 1,1,1,1 -- we have never tested trunk depth at all.
#
# This is the axis our two prior capacity attempts BOTH missed:
#   - kernel_order: chained fftconv2d passes with no nonlinearity/norm between them,
#     which by convolution associativity collapses to one bigger composite LTI filter.
#     Not depth at all. Ruled out.
#   - gate_order=4: added cycles INSIDE one block's single shared residual scope, on an
#     ELAN side branch. Measured WORSE than the anchor (~0.340 vs 0.35491, gap stable
#     from epoch 40 on, both seeds). Falsified as a capacity knob.
# Neither adds trunk depth. This config does, and it is the first test of it.
#
# NOTE on DropPath: initially suspected as a missing ingredient, but verified that all
# three reference implementations default drop_path=0 and no config in this repo sets a
# nonzero rate -- including Mamba-YOLO-T, where it is never passed from yaml or parser.
# It is present-but-inactive infrastructure in all of them, so it is NOT what explains
# their scaling and is deliberately not added here.
#
# Zero code changes: HyenaBlock is channel-preserving (parser sets c2=c1) and falls
# through to parse_model's generic nn.Sequential(*(m(*args) for _ in range(n))), so the
# yaml n field stacks them directly. Verified: builds and forward-passes.
#
# Uncontrolled for params deliberately (exploratory signal first, params-matched
# confirmation only if positive, same protocol as prior capacity tests):
# 9,201,368 params, +14.2% vs anchor. Walltime raised to 24h since the deeper P4 stage
# is slower per epoch and gate_order4 hit an 18h TIMEOUT at epoch ~90.
CKPT=train/gelan-s-hyena-stack1131-100ep-cocosmall-seed1/weights/last.pt
if [ -f "$CKPT" ]; then
  echo "Found existing checkpoint at $CKPT -- resuming"
  python train_backup.py --resume "$CKPT"
else
  echo "No existing checkpoint -- starting fresh"
  python train_backup.py \
    --cfg models/detect/gelan-s-hyena-structinit-noncausal-stack1131.yaml \
    --data ../../data/coco/coco_small.yaml \
    --hyp ../../data/hyps/hyp.scratch-high.yaml \
    --epochs 100 --batch-size 32 --imgsz 640 \
    --device 0 --workers 8 --seed 1 \
    --name gelan-s-hyena-stack1131-100ep-cocosmall-seed1 \
    --project train
fi
