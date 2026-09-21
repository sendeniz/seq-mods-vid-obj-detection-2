#!/bin/bash
#SBATCH --job-name=hyena-stack1131-singlepathneck-v2-seed1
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

# Seed 1. Same backbone and same 4 neck sites as
# gelan-s-hyena-stack1131-singlepathneck.yaml (projection + bare HyenaBlock,
# no CNN branch), but with a LocalMix block added in front of HyenaBlock at
# each neck site: depthwise 3x3 conv -> BatchNorm -> 1x1 conv -> GELU -> 1x1
# conv, its own residual -- a direct port of Mamba-YOLO's LSBlock, the local
# conv pre-mixer XSSBlock runs before its SS2D core.
#
# Motivation: the V1 single-path neck (no local-mix stage at all) trained
# clearly worse than both references at every checkpoint through epoch 80
# (mAP@0.5:0.95 0.3196 vs 0.3516 for the same backbone with the dual-path neck,
# vs 0.3377 for the plain unstacked-backbone/dual-path-neck baseline -- a
# stable, non-closing gap, not noise). V1 was missing the local-conv stage
# XSSBlock itself relies on before its own global operator; this tests whether
# that's what was missing.
#
# Residual topology deliberately differs from XSSBlock's own choice: XSSBlock
# wraps LSBlock+SS2D in ONE shared outer residual (SS2D's skip returns to the
# pre-LSBlock tensor, so LSBlock's own residual only shapes SS2D's input, no
# separate additive path of its own to the output). Here, LocalMix and
# HyenaBlock each keep their OWN independent residual instead, stacked in
# series. Chosen because a shared/nested residual scope is exactly the failure
# mode already found in gate_order=4 (cycles inside one shared residual scope,
# no per-cycle residual, measured to collapse one block's branch/residual
# ratio from 0.209 to 0.086) -- two independent residuals avoids that, and
# needs no changes to HyenaBlock, which stays completely unmodified.
#
# Params: 8,819,296 (vs 8,497,248 for V1, +322,048 from LocalMix's 4 sites;
# vs 9,201,368 for stack1131's own dual-path neck, still -4.2%). Not
# params-matched to anything -- exploratory follow-up, same protocol as V1.
#
# Verified before submitting: real model build (430 layers), one forward +
# backward pass, zero dead/frozen parameters other than model.22.dfl.conv.weight
# (the standard frozen DFL conv present in every DDetect config in this repo).
CKPT=train/gelan-s-hyena-stack1131-singlepathneck-v2-100ep-cocosmall-seed1/weights/last.pt
if [ -f "$CKPT" ]; then
  echo "Found existing checkpoint at $CKPT -- resuming"
  python train_backup.py --resume "$CKPT"
else
  echo "No existing checkpoint -- starting fresh"
  python train_backup.py \
    --cfg models/detect/gelan-s-hyena-stack1131-singlepathneck-v2.yaml \
    --data ../../data/coco/coco_small.yaml \
    --hyp ../../data/hyps/hyp.scratch-high.yaml \
    --epochs 100 --batch-size 32 --imgsz 640 \
    --device 0 --workers 8 --seed 1 \
    --name gelan-s-hyena-stack1131-singlepathneck-v2-100ep-cocosmall-seed1 \
    --project train
fi
