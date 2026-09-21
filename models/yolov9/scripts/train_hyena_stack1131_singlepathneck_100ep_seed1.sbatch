#!/bin/bash
#SBATCH --job-name=hyena-stack1131-singlepathneck-seed1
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

# Seed 1. Same backbone as gelan-s-hyena-structinit-noncausal-stack1131.yaml
# (bare HyenaBlock per stage, no CNN branch, P4 stacked x3 -- 0.36282 2-seed avg
# result). ONLY change: the neck's 4 HyenaRepNCSPELAN4 sites (CNN cascade + Hyena
# branch, concat+fuse) are replaced by HyenaNeckBlock -- a 1x1 Conv+BN+SiLU
# channel projection (mirroring Mamba-YOLO's XSSBlock.in_proj) feeding straight
# into an unmodified HyenaBlock, no CNN branch, no ELAN chunk/cascade/concat
# topology at all. Backbone yaml lines are byte-identical to stack1131's.
#
# Motivation: stack1131 tests whether a fully CNN-free backbone (already true
# from the start) benefits from depth. Its neck was still CNN+Hyena dual-path
# the whole time -- never tested as CNN-free. This is the first CNN-free-neck
# data point, backbone depth held fixed at the already-validated 1,1,3,1.
#
# Per-site HyenaNeckBlock args (img_size, filter_order=16, kernel_layers=1,
# bi_fusion='concat', causal_kernel=False, gate_order=2, use_gate=True) are
# copied exactly from the HyenaRepNCSPELAN4 call they replace at that site --
# confirmed by zipping HyenaRepNCSPELAN4's real __init__ signature against each
# site's yaml args before building this config. use_channel_mix_ffn=True always
# (no CNN left at this site to mix channels, same reasoning the dual-path neck
# already uses this setting for).
#
# Params: 8,497,248 (vs 9,201,368 for stack1131's own dual-path neck on this same
# backbone, -7.6% -- the CNN cascade removed at 4 sites is more params than the
# thin projection added back). Not params-matched to anything: this is the first
# exploratory data point on this axis, not a passenger-check control.
#
# Verified before submitting: real model build (402 layers), one forward +
# backward pass, zero dead/frozen parameters other than model.22.dfl.conv.weight
# (the standard frozen DFL conv present in every DDetect config in this repo,
# not introduced by this change).
CKPT=train/gelan-s-hyena-stack1131-singlepathneck-100ep-cocosmall-seed1/weights/last.pt
if [ -f "$CKPT" ]; then
  echo "Found existing checkpoint at $CKPT -- resuming"
  python train_backup.py --resume "$CKPT"
else
  echo "No existing checkpoint -- starting fresh"
  python train_backup.py \
    --cfg models/detect/gelan-s-hyena-stack1131-singlepathneck.yaml \
    --data ../../data/coco/coco_small.yaml \
    --hyp ../../data/hyps/hyp.scratch-high.yaml \
    --epochs 100 --batch-size 32 --imgsz 640 \
    --device 0 --workers 8 --seed 1 \
    --name gelan-s-hyena-stack1131-singlepathneck-100ep-cocosmall-seed1 \
    --project train
fi
