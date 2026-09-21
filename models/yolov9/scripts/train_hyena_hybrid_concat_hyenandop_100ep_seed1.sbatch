#!/bin/bash
#SBATCH --job-name=hyena-hybrid-concat-hyenandop-seed1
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

# Seed 1. Same architecture as gelan-s-hyena-hybrid-noncausal-concat.yaml (the
# best result on record, 0.36804 2-seed avg: CNN+Hyena dual-path at every
# backbone AND neck site, CNN branches fully intact everywhere). ONLY change:
# at all 8 sites, our own HyenaBlock is replaced by HyenaNDBlock -- a thin
# (B,C,H,W)<->(B,H,W,C) wrapper around the REFERENCE HyenaOperator2d
# (models/hyenand/.../timm/models/layers/hyena2d.py), used as-is with its own
# real run defaults (order=2, filter_order=64, directional_mode='standard',
# window_mode='standard' -- confirmed directly from main.py's argparse, not
# guessed), wrapped exactly the way their own reference Block class deploys it
# (prenorm -> operator -> residual, then a second prenorm -> MLP -> residual
# sublayer using their own timm Mlp class, mlp_ratio=4 -- confirmed directly
# from Block.forward). The CNN cascade, concat+fuse aggregation, and every
# other setting are byte-identical to the current best config.
#
# Motivation: this project's own HyenaBlock diverges from the reference Hyena
# design in several validated ways (bidirectional concat-fusion instead of a
# plain sum, gating, structured log-spaced init of decay/frequency). This is
# the direct test of whether those changes actually earn their keep --
# same architecture, same slot, only the operator itself changes.
#
# Params: 8,682,652 (vs 8,703,164 for our own HyenaBlock, -20,512, -0.2% --
# close enough to a true apples-to-apples comparison that any performance gap
# won't be meaningfully confounded by capacity).
#
# One integration fix, scoped to the wrapper only, not the reference operator:
# HyenaOperator2d asserts H == W == img_size exactly; yolo.py's internal
# stride-computation pass uses a synthetic 256x256 dummy input regardless of
# real training resolution (e.g. P2 sees 64x64 there, not the real 160x160),
# which the reference operator's hard assert doesn't tolerate the way our own
# HyenaBlock does. HyenaNDBlock now interpolates to img_size and back only
# when the input size doesn't already match -- a no-op at real training
# resolution (640x640 hits the correct size at every site by construction),
# it only guards that one internal probe.
#
# Verified before submitting: real model build (8 HyenaNDBlock instances at
# the correct sites), a real forward + backward pass AT 640x640 (not just the
# stride probe), zero dead/frozen parameters other than model.22.dfl.conv.weight
# (the standard frozen DFL conv present in every DDetect config in this repo).
CKPT=train/gelan-s-hyena-hybrid-concat-hyenandop-100ep-cocosmall-seed1/weights/last.pt
if [ -f "$CKPT" ]; then
  echo "Found existing checkpoint at $CKPT -- resuming"
  python train_backup.py --resume "$CKPT"
else
  echo "No existing checkpoint -- starting fresh"
  python train_backup.py \
    --cfg models/detect/gelan-s-hyena-hybrid-noncausal-concat-hyenandop.yaml \
    --data ../../data/coco/coco_small.yaml \
    --hyp ../../data/hyps/hyp.scratch-high.yaml \
    --epochs 100 --batch-size 32 --imgsz 640 \
    --device 0 --workers 8 --seed 1 \
    --name gelan-s-hyena-hybrid-concat-hyenandop-100ep-cocosmall-seed1 \
    --project train
fi
