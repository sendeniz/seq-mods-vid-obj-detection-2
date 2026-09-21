#!/bin/bash
#SBATCH --job-name=gelants-hyenandop-seq-2dfilter-hybrid-concat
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

# Full COCO, 300 epochs. Same architecture and widths as the companion
# gelan-ts-hyena-hybrid-concat run (dual-path CNN+Hyena at every backbone and
# neck site, gelan-ts's Mamba-YOLO-T-matched widths, unstacked). ONLY change:
# our own HyenaBlock is replaced by HyenaNDBlock -- a thin wrapper around the
# REFERENCE HyenaOperator2d (models/hyenand/.../timm/models/layers/hyena2d.py),
# used as-is, wrapped exactly the way their own reference Block class deploys
# it (prenorm -> operator -> residual, then prenorm -> MLP -> residual, using
# their own timm Mlp class).
#
# SUPERSEDES train_gelants_hyenandop_hybrid_concat_300ep_cocofull.sbatch
# (job 26482444, killed after ~20h/74 epochs). That run used
# directional_mode='standard' and hyena2d_filter=False -- these are
# HyenaOperator2d's bare argparse/class defaults, but NOT the reference
# authors' own documented usage: their README's real example commands both
# explicitly pass --directional_mode seq --hyena2d_filter. Two concrete
# effects of the bug, both verified empirically (not just read from code):
#   - hyena2d_filter=False builds TWO separate per-axis FFNs combined via an
#     explicit outer product -- confirmed via direct SVD on real generated
#     kernels to be exactly rank-1 per channel (fully separable). True builds
#     ONE joint FFN over both axes -- confirmed rank 2-3 (genuinely
#     non-separable), matching the reference's own intended design.
#   - directional_mode='standard' fires no directional branch at all;
#     'seq' flips the input between the two directions of the gated
#     recurrence loop (at order=2 this is one flip-unflip, equivalent to
#     convolving with a mirrored kernel for that single pass).
# This script fixes both by using HyenaNDBlock's corrected class defaults
# (directional_mode='seq', hyena2d_filter=True) -- no yaml change needed,
# same models/detect/gelan-ts-hyenandop-hybrid-concat.yaml as before, since
# the fix lives in HyenaNDBlock's Python-level defaults, not the yaml.
#
# Params: 5,962,917 (vs the old, wrongly-initialized run's 6,063,781 -- fewer
# params now because hyena2d_filter=True's single joint FFN is smaller than
# the old mode's two separate full FFNs, despite being higher-rank/richer).
# Still within ~2.8% of Mamba-YOLO-T's real 6,131,704 and our own HyenaBlock's
# 6,031,381 at these same widths -- genuinely comparable capacity.
#
# Verified before submitting: real model build, a full forward + backward
# pass at 640x640 (this operator is pure PyTorch, no CUDA dependency, so this
# was fully verified end-to-end, not just construction-checked), zero dead/
# frozen parameters other than model.22.dfl.conv.weight (the standard frozen
# DFL conv present in every DDetect config in this repo), 0 missing from
# smart_optimizer's parameter groups. Training settings pulled directly from
# an already-completed gelan-ts family run's own opt.yaml
# (train/gelan-ts-baseline-300ep-cocofull), not guessed.
CKPT=train/gelan-ts-hyenandop-seq-2dfilter-hybrid-concat-300ep-cocofull/weights/last.pt
if [ -f "$CKPT" ]; then
  echo "Found existing checkpoint at $CKPT -- resuming"
  python train_backup.py --resume "$CKPT"
else
  echo "No existing checkpoint -- starting fresh"
  python train_backup.py \
    --cfg models/detect/gelan-ts-hyenandop-hybrid-concat.yaml \
    --data ../../data/coco/coco.yaml \
    --hyp ../../data/hyps/hyp.scratch-high.yaml \
    --epochs 300 --batch-size 32 --imgsz 640 \
    --device 0 --workers 8 \
    --name gelan-ts-hyenandop-seq-2dfilter-hybrid-concat-300ep-cocofull \
    --project train
fi
