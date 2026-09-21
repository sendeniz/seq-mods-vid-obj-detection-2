#!/bin/bash
#SBATCH --job-name=hyena-hybrid-concat-hyenadepth3-seed1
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
# the backbone's P4 site's Hyena branch (cv_hyena inside HyenaRepNCSPELAN4) is
# now 3 independent HyenaBlock instances chained via nn.Sequential (new
# hyena_depth=3 constructor arg on HyenaRepNCSPELAN4, default 1, every other
# config using this class is byte-identical to before). The CNN cascade
# (cv1-cv4) at that same site stays a SINGLE instance, untouched.
#
# Supersedes gelan-s-hyena-hybrid-noncausal-concat-stack1131.yaml /
# train_hyena_hybrid_concat_stack1131_100ep*.sbatch (do not submit those) --
# that version bumped the yaml's own repeat count n=1->3 at the P4 site, which
# repeats the ENTIRE HyenaRepNCSPELAN4 module (CNN cascade included, 3x cv1-cv4
# too), conflating "more Hyena depth" with "more CNN depth" in one experiment.
# This version isolates Hyena depth as the only variable: CNN cascade stays a
# single instance, only cv_hyena gets deeper.
#
# Motivation: P4-stacking was validated on the CNN-free single-path backbone
# (0.35491 -> 0.36282, +0.79pt), where "stacking" only ever meant more Hyena
# blocks (there's no CNN cascade there to conflate with). This is the first
# test of Hyena depth specifically -- not combined-block depth -- on the
# dual-path hybrid, which is currently the best config on record.
#
# Params: 8,999,100 (vs 8,703,164 for the unstacked hybrid, +295,936, +3.4% --
# vs +1,550,716, +17.8% for the withdrawn whole-block-tripled version). Not
# params-matched to anything -- exploratory signal first, same protocol as
# every other capacity test in this series.
#
# Verified before submitting: real model build, one forward + backward pass,
# zero dead/frozen parameters other than model.22.dfl.conv.weight (the
# standard frozen DFL conv present in every DDetect config in this repo).
# Confirmed cv_hyena is a 3-deep nn.Sequential of independent (distinct-weight)
# HyenaBlocks and cv1 remains a single Conv, not repeated.
CKPT=train/gelan-s-hyena-hybrid-concat-hyenadepth3-100ep-cocosmall-seed1/weights/last.pt
if [ -f "$CKPT" ]; then
  echo "Found existing checkpoint at $CKPT -- resuming"
  python train_backup.py --resume "$CKPT"
else
  echo "No existing checkpoint -- starting fresh"
  python train_backup.py \
    --cfg models/detect/gelan-s-hyena-hybrid-noncausal-concat-hyenadepth3.yaml \
    --data ../../data/coco/coco_small.yaml \
    --hyp ../../data/hyps/hyp.scratch-high.yaml \
    --epochs 100 --batch-size 32 --imgsz 640 \
    --device 0 --workers 8 --seed 1 \
    --name gelan-s-hyena-hybrid-concat-hyenadepth3-100ep-cocosmall-seed1 \
    --project train
fi
