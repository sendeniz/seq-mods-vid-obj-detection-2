#!/bin/bash
#SBATCH --job-name=hyena-filtercap-seed1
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

# Filter-MLP capacity screen, seed 1. Base is the anchor
# (gelan-s-hyena-structinit-noncausal, 0.35491 2-seed avg, 8,058,136 params).
# ONLY the implicit-filter MLP changes: filter_order 16 -> 64, kernel_layers 1 -> 2,
# on all 8 Hyena blocks. 8,291,352 params (+2.9%) -- nearly params-matched, so a
# positive result is not confounded by raw capacity.
#
# WHY THIS AXIS. A module-level comparison against the vendored references found that
# the filter-generating MLP is the knob they actually scale, and that we sit BELOW the
# reference default on its depth:
#   HyenaND HyenaFilter2d (hyena2d.py:204-262): order=16 (MLP width), num_inner_mlps=2
#     -> Linear(emb,order) -> act -> [Linear(order,order) -> act] x2 -> Linear(order,d_model)
#   Ours Hyena2DFilter (hyena_model.py:415-430): filter_order=16, kernel_layers=1
#     -> Linear(emb,fo) -> act -> [Linear(fo,fo) -> act] x1 -> Linear(fo,d_model)
# Same form, one fewer hidden layer. This config sets kernel_layers=2 (matching
# HyenaND's default) and filter_order=64, matching HyenaND's ACTUAL run default (main.py:199,
# --hyena_filter_order default=64) -- the class default of order=16 in HyenaFilter2d is
# NOT what they run. We sit 4x below it.
#
# WHY NOT gate_order. gate_order is the RECURRENCE depth, which the references hold
# fixed at 2. We pushed it and it degraded: gate_order=4 finished 0.34071 / 0.34894
# (avg 0.34483) vs the anchor's 0.35491 -- -1.01pt, both seeds below. Falsified.
#
# WHY THIS IS UNTESTED. Both filter-MLP knobs were tried exactly once before, and BOTH
# runs were causal-era (causal_kernel=True, the quadrant-blind crop fixed since):
#   gelan-s-hyena-full-simple-concat-gate-fusegate-forder32  filter_order=32 causal=True
#   gelan-s-hyena-full-simple-concat-gate-fusegate-klayers2  kernel_layers=2 causal=True
# Neither is valid evidence. This is the first test of the axis on a working kernel.
#
# DELIBERATELY A SCREEN, NOT AN ABLATION. kernel_layers=1->2 alone adds only ~272 params
# per filter (~4K model-wide) -- almost certainly under-powered to detect alone. Both
# knobs move together here to give the hypothesis maximum power. If this is flat, the
# filter-MLP axis is dead and we stop chasing capacity there. If it moves, decompose
# which knob mattered as the follow-up.
#
# causal_kernel=False on all 8 blocks (inherited from the anchor, verified).
# Compare against anchor 0.35491, same coco_small + 100ep + batch 32 protocol.
CKPT=train/gelan-s-hyena-filtercap-100ep-cocosmall-seed1/weights/last.pt
if [ -f "$CKPT" ]; then
  echo "Found existing checkpoint at $CKPT -- resuming"
  python train_backup.py --resume "$CKPT"
else
  echo "No existing checkpoint -- starting fresh"
  python train_backup.py \
    --cfg models/detect/gelan-s-hyena-structinit-noncausal-filtercap.yaml \
    --data ../../data/coco/coco_small.yaml \
    --hyp ../../data/hyps/hyp.scratch-high.yaml \
    --epochs 100 --batch-size 32 --imgsz 640 \
    --device 0 --workers 8 --seed 1 \
    --name gelan-s-hyena-filtercap-100ep-cocosmall-seed1 \
    --project train
fi
