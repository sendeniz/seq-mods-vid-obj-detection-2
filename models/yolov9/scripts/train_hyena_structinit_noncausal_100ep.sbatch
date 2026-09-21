#!/bin/bash
#SBATCH --job-name=hyena-structinit-noncausal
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

# Identical to gelan-s-hyena-full-simple-concat-gate-fusegate-structinit-100ep-cocosmall
# except causal_kernel=False on all 16 Hyena2DFilter instances: the FFT conv's crop is
# centred, so each kernel reaches in all four directions instead of only up/left.
#
# Background: the 2D FFT conv inherited 1D Hyena's autoregressive crop (y[..., :H, :W]),
# which in 2D means output (a,b) only reads inputs up-and-left of it -- verified with an
# impulse test (a centre impulse in a 9x9 map produced a response in exactly one
# quadrant, 25/81 cells). That constraint is required for language modeling and has no
# motivation for images. "bidirectional=True" did not compensate: there is no flip
# anywhere in hyena_model.py, so fwd/bwd were two filters pointing the SAME direction.
#
# Param count is byte-identical to the causal baseline (8,058,136) -- the FFT already
# computes every shift, this only changes which HxW window is kept. Coordinate grid uses
# linspace(-0.5, 0.5) so the per-pixel coordinate step is unchanged (verified: 0.1250
# both modes), keeping structinit's calibrated 0.4-3.0 decay range meaningful and making
# this a clean single-variable test of causality alone.
#
# Compare against the existing anchors: structinit 0.3522 (2-seed avg) / CNN baseline
# gelan-s 0.34954, same coco_small + 100ep protocol.
CKPT=train/gelan-s-hyena-structinit-noncausal-100ep-cocosmall/weights/last.pt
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
    --device 0 --workers 8 \
    --name gelan-s-hyena-structinit-noncausal-100ep-cocosmall \
    --project train
fi
