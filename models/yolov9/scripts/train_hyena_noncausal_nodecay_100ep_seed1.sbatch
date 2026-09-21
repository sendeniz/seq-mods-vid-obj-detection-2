#!/bin/bash
#SBATCH --job-name=hyena-noncausal-nodecay-seed1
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

# Non-causal structinit with decay_type='none': the exponential decay window is removed
# entirely, so every kernel has full (uniform) support over its offset range instead of
# being attenuated away from the self tap.
#
# Motivation, from a diagnostic on the trained non-causal checkpoints: log_decay is a
# trainable parameter that effectively does NOT train. Mean |delta log_decay| after 100
# epochs is 0.013-0.017 against an init range spanning 2.01 in log space -- under 1% of
# the range width, with only ~4% of channels moving more than 0.1. So the decay envelope
# is in practice a FIXED hyperparameter set by its init, not something the model learns.
# (This also refuted the area-preserving prediction that centring would push rates ~2x
# higher: rates did not drift up, they did not drift at all.)
#
# Since reach is set rather than learned, it should be tested by setting it. This is the
# decisive end of that test -- maximally global kernels. If it changes nothing, reach is
# not the bottleneck for this architecture, which closes out gate_order=3, the H x 2
# wider kernel, and a local-init sweep without spending compute on any of them.
#
# Params 8,056,088 (-2,048 vs the non-causal baseline -- exactly the removed log_decay
# tensors). 2 seeds because the non-causal runs showed ~0.0076 seed spread, nearly 3x the
# causal model's 0.0027, so a single seed would not be interpretable.
#
# Compare against: non-causal 0.35112 / 0.35870 (avg 0.35491), causal structinit 0.3522.
CKPT=train/gelan-s-hyena-noncausal-nodecay-100ep-cocosmall-seed1/weights/last.pt
if [ -f "$CKPT" ]; then
  echo "Found existing checkpoint at $CKPT -- resuming"
  python train_backup.py --resume "$CKPT"
else
  echo "No existing checkpoint -- starting fresh"
  python train_backup.py \
    --cfg models/detect/gelan-s-hyena-structinit-noncausal-nodecay.yaml \
    --data ../../data/coco/coco_small.yaml \
    --hyp ../../data/hyps/hyp.scratch-high.yaml \
    --epochs 100 --batch-size 32 --imgsz 640 \
    --device 0 --workers 8 --seed 1 \
    --name gelan-s-hyena-noncausal-nodecay-100ep-cocosmall-seed1 \
    --project train
fi
