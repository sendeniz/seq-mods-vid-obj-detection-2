#!/bin/bash
#SBATCH --job-name=hyena-gateorder4-seed1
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

# gate_order=4 retest, seed 1, non-causal (identical base to the anchor,
# gelan-s-hyena-structinit-noncausal, 0.35491 2-seed avg, 8,058,136 params).
#
# Motivation: two prior "more Hyena capacity didn't help" results (kernel_order sweep,
# dual_hyena stacking) were BOTH verified to have run on causal_kernel=True (the
# quadrant-blind bug), so neither is valid evidence against retrying now. Separately,
# kernel_order itself is a distinct, real limitation independent of the causal bug --
# it chains fftconv2d passes with NO nonlinearity/norm between them (verified: no gate,
# no LayerNorm, just conv(conv(u,h0),h1)), which by convolution associativity collapses
# to one bigger composite LTI filter, not genuine added depth. gate_order does NOT share
# this flaw: between successive fftconv2d passes it inserts a real multiplicative gate
# (y_fwd * x_fwds[o], independently-projected, SiLU-activated -- GLU-style, genuinely
# nonlinear) plus an explicit LayerNorm (inter_gate_norm_fwd) for all but the last cycle
# -- verified present, structurally matching HyenaND's own "order" recurrence.
#
# gate_order=4 (n_gate_pairs=3) chosen over 3 (n_gate_pairs=2) as the first test since
# it's the bigger capacity jump -- if this shows nothing, gate_order=3 almost certainly
# won't either, so this is the more informative single experiment to run first.
#
# CAVEAT (kept in scope, not fixed here): the internal gate_order loop has NO per-cycle
# residual (verified: y_fwd = fftconv2d(...), a plain reassignment, not y_fwd +=) --
# only ONE residual wraps the whole multi-cycle pipeline, unlike how Transformer/S4/
# Mamba-YOLO add depth (separate residual-wrapped BLOCKS, each with its own skip). If
# this run shows no gain, the next hypothesis is that missing per-cycle residual, not
# that capacity scaling doesn't work -- a small, separately-scoped follow-up, not run here.
#
# Uncontrolled for params deliberately (exploratory signal before a matched-params
# confirmation, if this shows a positive trend): 8,840,984 params (+9.7% vs anchor).
# causal_kernel=False on all 8 blocks (verified), decay_type/inits identical to anchor.
CKPT=train/gelan-s-hyena-structinit-noncausal-gateorder4-100ep-cocosmall-seed1/weights/last.pt
if [ -f "$CKPT" ]; then
  echo "Found existing checkpoint at $CKPT -- resuming"
  python train_backup.py --resume "$CKPT"
else
  echo "No existing checkpoint -- starting fresh"
  python train_backup.py \
    --cfg models/detect/gelan-s-hyena-structinit-noncausal-gateorder4.yaml \
    --data ../../data/coco/coco_small.yaml \
    --hyp ../../data/hyps/hyp.scratch-high.yaml \
    --epochs 100 --batch-size 32 --imgsz 640 \
    --device 0 --workers 8 --seed 1 \
    --name gelan-s-hyena-structinit-noncausal-gateorder4-100ep-cocosmall-seed1 \
    --project train
fi
