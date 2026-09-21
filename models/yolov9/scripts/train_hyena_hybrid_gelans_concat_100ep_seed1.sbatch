#!/bin/bash
#SBATCH --job-name=hyena-hybrid-concat-seed1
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

# Backbone hybrid, seed 1, hyena_residual='concat'.
#
# Change under test: the backbone's four bare HyenaBlocks are replaced by their ELAN
# analogues at STOCK gelan-s widths, position-for-position -- HyenaELAN1 at P2 (the
# analogue of stock ELAN1) and HyenaRepNCSPELAN4 at P3/P4/P5 (the analogue of stock
# RepNCSPELAN4). Hyena stays present at every stage it already occupied, so this is
# "restore the CNN branch alongside Hyena", not "swap Hyena out". Backbone spatial-conv
# params go 782,176 -> 2,124,128, essentially matching the CNN baseline's 2,111,328.
#
# Motivation: the structural audit found our backbone had deleted 82% of stock gelan-s's
# spatial convs (49 -> 9), while Mamba-YOLO AUGMENTS convs with its SSM rather than
# substituting. The no-decay result (-0.00476) independently showed the architecture
# wants kernels more local, not more global.
#
# hyena_residual isolates the merge convention, the one place ELAN and Mamba genuinely
# disagree. ELAN is concat-then-mix (no additive residual anywhere: cv4's 1x1 does all
# the mixing); VSSBlock/XSSBlock are purely additive (input + drop_path(op(norm(X1)))).
#   'concat' -> Hyena gets its own stream, cv4 widens to absorb it (8,703,164 params)
#   'add'    -> Hyena REPLACES the stream it read, concat keeps stock width (8,484,816)
# Replacement rather than y[i]+h is what makes 'add' the additive residual: HyenaBlock
# already ends in y = y + residual, so its output IS input + op(norm(input)). Summing
# again would double the identity path.
#
# causal_kernel=False on all 8 blocks (verified) -- the centred-crop fix, matching the
# anchor. Compare against pure-Hyena non-causal 0.35491 (2-seed avg, 8,058,136 params)
# and CNN gelan-s 0.34954, same coco_small + 100ep + batch 32 protocol.
#
# NOTE: the hybrid is +5.3% (add) / +8.0% (concat) params over the anchor -- restoring
# conv branches costs params by construction. This round asks whether the direction
# helps at all; a params-matched confirmation follows only if it wins.
CKPT=train/gelan-s-hyena-hybrid-noncausal-concat-100ep-cocosmall-seed1/weights/last.pt
if [ -f "$CKPT" ]; then
  echo "Found existing checkpoint at $CKPT -- resuming"
  python train_backup.py --resume "$CKPT"
else
  echo "No existing checkpoint -- starting fresh"
  python train_backup.py \
    --cfg models/detect/gelan-s-hyena-hybrid-noncausal-concat.yaml \
    --data ../../data/coco/coco_small.yaml \
    --hyp ../../data/hyps/hyp.scratch-high.yaml \
    --epochs 100 --batch-size 32 --imgsz 640 \
    --device 0 --workers 8 --seed 1 \
    --name gelan-s-hyena-hybrid-noncausal-concat-100ep-cocosmall-seed1 \
    --project train
fi
