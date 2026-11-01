#!/bin/bash
#SBATCH --job-name=g300-cnnbranch-p3x2-p2x3-mambarecipe-amp-b64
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

# Same model as train_gelants_cnnbranch_hybrid_concat_mambarecipe_300ep_cocofull_amp_b64.sbatch
# (the dual-path CNN+CNN confound control for our Hyena hybrid -- same topology, same fuse
# gate/concat aggregation at every backbone/neck site, but the branch HyenaBlock occupies is
# replaced by a plain RepNCSP conv branch instead, see hyena_model.py:1120), EXCEPT the model
# config is gelan-ts-cnnbranch-hybrid-concat-p3x2-p2x3.yaml: BOTH the P3 backbone stage
# (CNNRepNCSPELAN4, 2x) AND the P2 backbone stage (CNNELAN1, 3x) are stacked, found via a
# param-count search across all single-stage and combined options (P2x3 alone, P3x2 alone,
# P4x2, P5x2 all checked -- P4x2/P5x2 overshoot the 6,131,704 target, P3x2 alone landed
# closest among single-stage options at 125,593 below target, this combined variant closes
# that gap further). Own run name/dir (...-p3x2-p2x3-mambarecipe-...) so this never touches
# any other run's checkpoint; starts fresh.
#
# Params: 6,036,809 (verified via real model instantiation) -- within the same ~1.6% tolerance
# band as the other three matched comparisons in this series:
#   CNN-only, single-path (P5x2):              6,048,816
#   CNN-branch, dual-path (P3x2+P2x3, this):   6,036,809
#   Ours (HyenaBlock):                         6,031,381
#   Zimerman & Wolf swap (HyenaNDBlock, P3x2): 6,058,367
#
# RECIPE: identical to the other mambarecipe scripts in this repo --
# hyp.scratch-mambamatch.yaml, --close-mosaic 10, --epochs 300, --batch-size 64, --amp.
CKPT=train/gelan-ts-cnnbranch-hybrid-concat-p3x2-p2x3-mambarecipe-300ep-cocofull-amp-b64/weights/last.pt
if [ -f "$CKPT" ]; then
  echo "Found existing checkpoint at $CKPT -- resuming"
  python train_backup.py --resume "$CKPT"
else
  echo "No existing checkpoint -- starting fresh"
  python train_backup.py \
    --cfg models/detect/gelan-ts-cnnbranch-hybrid-concat-p3x2-p2x3.yaml \
    --data ../../data/coco/coco.yaml \
    --hyp ../../data/hyps/hyp.scratch-mambamatch.yaml \
    --epochs 300 --batch-size 64 --imgsz 640 \
    --min-items 0 --close-mosaic 10 \
    --device 0 --workers 8 \
    --name gelan-ts-cnnbranch-hybrid-concat-p3x2-p2x3-mambarecipe-300ep-cocofull-amp-b64 \
    --project train --exist-ok \
    --amp
fi
