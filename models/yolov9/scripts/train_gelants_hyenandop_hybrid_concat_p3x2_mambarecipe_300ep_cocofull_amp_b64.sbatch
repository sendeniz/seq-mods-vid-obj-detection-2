#!/bin/bash
#SBATCH --job-name=g300-hyenandop-p3x2-mambarecipe-amp-b64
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

# Same model as train_gelants_hyenandop_seq_2dfilter_hybrid_concat_mambarecipe_300ep_cocofull_amp_b64.sbatch
# (Zimerman & Wolf's reference HyenaNDBlock, corrected directional_mode='seq'
# hyena2d_filter=True defaults, Mamba recipe), EXCEPT the model config is
# gelan-ts-hyenandop-hybrid-concat-p3x2.yaml: the P3 backbone stage
# (HyenaNDRepNCSPELAN4, 64-channel) repeated 2x instead of 1x, isolated to that
# one backbone occurrence only (neck's own 64-channel stage stays 1x). Tests
# extra depth at P3 specifically for the Zimerman & Wolf operator -- a stage
# (P3) and operator (theirs) combination neither of our own stacked variants
# (p2x3 = our op at P2, stack3 = our op at P4) has covered. See
# gelan-ts-hyenandop-hybrid-concat-p3x2.yaml's own header for the full
# isolation rationale.
#
# Params: 6,058,367 (verified via real model instantiation), vs the unstacked
# Zimerman swap's 5,962,917 (+95,450, ~+1.6%). Own run name/dir
# (...-p3x2-mambarecipe-...) so this never touches any other run's checkpoint;
# starts fresh.
#
# RECIPE: identical to the other mambarecipe scripts in this repo --
# hyp.scratch-mambamatch.yaml, --close-mosaic 10, --epochs 300, --batch-size 64,
# --amp.
CKPT=train/gelan-ts-hyenandop-hybrid-concat-p3x2-mambarecipe-300ep-cocofull-amp-b64/weights/last.pt
if [ -f "$CKPT" ]; then
  echo "Found existing checkpoint at $CKPT -- resuming"
  python train_backup.py --resume "$CKPT"
else
  echo "No existing checkpoint -- starting fresh"
  python train_backup.py \
    --cfg models/detect/gelan-ts-hyenandop-hybrid-concat-p3x2.yaml \
    --data ../../data/coco/coco.yaml \
    --hyp ../../data/hyps/hyp.scratch-mambamatch.yaml \
    --epochs 300 --batch-size 64 --imgsz 640 \
    --min-items 0 --close-mosaic 10 \
    --device 0 --workers 8 \
    --name gelan-ts-hyenandop-hybrid-concat-p3x2-mambarecipe-300ep-cocofull-amp-b64 \
    --project train --exist-ok \
    --amp
fi
