#!/bin/bash
#SBATCH --job-name=g500-hyena-hybrid-mambarecipe-amp-b64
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

# Same model + same Mamba-YOLO-matched recipe (hyp.scratch-mambamatch.yaml) as
# train_gelants_hyena_hybrid_concat_mambarecipe_300ep_cocofull_amp_b64.sbatch, just run
# for 500 epochs instead of 300 -- the 300ep mambarecipe run outperformed the older
# 500ep official-recipe run, so this tests whether the mambarecipe direction also holds
# up (or improves further) at the full 500-epoch budget. Own run name/dir
# (...-mambarecipe-500ep-...) so this never touches or resumes either the plain
# -500ep-cocofull-amp-b64 checkpoint or the -mambarecipe-300ep- one; starts fresh.
#
# See the 300ep sbatch's own header comment for the full recipe derivation (reverse-
# engineered from Mamba-YOLO's mbyolo_train.py argparse defaults + untouched
# ultralytics/cfg/default.yaml); only --epochs changes here (300 -> 500).
#
# 72h wall-clock limit: the 300ep run fit ~301 epochs in 72h at batch 64, so 500 epochs
# will very likely need multiple resubmits -- this script resumes from weights/last.pt
# automatically on each resubmit, same pattern as the 300ep script.
CKPT=train/gelan-ts-hyena-hybrid-concat-mambarecipe-500ep-cocofull-amp-b64/weights/last.pt
if [ -f "$CKPT" ]; then
  echo "Found existing checkpoint at $CKPT -- resuming"
  python train_backup.py --resume "$CKPT"
else
  echo "No existing checkpoint -- starting fresh"
  python train_backup.py \
    --cfg models/detect/gelan-ts-hyena-hybrid-concat.yaml \
    --data ../../data/coco/coco.yaml \
    --hyp ../../data/hyps/hyp.scratch-mambamatch.yaml \
    --epochs 500 --batch-size 64 --imgsz 640 \
    --min-items 0 --close-mosaic 10 \
    --device 0 --workers 8 \
    --name gelan-ts-hyena-hybrid-concat-mambarecipe-500ep-cocofull-amp-b64 \
    --project train --exist-ok \
    --amp
fi
