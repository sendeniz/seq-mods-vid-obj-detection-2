#!/bin/bash
#SBATCH --job-name=g300-hyenandop-mambarecipe-amp-b64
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

# Same model as train_gelants_hyenandop_seq_2dfilter_hybrid_concat_300ep_cocofull.sbatch
# (the "swap the operator" comparison: our own HyenaBlock replaced by HyenaNDBlock, a thin
# wrapper around Zimerman & Wolf's REFERENCE HyenaOperator2d used as-is, with the corrected
# class defaults directional_mode='seq' hyena2d_filter=True -- matches their own README's
# real example commands, not the bare code/argparse defaults; see that script's own header
# for the full bug writeup and the 5,962,917-param verification), but trained on Mamba-
# YOLO's recipe instead of the official YOLOv9 recipe -- same purpose as
# train_gelants_hyena_hybrid_concat_mambarecipe_300ep_cocofull_amp_b64.sbatch (our own
# operator's mambarecipe run), just with Zimerman & Wolf's operator substituted in, for a
# like-for-like comparison at matched recipe. Own run name/dir (...-mambarecipe-300ep-...)
# so this never touches or resumes the existing regime-A
# (...-seq-2dfilter-hybrid-concat-300ep-cocofull) checkpoint; starts fresh.
#
# RECIPE: identical to the other mambarecipe scripts in this repo -- hyp.scratch-mambamatch.yaml
# (reverse-engineered from Mamba-YOLO's own repo, see
# train_gelants_hyena_hybrid_concat_mambarecipe_300ep_cocofull_amp_b64.sbatch's header for the
# full derivation), --close-mosaic 10, --epochs 300, --batch-size 64, --amp. Same batch-64/AMP
# convention as this project's other mambarecipe runs, for a like-for-like comparison against
# both the regime-A hyenandop run and our own operator's mambarecipe run at the same epoch count.
CKPT=train/gelan-ts-hyenandop-seq-2dfilter-hybrid-concat-mambarecipe-300ep-cocofull-amp-b64/weights/last.pt
if [ -f "$CKPT" ]; then
  echo "Found existing checkpoint at $CKPT -- resuming"
  python train_backup.py --resume "$CKPT"
else
  echo "No existing checkpoint -- starting fresh"
  python train_backup.py \
    --cfg models/detect/gelan-ts-hyenandop-hybrid-concat.yaml \
    --data ../../data/coco/coco.yaml \
    --hyp ../../data/hyps/hyp.scratch-mambamatch.yaml \
    --epochs 300 --batch-size 64 --imgsz 640 \
    --min-items 0 --close-mosaic 10 \
    --device 0 --workers 8 \
    --name gelan-ts-hyenandop-seq-2dfilter-hybrid-concat-mambarecipe-300ep-cocofull-amp-b64 \
    --project train --exist-ok \
    --amp
fi
