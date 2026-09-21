#!/bin/bash
#SBATCH --job-name=eval-rect-vs-square
#SBATCH --account=aglandgraf
#SBATCH --partition=scavenger
#SBATCH --qos=standard
#SBATCH --exclude=g013,g014,g015
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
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

# Tests whether the reference HyenaND wrapper's resize-to-square path (HyenaNDBlock.forward,
# taken whenever the feature map is not exactly img_size x img_size) hurts at validation time.
# Training is always 640x640 mosaic, so that path never fires there; validation batches are
# letterboxed rectangles (rect=True), so it always fires. Each checkpoint is evaluated on the full
# COCO val set twice: rect (what training-time validation reports) and square 640x640.
# Expected sanity check: the 'rect' number for each run should be close to that run's latest
# results.csv row (last.pt is a live snapshot, so a small epoch offset is normal).
# Prediction if the resize theory holds: HyenaND gains clearly under 'square'; CNN baseline and
# our own HyenaBlock (which builds its kernel at the actual H x W) barely move.
OUT=eval_rect_vs_square_fp32_results.txt
for run in gelan-ts-hyenandop-seq-2dfilter-hybrid-concat-300ep-cocofull \
           gelan-ts-baseline-300ep-cocofull \
           gelan-ts-hyena-hybrid-concat-300ep-cocofull; do
  echo "=== $run"
  python scripts/eval_rect_vs_square.py train/$run/weights/last.pt ../../data/coco/coco.yaml \
      --device 0 --batch 32 --workers 4 2>&1 | tee /dev/stderr | grep RESULT >> $OUT \
      || echo "FAILED: $run"
done
echo "--- results"
cat $OUT
