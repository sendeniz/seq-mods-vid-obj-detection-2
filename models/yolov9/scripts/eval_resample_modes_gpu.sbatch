#!/bin/bash
#SBATCH --job-name=eval-resample-4modes
#SBATCH --account=aglandgraf
#SBATCH --partition=gpu
#SBATCH --qos=standard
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

# Tests how our Hyena hybrid (finished, epoch 299, standard-recipe run) behaves under four ways of building the kernel's
# positional grid when the feature map is not the build size (every standard validation batch):
#   rect_bilinear    current behaviour (stored grid bilinearly resized, per-axis normalised coordinates)
#   rect_analytic    features recomputed on the actual grid, one isotropic coordinate pitch 1/(max(H,W)-1)
#   rect_fixedpitch  features recomputed on the actual grid with the BUILD-size pitch 1/(img_size-1): every pixel offset keeps
#                    its trained kernel weight (the scheme of Wessels et al.'s continuous kernel; larger maps extend the grid)
#   square           all images letterboxed to 640x640 -> build size everywhere, no resampling (reference)
# The build-size path is bit-identical in all modes (unit-tested), so training and the trained weights are not affected; only
# off-build-size evaluation changes. Sanity check: rect_bilinear / rect_analytic / square should reproduce the earlier run of
# this script (0.4144 / 0.4147 / 0.4136 mAP@.5:.95). fp32 (half precision hits a cuFFT power-of-two limit), batch 32 as before
# (rect validation groups images into batches by aspect ratio, so the batch size must stay the same to be comparable).
# Runs on the open `gpu` partition (GTX 1080 Ti, 11 GB) so it needs neither g016 nor a busy A5000 node; if it ever runs out of
# GPU memory there, re-submit with: sbatch --partition=scavenger --exclude=g013,g014,g015,g016 <this file>
OUT=eval_resample_modes_results.txt
python scripts/eval_resample_modes.py train/gelan-ts-hyena-hybrid-concat-300ep-cocofull/weights/last.pt \
    ../../data/coco/coco.yaml --device 0 --batch 32 --workers 4 2>&1 | tee /dev/stderr | grep -E "RESULT|resample mode" >> $OUT
echo "--- results"
cat $OUT
