#!/bin/bash
#SBATCH --job-name=eval-resample-modes
#SBATCH --account=aglandgraf
#SBATCH --partition=scavenger
#SBATCH --qos=standard
#SBATCH --exclude=g013,g014,g015,g016
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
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

# Tests how our Hyena hybrid (finished, epoch 299, standard-recipe run) behaves under different ways of building
# the kernel's positional grid when the feature map is not the build size (every standard validation batch):
#   rect_bilinear  current behaviour (stored grid bilinearly resized, per-axis normalised coordinates)
#   rect_analytic  features recomputed on the actual grid, one isotropic coordinate pitch 1/(max(H,W)-1)
#   square         all images letterboxed to 640x640 -> build size everywhere, no resampling (reference)
# The build-size path is bit-identical in all modes (unit-tested), so training and the trained weights are not
# affected; only off-build-size evaluation changes. Sanity check: rect_bilinear should reproduce that run's final
# results.csv row (mAP@.5:.95 0.4162) to ~0.001. fp32 (half precision hits a cuFFT power-of-two limit).
# Runs on any idle GPU node except g016 (busy) and the small 2080 Ti nodes.
OUT=eval_resample_modes_results.txt
python scripts/eval_resample_modes.py train/gelan-ts-hyena-hybrid-concat-300ep-cocofull/weights/last.pt \
    ../../data/coco/coco.yaml --device 0 --batch 32 --workers 4 2>&1 | tee /dev/stderr | grep -E "RESULT|resample mode" >> $OUT
echo "--- results"
cat $OUT
