#!/bin/bash
#SBATCH --job-name=test-amp-fft-nan
#SBATCH --account=aglandgraf
#SBATCH --partition=scavenger
#SBATCH --qos=standard
#SBATCH --nodelist=g016
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=20G
#SBATCH --time=02:00:00
#SBATCH --output=slurm-%x-%j.out
#SBATCH --error=slurm-%x-%j.err

set -eo pipefail

set +eu
source ~/.bashrc
conda activate seq-obj
set -eu

echo "conda env active: $CONDA_DEFAULT_ENV"

cd /home/denis93/seq-mods-vid-obj-detection/models/yolov9

# MIXED-PRECISION (fp16) NaN TEST for our Hyena hybrid (gelan-ts-hyena-hybrid-concat), 4 modes x 1200 steps each on
# real COCO (coco_small, official hyp.scratch-high augmentation), batch 32 (as in the 500-epoch runs) with the trainer's accumulation to a nominal
# 64. Compares fp32 (what the 500-epoch runs use) against fp16 autocast with the code unchanged, with only the FFT
# convolution forced to float32, and with FFT + kernel generator forced to float32. The wrappers live in the test
# script only; nothing in the repository is modified. Warmup is compressed to 200 steps so the full learning rate is
# reached early (harsher than real training). Reports per mode: non-finite losses, non-finite gradients, whether all
# parameters end finite, final loss, it/s and peak GPU memory. All four modes run in this one job on the same GPU, so
# the it/s numbers are comparable to each other, and, since this is g016's H100 at the real batch size, to the 500-epoch runs' speed.
# Pinned to g016 like the 500-epoch runs; it needs one GPU there for roughly an hour.
OUT=amp_fft_nan_results.txt
echo "=== $(date) on $(hostname)" | tee -a $OUT
nvidia-smi -L | head -2 | tee -a $OUT
python -u scripts/test_amp_fft_nan.py \
    --data ../../data/coco/coco_small.yaml --device 0 \
    --batch 32 --steps 1200 --warmup 200 --workers 8 2>&1 | tee /dev/stderr | grep -E "unit check|^--- mode|RESULT" >> $OUT

# Second pass, GPU speed only: one fixed random batch kept on the GPU (no dataloader, no augmentation), 300 steps per
# mode. Answers "how much faster is the model itself under fp16?" without the dataloader capping it. The losses of
# this pass are meaningless (same batch every step); read only it_per_s and peak_mem_GB.
echo "--- SYNTHETIC PASS (GPU speed only, losses meaningless)" | tee -a $OUT
python -u scripts/test_amp_fft_nan.py --synthetic --device 0 \
    --batch 32 --steps 300 --warmup 100 2>&1 | tee /dev/stderr | grep -E "^--- mode|RESULT" >> $OUT
echo "--- results"
cat $OUT
