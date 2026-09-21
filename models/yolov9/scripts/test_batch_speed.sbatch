#!/bin/bash
#SBATCH --job-name=test-batch-speed
#SBATCH --account=aglandgraf
#SBATCH --partition=scavenger
#SBATCH --qos=standard
#SBATCH --nodelist=g016
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=20G
#SBATCH --time=01:00:00
#SBATCH --output=slurm-%x-%j.out
#SBATCH --error=slurm-%x-%j.err

set -eo pipefail

set +eu
source ~/.bashrc
conda activate seq-obj
set -eu

echo "conda env active: $CONDA_DEFAULT_ENV"

cd /home/denis93/seq-mods-vid-obj-detection/models/yolov9

# BATCH-SIZE SPEED TEST for our Hyena hybrid (gelan-ts-hyena-hybrid-concat) on one H100: does a larger per-step batch
# raise throughput? Synthetic data (one fixed random batch kept on the GPU, no dataloader, no augmentation), so the
# result is pure model speed: with real data the dataloader or the main Python thread may cap it lower.
# Batches 32 (what the runs use), 64, 96, then 32 again as a run-to-run noise check. Two precisions each:
#   fp32            what the fp32 runs use
#   amp_unpatched   the real AMP path (the float32 FFT/kernel wrappers are now inside hyena_model.py)
# 200 steps per run, the first 30 excluded from the timing. Read it_per_s and peak_mem_GB. To compare batches use
# IMAGES per second = it_per_s x batch, not it_per_s. A run that runs out of memory is recorded as a CRASH and the
# next one continues (fp32 at batch 96 may not fit). Runs alongside the 500-epoch job on g016's other GPUs, so expect
# some noise from shared host CPU and memory; the repeated batch-32 run shows how much.
OUT=batch_speed_results.txt
echo "=== $(date) on $(hostname)" | tee -a $OUT
nvidia-smi -L | head -1 | tee -a $OUT
for B in 32 64 96 32; do
  echo "--- BATCH $B (synthetic)" | tee -a $OUT
  python -u scripts/test_amp_fft_nan.py --synthetic --device 0 --batch $B --steps 200 --warmup 30 \
      --modes fp32,amp_unpatched 2>&1 | tee /dev/stderr | grep -E "^--- mode|RESULT" >> $OUT
done
echo "--- results"
cat $OUT
