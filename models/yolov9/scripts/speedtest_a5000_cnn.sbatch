#!/bin/bash
#SBATCH --job-name=speedtest-a5000-cnn
#SBATCH --account=aglandgraf
#SBATCH --partition=scavenger
#SBATCH --qos=standard
#SBATCH --exclude=g013,g014,g015,g016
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

# SPEED/MEMORY TEST for the two plain-CNN 500-epoch runs on an A5000 node (24 GB): one epoch on coco_small
# (29,571 images = 1/4 of full COCO's 118,287) per configuration, official-recipe augmentation (hyp.scratch-high).
#   1) same-width CNN, batch 32    2) same-width CNN, batch 16    3) stacked-P5 CNN, batch 32 (the heavier of the two)
# For each: wall-clock seconds, peak GPU memory (sampled with nvidia-smi every 2 s), exit code (an OOM shows as non-zero).
# Full-COCO epoch time ~ 4 x the TRAINING epoch time shown by the progress bar in the log (the wall-clock number also
# includes start-up and the end-of-epoch validation). Compare with the plain CNN's measured ~11 min/epoch on the H100.
# Runs are written under models/yolov9/speedtest/ and W&B is off, so nothing else in the project is touched.
# --mem=20G (not 32G): the A5000 nodes have only ~21 GB of host memory left unallocated by other jobs, so a 32G request
# cannot start on any of them. If the job is killed for host memory, raise it once more memory is free.
export WANDB_MODE=offline
OUT=speedtest_a5000_results.txt
{
  echo "=== $(date) on $(hostname)"
  nvidia-smi -L | head -2
  echo "cpu: $(lscpu | grep 'Model name' | sed 's/Model name: *//') | visible cpus: $(nproc)"
} | tee -a $OUT

run_test () {   # $1=tag  $2=cfg  $3=batch
  echo "--- $1 (cfg $2, batch $3)" | tee -a $OUT
  nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -l 2 > /tmp/mem_$1_$$.log &
  MON=$!
  T0=$(date +%s)
  set +e
  python train_backup.py \
    --cfg models/detect/$2.yaml \
    --data ../../data/coco/coco_small.yaml \
    --hyp ../../data/hyps/hyp.scratch-high.yaml \
    --epochs 1 --batch-size $3 --imgsz 640 \
    --min-items 0 \
    --device 0 --workers 8 \
    --project speedtest --name $1 --exist-ok
  RC=$?
  set -e
  T1=$(date +%s)
  kill $MON 2>/dev/null || true
  PEAK=$(sort -n /tmp/mem_$1_$$.log 2>/dev/null | tail -1)
  echo "SPEED $1 batch=$3 wall_s=$((T1-T0)) peak_gpu_mem_MiB=${PEAK:-NA} exit_code=$RC" | tee -a $OUT
}

run_test cnn_b32   gelan-t-widthmatch-mambayolot 32
run_test cnn_b16   gelan-t-widthmatch-mambayolot 16
run_test stack_b32 gelan-ts-cnnstack-p5x2        32
echo "--- results"
cat $OUT
