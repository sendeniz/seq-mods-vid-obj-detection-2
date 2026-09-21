#!/bin/bash
#SBATCH --job-name=gelan-ts-stemp2p3wide-mambamatch-300ep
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

# gelan-ts-stemp2p3wide (5.78M params, stem+P2+P3 widened to gelan-s widths,
# P4 kept at Mamba-YOLO-T's narrow 128 -- a different capacity allocation
# than stemp2wide, which widened P4 instead of P3) + the same
# Mamba-YOLO-matched augmentation config that produced the current best
# result (stemp2wide-mambamatch: 43.30 AP). Same momentum/warmup_bias_lr as
# every other run so far (0.937/0.1, NOT yet matched to Mamba-YOLO's actual
# runtime values of 0.9/0.0) -- deliberately isolated to test architecture
# alone against the existing best, one variable at a time.
CKPT=train/gelan-ts-stemp2p3wide-mambamatch-300ep-cocofull/weights/last.pt
if [ -f "$CKPT" ]; then
  echo "Found existing checkpoint at $CKPT -- resuming"
  python train_backup.py --resume "$CKPT"
else
  echo "No existing checkpoint -- starting fresh"
  python train_backup.py \
    --cfg models/detect/gelan-ts-stemp2p3wide.yaml \
    --data ../../data/coco/coco.yaml \
    --hyp ../../data/hyps/hyp.scratch-high-mambamatch.yaml \
    --epochs 300 --batch-size 32 --imgsz 640 \
    --device 0 --workers 8 --close-mosaic 10 \
    --name gelan-ts-stemp2p3wide-mambamatch-300ep-cocofull \
    --project train
fi
