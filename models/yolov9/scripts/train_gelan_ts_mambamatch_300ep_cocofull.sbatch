#!/bin/bash
#SBATCH --job-name=gelan-ts-mambamatch-300ep-full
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

# gelan-ts (same 5.68M-param CNN baseline as gelan-ts-baseline-300ep-cocofull)
# retrained with augmentation matched to Mamba-YOLO's own defaults: scale
# 0.9->0.5, mixup 0.15->0.0, copy_paste 0.3->0.0 (hyp.scratch-high-mambamatch
# .yaml), plus --close-mosaic 10 (mosaic disabled for the final 10 epochs,
# matching their close_mosaic: 10 -- our codebase supports this flag but
# every prior run left it at the 0/off default). Everything else (arch, lr
# schedule, data, epochs) identical to the original gelan-ts run. Isolates
# whether augmentation-strength mismatch explains the ~4pt AP gap vs
# Mamba-YOLO-T (40.4 vs 44.5).
CKPT=train/gelan-ts-mambamatch-300ep-cocofull/weights/last.pt
if [ -f "$CKPT" ]; then
  echo "Found existing checkpoint at $CKPT -- resuming"
  python train_backup.py --resume "$CKPT"
else
  echo "No existing checkpoint -- starting fresh"
  python train_backup.py \
    --cfg models/detect/gelan-ts.yaml \
    --data ../../data/coco/coco.yaml \
    --hyp ../../data/hyps/hyp.scratch-high-mambamatch.yaml \
    --epochs 300 --batch-size 32 --imgsz 640 \
    --device 0 --workers 8 --close-mosaic 10 \
    --name gelan-ts-mambamatch-300ep-cocofull \
    --project train
fi
