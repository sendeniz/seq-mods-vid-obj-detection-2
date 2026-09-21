#!/bin/bash
#SBATCH --job-name=gelan-ts-hyena-p3-80-mambamatch-300ep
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

# gelan-ts-hyena-stemp2wide-p3-80 (5,790,380 params -- stem=32/P2=64/P3=80/
# P4=128/P5=256): the params-matched Hyena counterpart to the CNN comparison
# point (gelan-ts-stemp2p3wide, 5,781,088 params -- within 0.16% of each
# other, no meaningful capacity advantage either direction). Same validated
# augmentation protocol (hyp.scratch-high-mambamatch.yaml + close-mosaic 10)
# and same 300-epoch full-COCO schedule as the CNN run, for a genuinely
# matched-capacity Hyena-vs-CNN comparison.
CKPT=train/gelan-ts-hyena-p3-80-mambamatch-300ep-cocofull/weights/last.pt
if [ -f "$CKPT" ]; then
  echo "Found existing checkpoint at $CKPT -- resuming"
  python train_backup.py --resume "$CKPT"
else
  echo "No existing checkpoint -- starting fresh"
  python train_backup.py \
    --cfg models/detect/gelan-ts-hyena-stemp2wide-p3-80.yaml \
    --data ../../data/coco/coco.yaml \
    --hyp ../../data/hyps/hyp.scratch-high-mambamatch.yaml \
    --epochs 300 --batch-size 32 --imgsz 640 \
    --device 0 --workers 8 --close-mosaic 10 \
    --name gelan-ts-hyena-p3-80-mambamatch-300ep-cocofull \
    --project train
fi
