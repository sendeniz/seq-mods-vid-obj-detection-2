#!/bin/bash
#SBATCH --job-name=gelan-ts-stemp2wide-300ep-full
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

# gelan-ts with stem AND P2 both widened to match gelan-s exactly (stem
# 16->32, P2 32->64), everything else (P3/P4/P5, depth) unchanged from
# gelan-ts.yaml. 5,737,488 params vs gelan-ts's 5,681,472 -- a step further
# than gelan-ts-stemwide.yaml (stem only). Same full-COCO, 300-epoch
# protocol as the other gelan-ts variants for direct comparability.
#
# --requeue + self-resume: see train_gelan_ts_baseline_300ep_cocofull.sbatch
# for the full explanation.
CKPT=train/gelan-ts-stemp2wide-300ep-cocofull/weights/last.pt
if [ -f "$CKPT" ]; then
  echo "Found existing checkpoint at $CKPT -- resuming"
  python train_backup.py --resume "$CKPT"
else
  echo "No existing checkpoint -- starting fresh"
  python train_backup.py \
    --cfg models/detect/gelan-ts-stemp2wide.yaml \
    --data ../../data/coco/coco.yaml \
    --hyp ../../data/hyps/hyp.scratch-high.yaml \
    --epochs 300 --batch-size 32 --imgsz 640 \
    --device 0 --workers 8 \
    --name gelan-ts-stemp2wide-300ep-cocofull \
    --project train
fi
