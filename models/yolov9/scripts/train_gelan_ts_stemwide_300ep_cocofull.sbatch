#!/bin/bash
#SBATCH --job-name=gelan-ts-stemwide-300ep-full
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

# gelan-ts with stem widened 16->32 (matching gelan-s's own stem width),
# everything else identical to gelan-ts.yaml (5,686,544 params vs
# gelan-ts's 5,681,472 -- +5,072 params, the stem is cheap). Same full-COCO,
# 300-epoch protocol as the base gelan-ts run, for direct comparability at
# the actual evaluation scale.
#
# --requeue + self-resume: see train_gelan_ts_baseline_300ep_cocofull.sbatch
# for the full explanation -- scavenger's PreemptMode=REQUEUE lets SLURM
# auto-resubmit this exact script when preempted, and this checks for an
# existing checkpoint first so any re-run (automatic or manual) continues
# instead of restarting from scratch.
CKPT=train/gelan-ts-stemwide-300ep-cocofull/weights/last.pt
if [ -f "$CKPT" ]; then
  echo "Found existing checkpoint at $CKPT -- resuming"
  python train_backup.py --resume "$CKPT"
else
  echo "No existing checkpoint -- starting fresh"
  python train_backup.py \
    --cfg models/detect/gelan-ts-stemwide.yaml \
    --data ../../data/coco/coco.yaml \
    --hyp ../../data/hyps/hyp.scratch-high.yaml \
    --epochs 300 --batch-size 32 --imgsz 640 \
    --device 0 --workers 8 \
    --name gelan-ts-stemwide-300ep-cocofull \
    --project train
fi
