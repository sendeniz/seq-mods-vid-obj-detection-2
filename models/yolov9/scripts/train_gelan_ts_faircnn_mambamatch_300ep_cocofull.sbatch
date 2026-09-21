#!/bin/bash
#SBATCH --job-name=gelan-ts-faircnn-mambamatch-300ep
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

# The "no widening at all" CNN baseline: gelan-t-widthmatch-mambayolot.yaml
# (5.02M params) copies Mamba-YOLO-T's own per-stage widths directly
# (32/64/128/256), one-for-one, zero search/tuning of channel allocation --
# unlike gelan-ts.yaml (5.68M) or the stemwide/stemp2wide/stemp2p3wide
# variants. Params are NOT matched to Mamba-YOLO-T (13.4% fewer) -- this run
# is explicitly NOT presented as a controlled comparison, it's the honest
# "same widths Mamba's own authors chose, plain CNN operator, no capacity
# reallocation" data point, using the same validated augmentation protocol
# (hyp.scratch-high-mambamatch.yaml + close-mosaic 10) as the current best
# searched result.
CKPT=train/gelan-ts-faircnn-mambamatch-300ep-cocofull/weights/last.pt
if [ -f "$CKPT" ]; then
  echo "Found existing checkpoint at $CKPT -- resuming"
  python train_backup.py --resume "$CKPT"
else
  echo "No existing checkpoint -- starting fresh"
  python train_backup.py \
    --cfg models/detect/gelan-t-widthmatch-mambayolot.yaml \
    --data ../../data/coco/coco.yaml \
    --hyp ../../data/hyps/hyp.scratch-high-mambamatch.yaml \
    --epochs 300 --batch-size 32 --imgsz 640 \
    --device 0 --workers 8 --close-mosaic 10 \
    --name gelan-ts-faircnn-mambamatch-300ep-cocofull \
    --project train
fi
