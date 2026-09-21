#!/bin/bash
#SBATCH --job-name=gelan-ts-stemp2p3wide-momentum-300ep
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

# gelan-ts-stemp2p3wide (5.78M CNN, same architecture as the current best
# result) retrained with momentum=0.9 and warmup_bias_lr=0.0, matching
# Mamba-YOLO's actual runtime optimizer values (not their static default.yaml
# values, which happen to equal ours -- their auto-optimizer path silently
# overrides both when it resolves to SGD, which their own documented
# Mamba-YOLO-T training command actually uses). Isolated single-variable
# test on top of the already-validated mambamatch augmentation config --
# expected to have a much smaller effect than augmentation did (momentum is
# a modest change, warmup_bias_lr only touches the first 3/300 epochs), but
# cheap to verify and rules out a variable.
CKPT=train/gelan-ts-stemp2p3wide-momentum-300ep-cocofull/weights/last.pt
if [ -f "$CKPT" ]; then
  echo "Found existing checkpoint at $CKPT -- resuming"
  python train_backup.py --resume "$CKPT"
else
  echo "No existing checkpoint -- starting fresh"
  python train_backup.py \
    --cfg models/detect/gelan-ts-stemp2p3wide.yaml \
    --data ../../data/coco/coco.yaml \
    --hyp ../../data/hyps/hyp.scratch-high-mambamatch-momentum.yaml \
    --epochs 300 --batch-size 32 --imgsz 640 \
    --device 0 --workers 8 --close-mosaic 10 \
    --name gelan-ts-stemp2p3wide-momentum-300ep-cocofull \
    --project train
fi
