#!/bin/bash
#SBATCH --job-name=hyena-klayers2-smoketest
#SBATCH --account=aglandgraf
#SBATCH --partition=scavenger
#SBATCH --qos=standard
#SBATCH --nodelist=g016
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH --output=slurm-%x-%j.out
#SBATCH --error=slurm-%x-%j.err

set -eo pipefail

set +eu
source ~/.bashrc
conda activate seq-obj
set -eu

echo "conda env active: $CONDA_DEFAULT_ENV"

cd /home/denis93/seq-mods-vid-obj-detection/models/yolov9

WANDB_MODE=offline python train_backup.py \
  --cfg models/detect/gelan-s-hyena-backbone.yaml \
  --data ../../data/coco/coco_small.yaml \
  --hyp ../../data/hyps/hyp.scratch-high.yaml \
  --epochs 2 --batch-size 32 --imgsz 640 \
  --device 0 --workers 8 \
  --name gelan-s-hyena-backbone-fo16-klayers2-gord2-concat-SMOKETEST \
  --project train