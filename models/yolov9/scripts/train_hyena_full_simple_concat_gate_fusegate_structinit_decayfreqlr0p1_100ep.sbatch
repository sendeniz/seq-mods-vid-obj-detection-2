#!/bin/bash
#SBATCH --job-name=hyena-structinit-decayfreqlr0p1
#SBATCH --account=aglandgraf
#SBATCH --partition=scavenger
#SBATCH --qos=standard
#SBATCH --nodelist=g016
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=slurm-%x-%j.out
#SBATCH --error=slurm-%x-%j.err

set -eo pipefail

set +eu
source ~/.bashrc
conda activate seq-obj
set -eu

echo "conda env active: $CONDA_DEFAULT_ENV"

cd /home/denis93/seq-mods-vid-obj-detection/models/yolov9

# Identical to structinit-100ep-cocosmall except log_decay/freq train at 0.1x
# the base LR (S4D-style reduced-but-nonzero LR, still zero weight decay) --
# middle ground between the current default (full base LR) and
# frozendecayfreq (lr=0). Everything else (architecture, init, hyp, seed)
# unchanged.
python train_backup.py \
  --cfg models/detect/gelan-s-hyena-full-simple-concat-gate-fusegate-structinit.yaml \
  --data ../../data/coco/coco_small.yaml \
  --hyp ../../data/hyps/hyp.scratch-high.yaml \
  --epochs 100 --batch-size 32 --imgsz 640 \
  --device 0 --workers 8 --hyena-decay-freq-lr-mult 0.1 \
  --name gelan-s-hyena-full-simple-concat-gate-fusegate-structinit-decayfreqlr0p1-100ep-cocosmall \
  --project train
