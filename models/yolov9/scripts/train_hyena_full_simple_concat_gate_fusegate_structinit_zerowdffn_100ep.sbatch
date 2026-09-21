#!/bin/bash
#SBATCH --job-name=hyena-structinit-zerowdffn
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

# Identical to structinit-100ep-cocosmall except the Hyena kernel FFN's Linear
# weight matrices (hyena_filters_fwd/bwd.*.ffn.*.weight) get zero weight decay
# instead of full decay -- matches original Hyena's own HyenaFilter default
# (wd=0 for the whole implicit_filter). log_decay/freq already had zero decay
# (unchanged); this only touches the surrounding FFN weights. LR untouched.
python train_backup.py \
  --cfg models/detect/gelan-s-hyena-full-simple-concat-gate-fusegate-structinit.yaml \
  --data ../../data/coco/coco_small.yaml \
  --hyp ../../data/hyps/hyp.scratch-high.yaml \
  --epochs 100 --batch-size 32 --imgsz 640 \
  --device 0 --workers 8 --zero-wd-hyena-kernel-ffn \
  --name gelan-s-hyena-full-simple-concat-gate-fusegate-structinit-zerowdffn-100ep-cocosmall \
  --project train
