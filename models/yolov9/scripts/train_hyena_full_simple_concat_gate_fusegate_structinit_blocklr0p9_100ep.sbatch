#!/bin/bash
#SBATCH --job-name=hyena-structinit-blocklr0p9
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

# Identical to structinit-100ep-cocosmall except every parameter inside every
# HyenaBlock (backbone blocks + neck cv_hyena, found generically by module
# type) trains at 0.9x the base LR, same warmup/decay schedule shape just
# scaled. Weight decay treatment per-parameter unchanged (log_decay/freq stay
# at zero decay, everything else stays at full decay). First test of a
# whole-block LR deviation, distinct from the earlier component-level
# experiments (frozendecayfreq, decayfreqlr0p1, zerowdffn, fullwddecayfreq),
# all of which underperformed the default.
python train_backup.py \
  --cfg models/detect/gelan-s-hyena-full-simple-concat-gate-fusegate-structinit.yaml \
  --data ../../data/coco/coco_small.yaml \
  --hyp ../../data/hyps/hyp.scratch-high.yaml \
  --epochs 100 --batch-size 32 --imgsz 640 \
  --device 0 --workers 8 --hyena-block-lr-mult 0.9 \
  --name gelan-s-hyena-full-simple-concat-gate-fusegate-structinit-blocklr0p9-100ep-cocosmall \
  --project train
