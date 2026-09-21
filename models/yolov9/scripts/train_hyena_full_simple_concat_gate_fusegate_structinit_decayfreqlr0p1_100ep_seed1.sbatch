#!/bin/bash
#SBATCH --job-name=hyena-structinit-decayfreqlr0p1-seed1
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

# seed1 of decayfreqlr0p1 -- disambiguates whether the +0.00264 seed0 result
# (vs structinit seed0=0.3508) is a real small win or within the ±0.0027
# seed-noise band.
python train_backup.py \
  --cfg models/detect/gelan-s-hyena-full-simple-concat-gate-fusegate-structinit.yaml \
  --data ../../data/coco/coco_small.yaml \
  --hyp ../../data/hyps/hyp.scratch-high.yaml \
  --epochs 100 --batch-size 32 --imgsz 640 \
  --device 0 --workers 8 --hyena-decay-freq-lr-mult 0.1 --seed 1 \
  --name gelan-s-hyena-full-simple-concat-gate-fusegate-structinit-decayfreqlr0p1-100ep-cocosmall-seed1 \
  --project train
