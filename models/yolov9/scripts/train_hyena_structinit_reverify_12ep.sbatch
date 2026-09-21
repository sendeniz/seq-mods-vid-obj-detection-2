#!/bin/bash
#SBATCH --job-name=hyena-structinit-reverify
#SBATCH --account=aglandgraf
#SBATCH --partition=scavenger
#SBATCH --qos=standard
#SBATCH --nodelist=g016
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:40:00
#SBATCH --output=slurm-%x-%j.out
#SBATCH --error=slurm-%x-%j.err

set -eo pipefail

set +eu
source ~/.bashrc
conda activate seq-obj
set -eu

echo "conda env active: $CONDA_DEFAULT_ENV"

cd /home/denis93/seq-mods-vid-obj-detection/models/yolov9

# Regression check: re-runs structinit seed0 with the EXACT SAME settings as
# the original gelan-s-hyena-full-simple-concat-gate-fusegate-structinit-
# 100ep-cocosmall run, including --epochs 100 (the LR schedule/one_cycle
# decay curve is computed as a function of total epoch count, so changing
# epochs would give a different LR at every step -- keeping it at 100 is
# required for a valid trajectory comparison, even though the 40min walltime
# cap means only the first several epochs will actually complete).
#
# This exercises the CURRENT codebase after all the smart_optimizer changes
# this session (freeze_hyena_decay_freq, hyena_decay_freq_lr_mult,
# zero_wd_hyena_kernel_ffn, full_wd_hyena_decay_freq, hyena_block_lr_mult --
# all opt-in, default off/False/None, none passed here) and the
# train_backup.py lr-logging cap fix. If results.csv's rows up to whatever
# epoch completes are byte-for-byte identical to the original run's
# corresponding rows, that's the strongest possible confirmation nothing
# about the default training trajectory changed -- same technique used
# earlier this session for the damped_sine/share_kernel_activation
# regression check.
python train_backup.py \
  --cfg models/detect/gelan-s-hyena-full-simple-concat-gate-fusegate-structinit.yaml \
  --data ../../data/coco/coco_small.yaml \
  --hyp ../../data/hyps/hyp.scratch-high.yaml \
  --epochs 100 --batch-size 32 --imgsz 640 \
  --device 0 --workers 8 \
  --name gelan-s-hyena-full-simple-concat-gate-fusegate-structinit-100ep-cocosmall-reverify \
  --project train
