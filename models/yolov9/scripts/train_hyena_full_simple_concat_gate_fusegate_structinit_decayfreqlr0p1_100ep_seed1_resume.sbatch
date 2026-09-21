#!/bin/bash
#SBATCH --job-name=hyena-structinit-decayfreqlr0p1-seed1-resume
#SBATCH --account=aglandgraf
#SBATCH --partition=scavenger
#SBATCH --qos=standard
#SBATCH --nodelist=g016
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=slurm-%x-%j.out
#SBATCH --error=slurm-%x-%j.err

set -eo pipefail

set +eu
source ~/.bashrc
conda activate seq-obj
set -eu

echo "conda env active: $CONDA_DEFAULT_ENV"

cd /home/denis93/seq-mods-vid-obj-detection/models/yolov9

# Resumes the decayfreqlr0p1 seed1 run that hit the 12h TIMEOUT at epoch 79/99
# (job 26249222, actual output dir ...-cocosmall-seed12 due to the pre-existing
# stale directory from an earlier attempt). --resume reinstates cfg/data/hyp/
# optimizer-state/etc. from the checkpoint automatically.
python train_backup.py \
  --resume train/gelan-s-hyena-full-simple-concat-gate-fusegate-structinit-decayfreqlr0p1-100ep-cocosmall-seed12/weights/last.pt
