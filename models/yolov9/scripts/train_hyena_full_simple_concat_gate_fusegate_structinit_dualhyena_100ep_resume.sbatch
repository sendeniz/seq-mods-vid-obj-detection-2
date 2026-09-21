#!/bin/bash
#SBATCH --job-name=hyena-full-simple-concat-gate-fusegate-structinit-dualhyena-resume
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

python train_backup.py \
  --resume train/gelan-s-hyena-full-simple-concat-gate-fusegate-structinit-dualhyena-100ep-cocosmall/weights/last.pt
