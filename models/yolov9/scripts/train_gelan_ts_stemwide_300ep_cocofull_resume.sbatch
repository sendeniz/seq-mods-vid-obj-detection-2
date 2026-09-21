#!/bin/bash
#SBATCH --job-name=gelan-ts-stemwide-300ep-full-resume
#SBATCH --account=aglandgraf
#SBATCH --partition=scavenger
#SBATCH --qos=standard
#SBATCH --nodelist=g016
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=72:00:00
#SBATCH --output=slurm-%x-%j.out
#SBATCH --error=slurm-%x-%j.err

set -eo pipefail

set +eu
source ~/.bashrc
conda activate seq-obj
set -eu

echo "conda env active: $CONDA_DEFAULT_ENV"

cd /home/denis93/seq-mods-vid-obj-detection/models/yolov9

# Resumes gelan-ts-stemwide-300ep-cocofull from its last checkpoint after a
# 72h walltime timeout. Check the actual output directory name first --
# if a prior resume already landed in an auto-incremented dir, update the
# path below to match before submitting.
python train_backup.py \
  --resume train/gelan-ts-stemwide-300ep-cocofull/weights/last.pt
