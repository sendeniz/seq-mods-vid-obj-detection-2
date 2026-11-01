#!/bin/bash
#SBATCH --job-name=grad-norm-check
#SBATCH --account=aglandgraf
#SBATCH --partition=scavenger
#SBATCH --qos=standard
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:20:00
#SBATCH --output=/home/denis93/seq-mods-vid-obj-detection/models/yolov9/grad_norm_check.log
#SBATCH --error=/home/denis93/seq-mods-vid-obj-detection/models/yolov9/grad_norm_check.log

set -eo pipefail
set +eu
source ~/.bashrc
conda activate seq-obj
set -eu

cd /home/denis93/seq-mods-vid-obj-detection/models/yolov9
python grad_norm_check.py
