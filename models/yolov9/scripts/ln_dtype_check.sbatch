#!/bin/bash
#SBATCH --job-name=ln-dtype-check
#SBATCH --account=aglandgraf
#SBATCH --partition=scavenger
#SBATCH --qos=standard
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:10:00
#SBATCH --output=/home/denis93/seq-mods-vid-obj-detection/models/yolov9/ln_dtype_check.log
#SBATCH --error=/home/denis93/seq-mods-vid-obj-detection/models/yolov9/ln_dtype_check.log

set -eo pipefail
set +eu
source ~/.bashrc
conda activate seq-obj
set -eu

cd /home/denis93/seq-mods-vid-obj-detection/models/yolov9
python ln_dtype_check.py
