#!/bin/bash
#SBATCH --job-name=g300-cnnstack-p5x2-mambarecipe-amp-b64
#SBATCH --account=aglandgraf
#SBATCH --partition=scavenger
#SBATCH --qos=standard
#SBATCH --nodelist=g016
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=72:00:00
#SBATCH --requeue
#SBATCH --output=slurm-%x-%j.out
#SBATCH --error=slurm-%x-%j.err

set -eo pipefail

set +eu
source ~/.bashrc
conda activate seq-obj
set -eu

echo "conda env active: $CONDA_DEFAULT_ENV"

cd /home/denis93/seq-mods-vid-obj-detection/models/yolov9

# Same model as train_gelants_cnnstack_p5x2_300ep_cocofull.sbatch / the 500ep AMP variants
# (regular-CNN P5x2 size control, no Hyena anywhere, 6,048,816 params -- verified fresh via
# real model instantiation before writing this file, matches the existing 300ep/500ep
# sbatch comments exactly), but trained on Mamba-YOLO's actual recipe instead of regime A
# (hyp.scratch-high.yaml) -- the missing cell in the 2x2 (doubled CNN stage) x (recipe)
# grid: a P5x2 + mambamatch run didn't exist at any epoch count before this file. Own run
# name/dir (...-mambarecipe-300ep-...) so this never touches the existing regime-A
# 300ep/500ep P5x2 checkpoints; starts fresh.
#
# RECIPE: identical to train_gelants_hyena_hybrid_concat_mambarecipe_300ep_cocofull_amp_b64.sbatch
# (see that file's own header for the full Mamba-YOLO recipe reverse-engineering notes) --
# hyp.scratch-mambamatch.yaml, --close-mosaic 10, --epochs 300, --batch-size 64, --amp.
# Same batch-64/AMP convention as this session's other mambarecipe runs, for a like-for-like
# comparison against the hyena hybrid mambarecipe run at the same epoch count.
CKPT=train/gelan-ts-cnnstack-p5x2-mambarecipe-300ep-cocofull-amp-b64/weights/last.pt
if [ -f "$CKPT" ]; then
  echo "Found existing checkpoint at $CKPT -- resuming"
  python train_backup.py --resume "$CKPT"
else
  echo "No existing checkpoint -- starting fresh"
  python train_backup.py \
    --cfg models/detect/gelan-ts-cnnstack-p5x2.yaml \
    --data ../../data/coco/coco.yaml \
    --hyp ../../data/hyps/hyp.scratch-mambamatch.yaml \
    --epochs 300 --batch-size 64 --imgsz 640 \
    --min-items 0 --close-mosaic 10 \
    --device 0 --workers 8 \
    --name gelan-ts-cnnstack-p5x2-mambarecipe-300ep-cocofull-amp-b64 \
    --project train --exist-ok \
    --amp
fi
