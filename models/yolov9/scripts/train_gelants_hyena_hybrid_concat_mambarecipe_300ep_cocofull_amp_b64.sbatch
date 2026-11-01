#!/bin/bash
#SBATCH --job-name=g300-hyena-hybrid-mambarecipe-amp-b64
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

# Same model as train_gelants_hyena_hybrid_concat_500ep_cocofull_amp_b64.sbatch (our dual-path Hyena
# hybrid, HyenaBlock in every backbone/neck site, concat aggregation, 6,031,381 params), but trained
# on Mamba-YOLO's actual recipe instead of the official YOLOv9 500-epoch recipe -- to test, cheaply,
# whether their recipe alone helps before committing to a full 500-epoch run on it. Own run name/dir
# (...-mambarecipe-300ep-...) so this never touches or resumes the -500ep-cocofull-amp-b64 checkpoint;
# starts fresh from scratch, does not continue from that run.
#
# RECIPE, reverse-engineered directly from Mamba-YOLO's own repo (models/yolov9/models/mamba-yolo/):
# mbyolo_train.py's own argparse default is --epochs 300 (their README's documented training command
# doesn't override it, so running it as instructed trains for 300 -- their paper doesn't state an
# epoch count at all). Optimizer SGD (script default). AMP on (explicit --amp flag in their README
# command). lr0/lrf/momentum/weight_decay/cos_lr/mosaic/degrees/translate/fliplr all come from their
# untouched ultralytics/cfg/default.yaml and already match hyp.scratch-high.yaml's values, so those
# are unchanged here. Batch size (512) and GPU count (8, --device 0,1,2,3,4,5,6,7) are NOT reproduced
# -- this node has 1 GPU -- so batch stays at 64 (matching our own -amp-b64 convention) as an
# unavoidable, residual confound; only the augmentation/epoch-count knobs that are actually in our
# control are matched:
#   close_mosaic  15 (ours) -> 10 (theirs, Ultralytics default, untouched by their command)
#   mixup         0.15 (ours) -> 0.0 (theirs)
#   copy_paste    0.3 (ours) -> 0.0 (theirs)
#   scale         0.9 (ours) -> 0.5 (theirs)
#   epochs        500 (ours) -> 300 (theirs)
# See data/hyps/hyp.scratch-mambamatch.yaml for the full hyp block.
#
# 300 epochs at batch 64 should fit inside the 72h partition limit based on the ~301-epoch/72h
# observed on the -amp-b64 run; if not, resubmit this same script and it resumes from weights/last.pt.
CKPT=train/gelan-ts-hyena-hybrid-concat-mambarecipe-300ep-cocofull-amp-b64/weights/last.pt
if [ -f "$CKPT" ]; then
  echo "Found existing checkpoint at $CKPT -- resuming"
  python train_backup.py --resume "$CKPT"
else
  echo "No existing checkpoint -- starting fresh"
  python train_backup.py \
    --cfg models/detect/gelan-ts-hyena-hybrid-concat.yaml \
    --data ../../data/coco/coco.yaml \
    --hyp ../../data/hyps/hyp.scratch-mambamatch.yaml \
    --epochs 300 --batch-size 64 --imgsz 640 \
    --min-items 0 --close-mosaic 10 \
    --device 0 --workers 8 \
    --name gelan-ts-hyena-hybrid-concat-mambarecipe-300ep-cocofull-amp-b64 \
    --project train --exist-ok \
    --amp
fi
