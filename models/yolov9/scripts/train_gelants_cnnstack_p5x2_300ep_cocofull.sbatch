#!/bin/bash
#SBATCH --job-name=gelants-cnnstack-p5x2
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

# Full COCO, 300 epochs. Regular-CNN size control for the dual-path Hyena hybrid: GELAN at the SAME per-stage
# widths (P2=32, P3=64, P4=128, P5=256 -- Mamba-YOLO-T's resolved widths; NOT the official gelan-t 32/64/96/128),
# no Hyena anywhere, scaled the standard way: the P5 backbone block (256 ch, 20x20) repeated x2 as two
# independent RepNCSPELAN4 instances; every other block x1, neck untouched. 6,048,816 params (+0.3% vs the
# hybrid's 6,031,381; the same-width CNN-only x1 run is 5,019,952).
# Answers: "is a regular CNN of the same size just as good?" (a system-level control -- it changes depth and
# where the parameters sit, so it does NOT isolate the operator; the CNN-branch control does that).
#
# Verified before submitting: model build + param count, a full forward + backward at 640x640, zero dead
# parameters, optimizer covers every trainable parameter.
#
# Training settings are IDENTICAL to train_gelants_hyena_hybrid_concat_300ep_cocofull.sbatch (regime A:
# hyp.scratch-high, no close-mosaic, batch 32, imgsz 640, SGD, 300 epochs) -- comparable to the hybrid, the
# reference-HyenaND hybrid, the CNN-only run and the CNN-branch control; NOT comparable to the *-mambamatch
# runs (regime B).
CKPT=train/gelan-ts-cnnstack-p5x2-300ep-cocofull/weights/last.pt
if [ -f "$CKPT" ]; then
  echo "Found existing checkpoint at $CKPT -- resuming"
  python train_backup.py --resume "$CKPT"
else
  echo "No existing checkpoint -- starting fresh"
  python train_backup.py \
    --cfg models/detect/gelan-ts-cnnstack-p5x2.yaml \
    --data ../../data/coco/coco.yaml \
    --hyp ../../data/hyps/hyp.scratch-high.yaml \
    --epochs 300 --batch-size 32 --imgsz 640 \
    --device 0 --workers 8 \
    --name gelan-ts-cnnstack-p5x2-300ep-cocofull \
    --project train
fi
