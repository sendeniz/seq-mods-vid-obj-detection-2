#!/bin/bash
#SBATCH --job-name=gelants-hyena-hybrid-concat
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

# Full COCO, 300 epochs. Dual-path hybrid (CNN+Hyena at every backbone and
# neck site -- same design as gelan-s-hyena-hybrid-noncausal-concat.yaml, our
# coco_small best, 0.36804 2-seed avg), rebuilt at gelan-ts's Mamba-YOLO-T-
# matched widths (P2=32, P3=64, P4=128, P5=256 -- exact per-stage match,
# confirmed directly against Mamba-YOLO-T.yaml's own resolved widths, not the
# deliberately-widened P4=160 gelan-ts.yaml uses). Backbone and neck both
# unstacked (n=1 everywhere) -- matches the existing gelan-ts family's own
# depth convention, so this slots in for direct comparison against the
# already-run gelan-ts-baseline/stemwide/stemp2wide/mambamatch results rather
# than introducing depth as a second new variable alongside the operator.
#
# Uses our own HyenaBlock (the operator with all our validated modifications:
# bidirectional concat-fusion, gating, structured log-spaced init) -- see the
# companion sbatch script (hyenandop) for the same architecture with the
# reference HyenaND operator instead, for a matched-scale operator-identity
# comparison against both our own operator and Mamba-YOLO-T's own budget.
#
# Params: 6,031,381 (vs Mamba-YOLO-T's real build, 6,131,704 -- 1.6% smaller,
# despite matching every stage's width exactly; the gap is Mamba-YOLO-T's own
# per-block machinery -- LSBlock, RGBlock, SS2D itself -- that a same-width
# CNN+Hyena block doesn't have an equivalent of).
#
# Verified before submitting: real model build, correct param count via
# parse_model, standard training settings pulled directly from an already-
# completed gelan-ts family run's own opt.yaml (train/gelan-ts-baseline-300ep-
# cocofull), not guessed.
CKPT=train/gelan-ts-hyena-hybrid-concat-300ep-cocofull/weights/last.pt
if [ -f "$CKPT" ]; then
  echo "Found existing checkpoint at $CKPT -- resuming"
  python train_backup.py --resume "$CKPT"
else
  echo "No existing checkpoint -- starting fresh"
  python train_backup.py \
    --cfg models/detect/gelan-ts-hyena-hybrid-concat.yaml \
    --data ../../data/coco/coco.yaml \
    --hyp ../../data/hyps/hyp.scratch-high.yaml \
    --epochs 300 --batch-size 32 --imgsz 640 \
    --device 0 --workers 8 \
    --name gelan-ts-hyena-hybrid-concat-300ep-cocofull \
    --project train
fi
