#!/bin/bash
#SBATCH --job-name=gelants-cnnonly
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

# Full COCO, 300 epochs. Plain-CNN control for the dual-path Hyena hybrid: GELAN at the SAME per-stage widths
# (P2=32, P3=64, P4=128, P5=256 -- Mamba-YOLO-T's own resolved widths; NOT the official gelan-t 32/64/96/128),
# no Hyena branch anywhere. 5,019,952 params (the Hyena hybrid adds 1,011,429 on top: Hyena branches, fuse
# gates and the widened cv4). Shows what the Hyena branches contribute at fixed widths.
#
# Training settings are IDENTICAL to train_gelants_hyena_hybrid_concat_300ep_cocofull.sbatch (regime A:
# hyp.scratch-high, no close-mosaic, batch 32, imgsz 640, SGD, 300 epochs) so it is directly comparable to
# the hybrid, the reference-HyenaND hybrid and the CNN-branch control. NOT comparable to the *-mambamatch
# runs (regime B: mixup 0, scale 0.5, copy-paste 0, close-mosaic 10).
CKPT=train/gelan-ts-cnnonly-300ep-cocofull/weights/last.pt
if [ -f "$CKPT" ]; then
  echo "Found existing checkpoint at $CKPT -- resuming"
  python train_backup.py --resume "$CKPT"
else
  echo "No existing checkpoint -- starting fresh"
  python train_backup.py \
    --cfg models/detect/gelan-t-widthmatch-mambayolot.yaml \
    --data ../../data/coco/coco.yaml \
    --hyp ../../data/hyps/hyp.scratch-high.yaml \
    --epochs 300 --batch-size 32 --imgsz 640 \
    --device 0 --workers 8 \
    --name gelan-ts-cnnonly-300ep-cocofull \
    --project train
fi
