#!/bin/bash
#SBATCH --job-name=g300-hyena-p2x3-p3x3-bifusionadd-mambarecipe-amp-b64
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

# Same Mamba-YOLO-matched recipe (hyp.scratch-mambamatch.yaml) as the other
# mambarecipe runs, EXCEPT the model config is
# gelan-ts-hyena-hybrid-concat-p2x3-p3x3-bifusionadd.yaml (3/3/1/1 backbone
# stacking, bidirectional=True/bi_fusion='add' at every Hyena site -- 2
# kernels (fwd+bwd) summed elementwise, no fuse_norm/fuse_bi learned
# fusion). 6,138,755 params, verified via real instantiation. Isolates "does
# having 2 kernels help at all" from "does the learned concat-fusion
# specifically help" -- a middle point between the nobidir (1 kernel,
# 6,066,563) and the default concat-fusion (2 kernels + learned merge,
# 6,241,715) variants of this same 3/3/1/1 stacking. Own run name/dir so
# this never touches or resumes any other run's checkpoint; starts fresh.
CKPT=train/gelan-ts-hyena-hybrid-concat-p2x3-p3x3-bifusionadd-mambarecipe-300ep-cocofull-amp-b64/weights/last.pt
if [ -f "$CKPT" ]; then
  echo "Found existing checkpoint at $CKPT -- resuming"
  python train_backup.py --resume "$CKPT"
else
  echo "No existing checkpoint -- starting fresh"
  python train_backup.py \
    --cfg models/detect/gelan-ts-hyena-hybrid-concat-p2x3-p3x3-bifusionadd.yaml \
    --data ../../data/coco/coco.yaml \
    --hyp ../../data/hyps/hyp.scratch-mambamatch.yaml \
    --epochs 300 --batch-size 64 --imgsz 640 \
    --min-items 0 --close-mosaic 10 \
    --device 0 --workers 8 \
    --name gelan-ts-hyena-hybrid-concat-p2x3-p3x3-bifusionadd-mambarecipe-300ep-cocofull-amp-b64 \
    --project train --exist-ok \
    --amp
fi
