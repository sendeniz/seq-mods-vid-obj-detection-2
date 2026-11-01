#!/bin/bash
#SBATCH --job-name=g300-hyena-hybrid-p2x3-k3-mambarecipe-fp32-b64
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

# Same as train_gelants_hyena_hybrid_concat_p2x3_k3_mambarecipe_300ep_cocofull_fp32_b32.sbatch
# (gelan-ts-hyena-hybrid-concat-p2x3-k3.yaml, fp32, no AMP) EXCEPT
# --batch-size 64 instead of 32 -- same batch size as the original AMP run
# that went NaN, so this isolates "does fp32 alone fix it" without also
# changing batch size (accumulate=1 either way at bs=64, so no accumulation
# difference vs the AMP run either). Needs more GPU memory than the bs=32
# fp32 variant; g016's H100s have ample headroom. Own run name/dir so this
# never touches or resumes any other run's checkpoint; starts fresh.
CKPT=train/gelan-ts-hyena-hybrid-concat-p2x3-k3-mambarecipe-300ep-cocofull-fp32-b64/weights/last.pt
if [ -f "$CKPT" ]; then
  echo "Found existing checkpoint at $CKPT -- resuming"
  python train_backup.py --resume "$CKPT"
else
  echo "No existing checkpoint -- starting fresh"
  python train_backup.py \
    --cfg models/detect/gelan-ts-hyena-hybrid-concat-p2x3-k3.yaml \
    --data ../../data/coco/coco.yaml \
    --hyp ../../data/hyps/hyp.scratch-mambamatch.yaml \
    --epochs 300 --batch-size 64 --imgsz 640 \
    --min-items 0 --close-mosaic 10 \
    --device 0 --workers 8 \
    --name gelan-ts-hyena-hybrid-concat-p2x3-k3-mambarecipe-300ep-cocofull-fp32-b64 \
    --project train --exist-ok
fi
