#!/bin/bash
#SBATCH --job-name=g300-cnnbranch-mambarecipe-amp-b64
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

# Same model as train_gelants_cnnbranch_hybrid_concat_300ep_cocofull.sbatch -- the dual-path
# CONFOUND CONTROL for our Hyena hybrid: identical topology (same cv1-cv4, same fuse gate,
# same concat aggregation at every backbone/neck site) as gelan-ts-hyena-hybrid-concat.yaml,
# but the branch HyenaBlock occupies is replaced by a plain RepNCSP conv branch instead
# (CNNRepNCSPELAN4/CNNELAN1, see hyena_model.py:1120 for the full parity writeup -- matched
# residual count, no prenorm since BN already normalizes, no extra FFN sublayer since RepNCSP
# already channel-mixes). This answers the question our own Hyena-vs-CNN-only (single-path
# P5x2) and Hyena-vs-Zimerman (operator swap) runs CANNOT: whether the global/implicit branch
# specifically matters, or whether any second parallel branch (even another plain conv) would
# do just as well -- the ResNeXt-cardinality-style confound. Params: 5,921,157 (vs the hybrid's
# 6,031,381, -1.8%) -- within the same tolerance band as the other matched comparisons in this
# series (CNN-P5x2, Zimerman swap, all within ~2.8% of each other).
#
# Was only ever run under regime A (train_gelants_cnnbranch_hybrid_concat_300ep_cocofull.sbatch,
# hyp.scratch-high, batch 32, no AMP) -- never on Mamba-YOLO's recipe, so not directly
# comparable to the other three mambarecipe runs in this series until now. Own run name/dir
# (...-mambarecipe-300ep-...) so this never touches that regime-A checkpoint; starts fresh.
#
# RECIPE: identical to the other mambarecipe scripts in this repo --
# hyp.scratch-mambamatch.yaml, --close-mosaic 10, --epochs 300, --batch-size 64, --amp.
CKPT=train/gelan-ts-cnnbranch-hybrid-concat-mambarecipe-300ep-cocofull-amp-b64/weights/last.pt
if [ -f "$CKPT" ]; then
  echo "Found existing checkpoint at $CKPT -- resuming"
  python train_backup.py --resume "$CKPT"
else
  echo "No existing checkpoint -- starting fresh"
  python train_backup.py \
    --cfg models/detect/gelan-ts-cnnbranch-hybrid-concat.yaml \
    --data ../../data/coco/coco.yaml \
    --hyp ../../data/hyps/hyp.scratch-mambamatch.yaml \
    --epochs 300 --batch-size 64 --imgsz 640 \
    --min-items 0 --close-mosaic 10 \
    --device 0 --workers 8 \
    --name gelan-ts-cnnbranch-hybrid-concat-mambarecipe-300ep-cocofull-amp-b64 \
    --project train --exist-ok \
    --amp
fi
