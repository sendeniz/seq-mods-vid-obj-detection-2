#!/bin/bash
#SBATCH --job-name=gelants-cnnbranch-hybrid-concat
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

# Full COCO, 300 epochs. CNN-branch control for the dual-path Hyena hybrid: identical topology (same 8
# sites, concat aggregation, fuse gate, widened cv4, Mamba-YOLO-T widths), but the branch that HyenaBlock
# occupies is a RepNCSP conv branch with GELAN's native skip convention (inner bottleneck skip on, no outer
# residual; no global mixing). Hidden width follows one GELAN-style ratio, e=0.75 (hidden 24/48/96 at the
# c=32/64/128 sites, P2 at 16 -- all multiples of 8), instead of a per-site budget solve: 655,680 branch
# params over the 8 sites vs the Hyena branches' 765,904 (-14%). Total 5,921,157 params, 1.8% BELOW the
# hybrid's 6,031,381 (and 3.4% below Mamba-YOLO-T's 6,131,704). Direction matters when reading it: if this
# control matches or beats the hybrid, the hybrid's gain is not from parameters; if the hybrid wins, up to
# ~1.8% of parameters could be part of the margin -- the size-matched stacked-GELAN run (+0.3%) covers that.
# Isolates "global Hyena operator" from "a native GELAN conv stream in the same slot".
#
# Verified before submitting: model build + param count, a full forward + backward at 640x640, zero dead
# parameters, optimizer covers every trainable parameter, and the original in-place CNN control config still
# builds (the residual='concat' option is opt-in; the default behaviour is unchanged).
#
# Training settings are IDENTICAL to train_gelants_hyena_hybrid_concat_300ep_cocofull.sbatch (regime A:
# hyp.scratch-high, no close-mosaic, batch 32, imgsz 640, SGD, 300 epochs) -- comparable to the hybrid, the
# reference-HyenaND hybrid and the CNN-only run; NOT comparable to the *-mambamatch runs (regime B).
CKPT=train/gelan-ts-cnnbranch-hybrid-concat-300ep-cocofull/weights/last.pt
if [ -f "$CKPT" ]; then
  echo "Found existing checkpoint at $CKPT -- resuming"
  python train_backup.py --resume "$CKPT"
else
  echo "No existing checkpoint -- starting fresh"
  python train_backup.py \
    --cfg models/detect/gelan-ts-cnnbranch-hybrid-concat.yaml \
    --data ../../data/coco/coco.yaml \
    --hyp ../../data/hyps/hyp.scratch-high.yaml \
    --epochs 300 --batch-size 32 --imgsz 640 \
    --device 0 --workers 8 \
    --name gelan-ts-cnnbranch-hybrid-concat-300ep-cocofull \
    --project train
fi
