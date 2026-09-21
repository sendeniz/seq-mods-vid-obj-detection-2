#!/bin/bash
#SBATCH --job-name=hyena-hybrid-concat-mambassmop-seed1
#SBATCH --account=aglandgraf
#SBATCH --partition=scavenger
#SBATCH --qos=standard
#SBATCH --nodelist=g016
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=18:00:00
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

# Seed 1. Same architecture as gelan-s-hyena-hybrid-noncausal-concat.yaml (the
# best result on record, 0.36804 2-seed avg: CNN+Hyena dual-path at every
# backbone AND neck site, CNN branches fully intact everywhere). ONLY change:
# at all 8 sites, our own HyenaBlock is replaced by MambaSSMBlock -- Mamba-
# YOLO's own SS2D operator (the real 4-directional cross-scan, unmodified),
# wrapped exactly the way their own VSSBlock deploys it (proj_conv -> LSBlock
# -> norm -> SS2D -> residual, then norm2 -> RGBlock -> residual, confirmed
# directly from VSSBlock.forward). LSBlock, RGBlock, LayerNorm2d, and SS2D
# itself are all reused directly from the vendored mamba-yolo module.
#
# Kernel substitution, NOT an architecture change: VMamba's own compiled scan
# kernel (selective_scan_cuda_core) is not installed and not buildable in this
# environment (confirmed: NameError at call time, no working fallback in the
# vendored code). SS2D.__init__ bakes in SelectiveScan=SelectiveScanCore via
# functools.partial at construction time, looking up that name fresh from
# mamba_yolo.py's own module namespace -- so the fix is a module-global name
# reassignment (mamba_yolo.SelectiveScanCore = our adapter), done once at
# import time before any SS2D is built. The adapter routes the identical
# selective-scan recurrence through the STANDARD mamba_ssm package instead.
# SS2D's real architecture -- the actual cross-scan, the merge logic,
# everything that makes it "the same Mamba SSM Mamba-YOLO uses" -- is
# completely untouched; only which compiled binary executes the scan math
# changes. The adapter dispatches on u.is_cuda: CPU tensors (yolo.py's own
# internal stride-probe, which runs before the model is ever moved to a
# device -- true for every config, not an environment issue) use the
# pure-PyTorch reference scan; real GPU tensors use the compiled kernel.
#
# This took two real attempts to get working, worth recording: the original
# mamba_ssm install here (an editable install from a vendored copy, v1.1.1)
# loaded and dispatched correctly on a real GPU tensor, but its compiled
# kernel failed with "CUDA error: no kernel image is available for execution
# on the device" -- that build simply didn't target this cluster's actual GPU
# architecture (confirmed on an earlier real training attempt of this same
# config). Fixed by installing mamba-ssm 2.2.4 via pip, which fetches Tri
# Dao's own officially-built wheel from the project's GitHub releases,
# matched to this environment's exact torch/CUDA/Python/ABI combination,
# rather than compiling anything locally. Getting that install to work at
# all first required installing cuda-nvcc=11.8.89 into this conda env --
# mamba-ssm's own install script needs `nvcc --version` just to pick the
# right wheel URL, and was hitting a NameError on that version-detection
# step without it.
#
# Params: 9,104,384 (vs 8,703,164 for our own HyenaBlock, +401,220, +4.6%).
#
# Verification status: model build confirmed (8 MambaSSMBlock instances at
# the correct sites, correct param counts). The compiled-kernel path itself
# could only be exercised on a real GPU (this shell has none) -- the fix
# above addresses a concrete, observed failure from an actual training
# attempt, not a guess. Watch the first few minutes of this run: if it gets
# past the point where it previously OOM'd/crashed and starts logging real
# epochs, the fix worked end-to-end.
CKPT=train/gelan-s-hyena-hybrid-concat-mambassmop-100ep-cocosmall-seed1/weights/last.pt
if [ -f "$CKPT" ]; then
  echo "Found existing checkpoint at $CKPT -- resuming"
  python train_backup.py --resume "$CKPT"
else
  echo "No existing checkpoint -- starting fresh"
  python train_backup.py \
    --cfg models/detect/gelan-s-hyena-hybrid-noncausal-concat-mambassmop.yaml \
    --data ../../data/coco/coco_small.yaml \
    --hyp ../../data/hyps/hyp.scratch-high.yaml \
    --epochs 100 --batch-size 32 --imgsz 640 \
    --device 0 --workers 8 --seed 1 \
    --name gelan-s-hyena-hybrid-concat-mambassmop-100ep-cocosmall-seed1 \
    --project train
fi
