#!/bin/bash
#SBATCH --job-name=mambayolo-t-300ep-cocofull-amp-b64
#SBATCH --account=aglandgraf
#SBATCH --partition=scavenger
#SBATCH --qos=standard
#SBATCH --nodelist=g016
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=72:00:00
#SBATCH --requeue
#SBATCH --output=/home/denis93/seq-mods-vid-obj-detection/models/yolov9/models/mamba-yolo/slurm-%x-%j.out
#SBATCH --error=/home/denis93/seq-mods-vid-obj-detection/models/yolov9/models/mamba-yolo/slurm-%x-%j.err

set -eo pipefail

# set +eu around bashrc/conda: ~/.bashrc commonly returns non-zero somewhere in a
# non-interactive SLURM shell (e.g. an early-return guard for non-interactive
# shells), which under `set -e` kills the script before it even reaches module
# load -- exactly what happened on the first submit attempt (job FAILED in ~1s,
# both logs empty, confirmed via sacct). Same guard pattern already used
# elsewhere in this project's working sbatch scripts.
set +eu
source ~/.bashrc
module load CUDA/12.1.1
module load GCC/11.3.0
conda activate mambayolo
set -eu

# Same runtime-linking fix the setup script needed -- selective_scan_cuda_core
# dynamically links against libc10.so (torch's own lib/, not on the loader path
# by default) and libcudart.so.12 (shipped by the nvidia-cuda-runtime-cu12 pip
# package, not by the loaded CUDA module). Without this, Mamba-YOLO-T's SS2D
# blocks fail to import at model-build time, not at training time, so this is
# load-bearing for the run to start at all.
export LD_LIBRARY_PATH=/home/denis93/anaconda3/envs/mambayolo/lib/python3.11/site-packages/torch/lib:/home/denis93/anaconda3/envs/mambayolo/lib/python3.11/site-packages/nvidia/cuda_runtime/lib:$LD_LIBRARY_PATH

echo "conda env active: $CONDA_DEFAULT_ENV"
python -c "import torch, selective_scan_cuda_core; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), 'selective_scan OK')"

cd /home/denis93/seq-mods-vid-obj-detection/models/yolov9/models/mamba-yolo

# This is the REAL Mamba-YOLO-T (actual Mamba/SS2D blocks, HZAI-ZJNU's own
# vendored ultralytics fork) -- not our own GELAN/Hyena pipeline. Purpose: get
# a real, locally-trained reference number for Mamba-YOLO-T on our own data/
# recipe, rather than relying only on their paper-reported figures. Separate
# codebase, separate training entrypoint (mbyolo_train.py -> ultralytics.YOLO).
# --project train saves locally to models/mamba-yolo/train/<name>/ -- a
# DIFFERENT absolute path from models/yolov9/train/ despite the same relative
# dirname, so this can't collide with any GELAN/Hyena run's checkpoints.
#
# wandb: ultralytics' own wandb callback (ultralytics/utils/callbacks/wb.py)
# reads the project name straight from --project (wb.init(project=trainer.args.
# project, ...)), so using "train" here makes this land in the same wandb
# project as every other arm, no extra override needed. SETTINGS["wandb"]
# defaults to True; auth already works via the existing ~/.netrc entry for
# api.wandb.ai, shared across conda envs since it's at the user/home level.
#
# Recipe: their own paper defaults (300 epochs, SGD) carried over; batch size
# and workers scaled down from their 8-GPU defaults (batch 512, workers 128) to
# fit a single GPU, matching the batch-64 convention the rest of this project's
# arms use for a fair-ish comparison point. --amp matches the rest of the
# mambarecipe series too.
#
# mbyolo_train.py's own CLI has no --resume flag (checked its argparse directly --
# only --data/--config/--batch_size/--imgsz/--task/--device/--workers/--epochs/
# --optimizer/--amp/--project/--name/--half/--dnn exist). 72h is very unlikely to
# finish 300 epochs of full COCO -- every other mambarecipe arm in this project's
# series has needed at least one resume. ultralytics' own YOLO class does support
# resuming (YOLO(<last.pt>).train(resume=True)), so that's called directly here
# instead of going through the vendored CLI script for the resume branch.
#
# Ultralytics auto-increments the save dir on every FRESH invocation
# (exist_ok=False default) rather than reusing the base name -- confirmed: after
# two earlier crashes (fixed bugs, not real training failures), the run that
# actually trained ended up at train/mambayolo-t-300ep-cocofull-amp-b643/ (digit
# appended directly, no separator), not the unsuffixed base path. A fixed CKPT
# path would miss that and silently restart from scratch, losing real progress.
# Glob for ANY matching dir instead and resume from whichever has the most
# recently modified last.pt.
CKPT=$(ls -t train/mambayolo-t-300ep-cocofull-amp-b64*/weights/last.pt 2>/dev/null | head -1)
if [ -n "$CKPT" ] && [ -f "$CKPT" ]; then
  echo "Found existing checkpoint at $CKPT -- resuming"
  python -c "from ultralytics import YOLO; YOLO('$CKPT').train(resume=True)"
else
  echo "No existing checkpoint -- starting fresh"
  python mbyolo_train.py \
    --data ultralytics/cfg/datasets/coco_real.yaml \
    --config ultralytics/cfg/models/mamba-yolo/Mamba-YOLO-T.yaml \
    --batch_size 64 \
    --imgsz 640 \
    --task train \
    --device 0 \
    --workers 8 \
    --epochs 300 \
    --optimizer SGD \
    --amp \
    --project train \
    --name mambayolo-t-300ep-cocofull-amp-b64
fi
