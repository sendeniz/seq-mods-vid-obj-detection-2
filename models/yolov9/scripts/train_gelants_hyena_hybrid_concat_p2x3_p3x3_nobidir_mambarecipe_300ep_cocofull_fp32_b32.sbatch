#!/bin/bash
#SBATCH --job-name=g300-hyena-p2x3-p3x3-nobidir-mambarecipe-fp32-b32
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

# Same model (gelan-ts-hyena-hybrid-concat-p2x3-p3x3-nobidir.yaml, 3/3/1/1
# stacking, bidirectional=False single-kernel baseline, now with post_fft_norm
# +post_fft_proj) and same Mamba-YOLO-matched recipe as the other mambarecipe
# runs, EXCEPT no --amp (full fp32 training throughout, not just the FFT/
# kernel-generation that's already explicitly forced to fp32 regardless of
# AMP) and --batch-size 32 instead of 64 (fp32 uses more GPU memory per
# sample than fp16, so the batch size is halved to fit).
#
# Diagnostic purpose: this exact config (single-kernel, bidirectional=False)
# has gone permanently NaN under --amp three separate times (see the config's
# own header comment / project history), at widely varying points (batch 0,
# epoch 11, epoch 15), despite GradScaler's non-finite-gradient skip and
# clip_grad_norm_(max_norm=10) already guarding every step, and despite two
# rounds of added stabilization (post_fft_norm, then +post_fft_proj) each
# only delaying -- not fixing -- the collapse. If this fp32-only run survives
# where the AMP runs didn't, that's strong direct evidence the root cause is
# specifically an fp16/autocast precision issue somewhere OUTSIDE the parts
# already explicitly forced to fp32 (fftconv2d, Hyena2DFilter.forward) --
# e.g. in_proj, short_conv, post_fft_proj, out_proj, channel_mix_ffn, or the
# loss computation itself. Own run name/dir so this never touches or resumes
# any other run's checkpoint; starts fresh.
CKPT=train/gelan-ts-hyena-hybrid-concat-p2x3-p3x3-nobidir-mambarecipe-300ep-cocofull-fp32-b32/weights/last.pt
if [ -f "$CKPT" ]; then
  echo "Found existing checkpoint at $CKPT -- resuming"
  python train_backup.py --resume "$CKPT"
else
  echo "No existing checkpoint -- starting fresh"
  python train_backup.py \
    --cfg models/detect/gelan-ts-hyena-hybrid-concat-p2x3-p3x3-nobidir.yaml \
    --data ../../data/coco/coco.yaml \
    --hyp ../../data/hyps/hyp.scratch-mambamatch.yaml \
    --epochs 300 --batch-size 32 --imgsz 640 \
    --min-items 0 --close-mosaic 10 \
    --device 0 --workers 8 \
    --name gelan-ts-hyena-hybrid-concat-p2x3-p3x3-nobidir-mambarecipe-300ep-cocofull-fp32-b32 \
    --project train --exist-ok
fi
