#!/bin/bash
#SBATCH --job-name=g500-hyena-hybrid-amp-b64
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

# BATCH-64 SPEED TRIAL of the AMP hybrid: identical to train_gelants_hyena_hybrid_concat_500ep_cocofull_amp.sbatch except
# --batch-size 64 and its own run name (...-cocofull-amp-b64), so it never resumes the batch-32 checkpoint. At batch 64 the trainer
# does no gradient accumulation (accumulate = round(64/64) = 1): the optimizer update is still computed from 64 images, the number of
# optimizer steps per epoch (~1849), the weight decay (5e-4) and the EMA update rate are unchanged; only the BatchNorm batch (64 vs 32)
# and the per-iteration overhead differ. Expect roughly 50 GB of GPU memory in AMP (batch 32 reserved ~27 GB).
# COMPARE with the batch-32 AMP run (job 26511424, cancelled after 3 epochs, ~17 min/epoch at ~3.6 it/s = ~116 images/s):
# read the epoch time / it/s in the progress bar and multiply it/s by 64 to get images/s. Keep it running or cancel it as you like;
# if batch 64 is adopted, all five arms must use it.
#
# MIXED-PRECISION (fp16 AMP) TEST RUN of 1): same model and recipe as train_gelants_hyena_hybrid_concat_500ep_cocofull.sbatch,
# plus --amp. The Hyena FFT convolution and kernel generator run in float32 inside the model (hyena_model.py), everything
# else in fp16; validation stays fp32. Separate run name (...-cocofull-amp) so the fp32 run and this one never share a
# folder or wandb run. Watch: wandb losses for NaN/spikes, and the per-epoch log line "AMP: epoch N grad scale X,
# skipped optimizer steps K" in the .err log (a few skipped steps in epoch 0 are normal; a collapsing scale is not).
#
# 1) Our dual-path Hyena hybrid (our HyenaBlock in every backbone and neck block, concat aggregation) -- the current best model.
# Params: 6,031,381.
#
# RECIPE (all five 500-epoch runs share it): the official YOLOv9/GELAN training recipe from the YOLOv9 README --
# hyp.scratch-high.yaml, 500 epochs, --close-mosaic 15, --min-items 0, from scratch, image size 640, single GPU
# batch 32 (the README's single-GPU GELAN batch), SGD (the trainer's default; the README command does not set it).
# Full COCO (coco.yaml, 118,287 train / 5,000 val images). Widths are Mamba-YOLO-T's (P2=32/P3=64/P4=128/P5=256),
# not the official gelan-t widths.
#
# 500 epochs take about 5.7 days on one H100 at the speeds measured on g016, more than the 72 h partition limit, so the
# job will be killed at the limit: resubmit this same script and it resumes from weights/last.pt (see below).
CKPT=train/gelan-ts-hyena-hybrid-concat-500ep-cocofull-amp-b64/weights/last.pt
if [ -f "$CKPT" ]; then
  echo "Found existing checkpoint at $CKPT -- resuming"
  python train_backup.py --resume "$CKPT"
else
  echo "No existing checkpoint -- starting fresh"
  python train_backup.py \
    --cfg models/detect/gelan-ts-hyena-hybrid-concat.yaml \
    --data ../../data/coco/coco.yaml \
    --hyp ../../data/hyps/hyp.scratch-high.yaml \
    --epochs 500 --batch-size 64 --imgsz 640 \
    --min-items 0 --close-mosaic 15 \
    --device 0 --workers 8 \
    --name gelan-ts-hyena-hybrid-concat-500ep-cocofull-amp-b64 \
    --project train --exist-ok \
    --amp
fi
