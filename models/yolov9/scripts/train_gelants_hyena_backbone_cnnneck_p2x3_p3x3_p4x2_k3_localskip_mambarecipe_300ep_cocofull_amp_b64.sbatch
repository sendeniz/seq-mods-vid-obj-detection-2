#!/bin/bash
#SBATCH --job-name=g300-hyena-backbone-cnnneck-p4x2-k3-localskip-mambarecipe-amp-b64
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

# Same model + same Mamba-YOLO-matched recipe (hyp.scratch-mambamatch.yaml) as
# train_gelants_hyena_backbone_cnnneck_p2x3_p3x3_p4x2_k3_mambarecipe_300ep_cocofull_amp_b64.sbatch,
# EXCEPT the model config is
# gelan-ts-hyena-backbone-cnnneck-p2x3-p3x3-p4x2-k3-localskip.yaml -- every Hyena2DFilter's
# short_conv gets its own residual (local_skip=True): y = y + LayerNorm(short_conv(y)), with
# LayerNorm's own affine weight (gamma) zero-init so the added branch contributes nothing at
# init. Matches Mamba-YOLO-T's LSBlock having an inner residual around its own local-conv
# stage that our short_conv previously lacked -- see HyenaBlock.__init__ in hyena_model.py for
# the full rationale (why LayerNorm not BatchNorm, why zero-init the norm's gamma rather than
# short_conv's own weights, and the verified "branch contributes nothing at init, gate
# unfreezes on step 2" property). +4,000 params vs the k3 baseline (6,119,389 vs 6,115,389,
# +0.065%) -- isolates local_skip as the single changed variable.
# Own run name/dir (...-p4x2-k3-localskip-...) so this never touches or resumes any other
# run's checkpoint; starts fresh.
CKPT=train/gelan-ts-hyena-backbone-cnnneck-p2x3-p3x3-p4x2-k3-localskip-mambarecipe-300ep-cocofull-amp-b64/weights/last.pt
if [ -f "$CKPT" ]; then
  echo "Found existing checkpoint at $CKPT -- resuming"
  python train_backup.py --resume "$CKPT"
else
  echo "No existing checkpoint -- starting fresh"
  python train_backup.py \
    --cfg models/detect/gelan-ts-hyena-backbone-cnnneck-p2x3-p3x3-p4x2-k3-localskip.yaml \
    --data ../../data/coco/coco.yaml \
    --hyp ../../data/hyps/hyp.scratch-mambamatch.yaml \
    --epochs 300 --batch-size 64 --imgsz 640 \
    --min-items 0 --close-mosaic 10 \
    --device 0 --workers 8 \
    --name gelan-ts-hyena-backbone-cnnneck-p2x3-p3x3-p4x2-k3-localskip-mambarecipe-300ep-cocofull-amp-b64 \
    --project train --exist-ok \
    --amp
fi
