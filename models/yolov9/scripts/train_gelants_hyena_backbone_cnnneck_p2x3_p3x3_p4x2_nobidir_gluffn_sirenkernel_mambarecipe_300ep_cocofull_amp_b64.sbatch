#!/bin/bash
#SBATCH --job-name=g300-hyena-backbone-cnnneck-p4x2-nobidir-gluffn-sirenkernel-mambarecipe-amp-b64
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

# Same Mamba-YOLO-matched recipe (hyp.scratch-mambamatch.yaml) as every other mambarecipe
# arm, model config is gelan-ts-hyena-backbone-cnnneck-p2x3-p3x3-p4x2-nobidir-gluffn-
# sirenkernel.yaml -- the MORE FAITHFUL Wessel-kernel-swap variant: bidirectional=False (one
# kernel path, matching their one global-conv path) and local_skip=False (matching their lack
# of a local residual), vs. the earlier bidirectional+local_skip variant
# (...-localskip-gluffn-sirenkernel-...) which kept our own bidirectional/fusion/local-skip
# machinery around their kernel. Both are being run deliberately as a bracketing pair: this
# one undershoots our own base's param count (5,994,083 vs 6,046,643, -0.87%), the other
# overshoots it (6,092,787, +0.76%) -- if our own kernel beats Wessel's in both directions,
# that's a stronger, more defensible result than either comparison alone, since it isn't an
# artifact of which side the small param gap happens to favor. siren_kernel's own settings
# (kernel_hidden=32, kernel_layers=3, kernel_emb=32, omega_0=10) are untouched either way --
# their real settings, not tuned to chase an exact param match. See HyenaBlock.__init__ and
# Hyena2DFilter._forward in hyena_model.py for the full rationale. Own run name/dir
# (...-nobidir-gluffn-sirenkernel-...) so this never touches or resumes any other run's
# checkpoint; starts fresh.
CKPT=train/gelan-ts-hyena-backbone-cnnneck-p2x3-p3x3-p4x2-nobidir-gluffn-sirenkernel-mambarecipe-300ep-cocofull-amp-b64/weights/last.pt
if [ -f "$CKPT" ]; then
  echo "Found existing checkpoint at $CKPT -- resuming"
  python train_backup.py --resume "$CKPT"
else
  echo "No existing checkpoint -- starting fresh"
  python train_backup.py \
    --cfg models/detect/gelan-ts-hyena-backbone-cnnneck-p2x3-p3x3-p4x2-nobidir-gluffn-sirenkernel.yaml \
    --data ../../data/coco/coco.yaml \
    --hyp ../../data/hyps/hyp.scratch-mambamatch.yaml \
    --epochs 300 --batch-size 64 --imgsz 640 \
    --min-items 0 --close-mosaic 10 \
    --device 0 --workers 8 \
    --name gelan-ts-hyena-backbone-cnnneck-p2x3-p3x3-p4x2-nobidir-gluffn-sirenkernel-mambarecipe-300ep-cocofull-amp-b64 \
    --project train --exist-ok \
    --amp
fi
