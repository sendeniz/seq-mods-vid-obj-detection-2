#!/bin/bash
#SBATCH --job-name=g300-hyena-hybrid-p2x3-learnoffset-mambarecipe-amp-b64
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
# train_gelants_hyena_hybrid_concat_p2x3_300ep_cocofull_amp_b64.sbatch (our current
# best model), EXCEPT the model config is
# gelan-ts-hyena-hybrid-concat-p2x3-learnoffset.yaml -- every Hyena2DFilter has
# learnable_offset=True, adding one learnable (tanh-bounded, zero-init) scalar pair
# per filter instance that lets the decay's centre shift away from the kernel's own
# pixel instead of always being anchored there. +40 params vs baseline (6,062,215 vs
# 6,062,175, +0.0007%) -- isolates this single change, see that config's own header
# comment and Hyena2DFilter.__init__ in hyena_model.py for the full rationale.
# Own run name/dir (...-p2x3-learnoffset-...) so this never touches or resumes any
# other run's checkpoint; starts fresh.
CKPT=train/gelan-ts-hyena-hybrid-concat-p2x3-learnoffset-mambarecipe-300ep-cocofull-amp-b64/weights/last.pt
if [ -f "$CKPT" ]; then
  echo "Found existing checkpoint at $CKPT -- resuming"
  python train_backup.py --resume "$CKPT"
else
  echo "No existing checkpoint -- starting fresh"
  python train_backup.py \
    --cfg models/detect/gelan-ts-hyena-hybrid-concat-p2x3-learnoffset.yaml \
    --data ../../data/coco/coco.yaml \
    --hyp ../../data/hyps/hyp.scratch-mambamatch.yaml \
    --epochs 300 --batch-size 64 --imgsz 640 \
    --min-items 0 --close-mosaic 10 \
    --device 0 --workers 8 \
    --name gelan-ts-hyena-hybrid-concat-p2x3-learnoffset-mambarecipe-300ep-cocofull-amp-b64 \
    --project train --exist-ok \
    --amp
fi
