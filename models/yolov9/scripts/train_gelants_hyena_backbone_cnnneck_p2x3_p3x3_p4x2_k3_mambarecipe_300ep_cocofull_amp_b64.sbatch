#!/bin/bash
#SBATCH --job-name=g300-hyena-backbone-cnnneck-p4x2-k3-mambarecipe-amp-b64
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

# Same Mamba-YOLO-matched recipe (hyp.scratch-mambamatch.yaml) as the other
# mambarecipe runs, model config is
# gelan-ts-hyena-backbone-cnnneck-p2x3-p3x3-p4x2-k3.yaml: Hyena ONLY in the
# backbone (3/3/2/1 stacking), plain CNN (RepNCSPELAN4, no Hyena) in the
# neck, n_kernels=3 at every backbone Hyena site. 6,115,389 params, verified
# via real instantiation (-0.27% vs Mamba-YOLO-T's 6,131,704) -- the
# tightest param-budget match found across this whole "does neck-Hyena
# matter" ablation family. Tests whether removing Hyena from the neck and
# reinvesting that capacity into deeper backbone stacking + more kernels is
# competitive with the full hybrid (Hyena in both backbone and neck). Uses
# bi_fusion='concat' at n_kernels=3 -- includes the fftconv2d fp16-downcast-
# overflow fix (see that function's docstring in hyena_model.py) that
# resolved the earlier n_kernels=3 AMP collapse. Own run name/dir so this
# never touches or resumes any other run's checkpoint; starts fresh.
CKPT=train/gelan-ts-hyena-backbone-cnnneck-p2x3-p3x3-p4x2-k3-mambarecipe-300ep-cocofull-amp-b64/weights/last.pt
if [ -f "$CKPT" ]; then
  echo "Found existing checkpoint at $CKPT -- resuming"
  python train_backup.py --resume "$CKPT"
else
  echo "No existing checkpoint -- starting fresh"
  python train_backup.py \
    --cfg models/detect/gelan-ts-hyena-backbone-cnnneck-p2x3-p3x3-p4x2-k3.yaml \
    --data ../../data/coco/coco.yaml \
    --hyp ../../data/hyps/hyp.scratch-mambamatch.yaml \
    --epochs 300 --batch-size 64 --imgsz 640 \
    --min-items 0 --close-mosaic 10 \
    --device 0 --workers 8 \
    --name gelan-ts-hyena-backbone-cnnneck-p2x3-p3x3-p4x2-k3-mambarecipe-300ep-cocofull-amp-b64 \
    --project train --exist-ok \
    --amp
fi
