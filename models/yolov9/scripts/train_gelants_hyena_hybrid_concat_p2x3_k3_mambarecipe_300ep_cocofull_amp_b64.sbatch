#!/bin/bash
#SBATCH --job-name=g300-hyena-hybrid-p2x3-k3-mambarecipe-amp-b64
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
# train_gelants_hyena_hybrid_concat_p2x3_300ep_cocofull_amp_b64.sbatch (our
# current best, 3/1/1/1 stacking, bidirectional=True, bi_fusion='concat'),
# EXCEPT the model config is gelan-ts-hyena-hybrid-concat-p2x3-k3.yaml, which
# additionally sets n_kernels=3 at every Hyena site (3-kernel stack instead
# of the usual 2-kernel bidirectional fwd/bwd pair -- same concat fusion
# mechanism, just one more independent Hyena2DFilter kernel combined via the
# same fuse_norm+fuse_bi as always, generalized via n_kernels). 6,178,719
# params, verified via real instantiation (+116,544 vs the 2-kernel
# baseline's 6,062,175). Uses bi_fusion='concat', already proven stable
# across a full 300-epoch AMP run at n_kernels=2 -- no reason to expect the
# single-kernel/add-fusion instability here. Own run name/dir so this never
# touches or resumes any other run's checkpoint; starts fresh.
CKPT=train/gelan-ts-hyena-hybrid-concat-p2x3-k3-mambarecipe-300ep-cocofull-amp-b64/weights/last.pt
if [ -f "$CKPT" ]; then
  echo "Found existing checkpoint at $CKPT -- resuming"
  python train_backup.py --resume "$CKPT"
else
  echo "No existing checkpoint -- starting fresh"
  python train_backup.py \
    --cfg models/detect/gelan-ts-hyena-hybrid-concat-p2x3-k3.yaml \
    --data ../../data/coco/coco.yaml \
    --hyp ../../data/hyps/hyp.scratch-mambamatch.yaml \
    --epochs 300 --batch-size 64 --imgsz 640 \
    --min-items 0 --close-mosaic 10 \
    --device 0 --workers 8 \
    --name gelan-ts-hyena-hybrid-concat-p2x3-k3-mambarecipe-300ep-cocofull-amp-b64 \
    --project train --exist-ok \
    --amp
fi
