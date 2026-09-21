#!/bin/bash
#SBATCH --job-name=cnnreplace-persite-seed1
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

# Passenger-check control for the hybrid ADD result (0.36522, 2-seed avg, 8,484,816
# params). cv1/cv2/cv3/cv4 are byte-identical to stock RepNCSPELAN4/ELAN1 at every
# site -- nothing widened, nothing removed. cv_hyena's exact slot is replaced by
# cv_replace = RepNCSP(c,c,n=1,e,shortcut=False), a plain local-conv block wrapped in
# exactly ONE outer residual (matching HyenaBlock's residual COUNT, not just its
# presence -- shortcut=False disables RepNBottleneck's own internal skips). n is fixed
# at 1 across every site (P2-P5), matching HyenaBlock's own kernel_order=1 uniformity --
# capacity varies by width (e) alone at both sides, not by composition depth.
#
# No prenorm, deliberately: HyenaBlock's prenorm compensates for fftconv2d having zero
# internal normalization; RepNCSP already normalizes (BatchNorm) at every layer, the
# native GELAN convention used by ELAN1/RepNCSPELAN4/SPPELAN throughout, none of which
# prenorm either. Both cv_hyena and cv_replace receive the identical already-BN'd y[1].
#
# No second FFN sublayer: HyenaBlock needs channel_mix_ffn because fftconv2d is
# per-channel/depthwise and cannot cross-mix channels on its own (same reason
# Mamba-YOLO's SS2D needs RGBlock right after it). RepNCSP is dense throughout and
# already channel-mixes at every layer, same as cv2/cv3 (the untouched original CNN
# branch), which never got a separate FFN sublayer either.
#
# fuse_gate kept real and identical to the hybrid's own -- it gates the merged concat
# regardless of what produced each stream, so it isn't Hyena-specific. Per-site target
# was cv_hyena's own cost ONLY (not cv_hyena+fuse_gate -- fuse_gate is separately,
# identically present in both arms, so folding its cost into cv_replace's target would
# double-pay for it; this bug was caught by a first build landing +1.71% over budget
# and fixed).
#
# Params: 8,498,088 vs hybrid ADD's 8,484,816 (+0.16%). Full-model verified: every
# trainable tensor gets a nonzero gradient, zero missing from the optimizer, only the
# stock frozen DFL weight (16 elems, expected in every YOLOv9 config) is non-trainable.
#
# Two outcomes: control meaningfully below 0.36522 -> real evidence Hyena does
# something a same-budget same-structure local conv can't. Control matches or beats
# 0.36522 -> the hybrid's gain was explainable by adding any second branch of that
# size, not specifically a Hyena one.
CKPT=train/gelan-s-cnnreplace-persite-100ep-cocosmall-seed1/weights/last.pt
if [ -f "$CKPT" ]; then
  echo "Found existing checkpoint at $CKPT -- resuming"
  python train_backup.py --resume "$CKPT"
else
  echo "No existing checkpoint -- starting fresh"
  python train_backup.py \
    --cfg models/detect/gelan-s-cnnreplace-persite.yaml \
    --data ../../data/coco/coco_small.yaml \
    --hyp ../../data/hyps/hyp.scratch-high.yaml \
    --epochs 100 --batch-size 32 --imgsz 640 \
    --device 0 --workers 8 --seed 1 \
    --name gelan-s-cnnreplace-persite-100ep-cocosmall-seed1 \
    --project train
fi
