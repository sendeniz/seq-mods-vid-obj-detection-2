#!/bin/bash
#SBATCH --job-name=g300-hyena-backbone-cnnneck-p4x2-localskip-gluffn-sirenkernel-mambarecipe-amp-b64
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
# train_gelants_hyena_backbone_cnnneck_p2x3_p3x3_p4x2_localskip_gluffn_mambarecipe_300ep_cocofull_amp_b64.sbatch
# (our current best architecture: local_skip + glu_ffn both True), EXCEPT the model config is
# gelan-ts-hyena-backbone-cnnneck-p2x3-p3x3-p4x2-localskip-gluffn-sirenkernel.yaml -- every
# Hyena2DFilter's kernel generator is replaced with Wessel et al.'s real SIRENKernelND
# (siren_kernel=True, vendored unmodified, their own real settings: hidden=32, 3 layers,
# embedding=32, omega_0=10, matching NVHyenaBlock's own defaults). This is the surgical,
# single-variable kernel-generator swap, NOT a whole-block swap: our own gating,
# short_conv+local_skip, channel_mix_ffn/glu_ffn, LayerNorm convention, D-skip, and
# fftconv2d all stay exactly ours -- only the function mapping position -> kernel weight
# changes. local_skip and glu_ffn stay True (same as our current best), deliberately NOT
# disabled for this comparison -- see HyenaBlock.__init__ and Hyena2DFilter._forward in
# hyena_model.py for the full rationale. Answers the one specific open question "is our
# kernel better than Wessel's" (we already know it beats Zimmerman's separable HyenaND at
# the architecture level; Wessel's may also be full-rank, so that result doesn't carry over
# automatically). +46,144 params vs the local_skip+glu_ffn baseline (6,092,787 vs 6,046,643,
# +0.76%) -- their kernel-generating MLP is both wider (32 vs our 16) and deeper (3 vs our 2
# layers). Own run name/dir (...-sirenkernel-...) so this never touches or resumes any other
# run's checkpoint; starts fresh.
CKPT=train/gelan-ts-hyena-backbone-cnnneck-p2x3-p3x3-p4x2-localskip-gluffn-sirenkernel-mambarecipe-300ep-cocofull-amp-b64/weights/last.pt
if [ -f "$CKPT" ]; then
  echo "Found existing checkpoint at $CKPT -- resuming"
  python train_backup.py --resume "$CKPT"
else
  echo "No existing checkpoint -- starting fresh"
  python train_backup.py \
    --cfg models/detect/gelan-ts-hyena-backbone-cnnneck-p2x3-p3x3-p4x2-localskip-gluffn-sirenkernel.yaml \
    --data ../../data/coco/coco.yaml \
    --hyp ../../data/hyps/hyp.scratch-mambamatch.yaml \
    --epochs 300 --batch-size 64 --imgsz 640 \
    --min-items 0 --close-mosaic 10 \
    --device 0 --workers 8 \
    --name gelan-ts-hyena-backbone-cnnneck-p2x3-p3x3-p4x2-localskip-gluffn-sirenkernel-mambarecipe-300ep-cocofull-amp-b64 \
    --project train --exist-ok \
    --amp
fi
