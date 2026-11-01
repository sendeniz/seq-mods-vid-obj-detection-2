#!/bin/bash
#SBATCH --job-name=g300-hyena-backbone-cnnneck-p4x2-localskip-gluffn-mambarecipe-amp-b64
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
# train_gelants_hyena_backbone_cnnneck_p2x3_p3x3_p4x2_localskip_mambarecipe_300ep_cocofull_amp_b64.sbatch,
# EXCEPT the model config is
# gelan-ts-hyena-backbone-cnnneck-p2x3-p3x3-p4x2-localskip-gluffn.yaml -- every HyenaBlock's
# channel_mix_ffn is also upgraded to glu_ffn=True: pure SwiGLU (Shazeer 2020, "GLU Variants
# Improve Transformer") -- fc1 -> split (a,v) -> SiLU(a)*v gates v -> fc2 -- instead of the
# plain Conv1x1->GELU->Conv1x1 MLP it replaces. Deliberately does NOT include the depthwise
# conv Mamba-YOLO-T's own RGBlock bundles into its gate (dwconv(a)+a before gating) -- that's
# a separate ingredient on top of GLU, not part of GLU itself, and bundling it in would
# confound two variables in one flag. hidden width uses the standard SwiGLU param-matching
# ratio so it lands at roughly the same param budget as the plain FFN (both linear layers
# alone reduce to ~8*c1^2) -- see HyenaBlock.__init__ in hyena_model.py for the full
# rationale. local_skip stays True everywhere (same as the base), so this isolates glu_ffn
# as the single additional changed variable. +486 params vs the local_skip-only baseline
# (6,046,643 vs 6,046,157, +0.008%) -- effectively free now that the dwconv is gone.
# Own run name/dir (...-p4x2-localskip-gluffn-...) so this never touches or resumes any
# other run's checkpoint; starts fresh.
CKPT=train/gelan-ts-hyena-backbone-cnnneck-p2x3-p3x3-p4x2-localskip-gluffn-mambarecipe-300ep-cocofull-amp-b64/weights/last.pt
if [ -f "$CKPT" ]; then
  echo "Found existing checkpoint at $CKPT -- resuming"
  python train_backup.py --resume "$CKPT"
else
  echo "No existing checkpoint -- starting fresh"
  python train_backup.py \
    --cfg models/detect/gelan-ts-hyena-backbone-cnnneck-p2x3-p3x3-p4x2-localskip-gluffn.yaml \
    --data ../../data/coco/coco.yaml \
    --hyp ../../data/hyps/hyp.scratch-mambamatch.yaml \
    --epochs 300 --batch-size 64 --imgsz 640 \
    --min-items 0 --close-mosaic 10 \
    --device 0 --workers 8 \
    --name gelan-ts-hyena-backbone-cnnneck-p2x3-p3x3-p4x2-localskip-gluffn-mambarecipe-300ep-cocofull-amp-b64 \
    --project train --exist-ok \
    --amp
fi
