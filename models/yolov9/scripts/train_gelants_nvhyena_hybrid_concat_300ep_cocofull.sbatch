#!/bin/bash
#SBATCH --job-name=gelants-nvhyena-hybrid-concat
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

# Full COCO, 300 epochs. The nvSubquadratic HyenaND operator (Wessels et al., arXiv 2607.19378; vendored in
# models/nvsubquadratic, see VENDORED.md) in the same dual-path slot as gelan-ts-hyena-hybrid-concat: identical
# topology, Mamba-YOLO-T widths (P2=32/P3=64/P4=128/P5=256), CNN cascades, fuse gate and concat aggregation; only
# the Hyena block is replaced by NVHyenaBlock -- their operator with its learnable Gaussian window (their v5
# patch-size-sweep setting: SIREN kernel hidden 32 / 3 layers / embedding 32 / omega_0 10, GaussianModulationND
# min_attenuation_at_step 0.1 / max_attenuation_at_limit 0.95 / init_extent 1.0 / direct), static variant (no
# FiLM/register conditioning -- needs a class-token/register layout a conv feature map lacks), deployed as their
# ViT-5 block does (RMSNorm -> QKV mixer -> LayerScale 1e-4 -> residual, RMSNorm -> 4x GELU MLP -> LayerScale ->
# residual), minus the ViT-only parts (class token, registers, stochastic depth). Pure-PyTorch FFT backend
# (their torch_fft); their CUDA subq_ops backend is not used. FFT convs upcast to float32 internally (AMP-safe).
#
# Params: 5,887,893 (-2.4% vs our hybrid's 6,031,381; -1.3% vs the reference HyenaND hybrid's 5,962,917; -4.0% vs
# Mamba-YOLO-T's 6,131,704).
#
# Verified on CPU before submitting: model build + param count, a full forward + backward at 640x640, zero dead
# parameters, optimizer covers every trainable parameter, forward at rectangular / off-build sizes (448x672,
# 42x28, 56x84 feature maps). NOT yet run on GPU/AMP -- check the first epoch's log for errors.
#
# Training settings are IDENTICAL to train_gelants_hyena_hybrid_concat_300ep_cocofull.sbatch (regime A:
# hyp.scratch-high, no close-mosaic, batch 32, imgsz 640, SGD, 300 epochs), so it is directly comparable to our
# hybrid, the reference-HyenaND hybrid and the CNN controls; NOT comparable to the *-mambamatch runs (regime B).
CKPT=train/gelan-ts-nvhyena-hybrid-concat-300ep-cocofull/weights/last.pt
if [ -f "$CKPT" ]; then
  echo "Found existing checkpoint at $CKPT -- resuming"
  python train_backup.py --resume "$CKPT"
else
  echo "No existing checkpoint -- starting fresh"
  python train_backup.py \
    --cfg models/detect/gelan-ts-nvhyena-hybrid-concat.yaml \
    --data ../../data/coco/coco.yaml \
    --hyp ../../data/hyps/hyp.scratch-high.yaml \
    --epochs 300 --batch-size 32 --imgsz 640 \
    --device 0 --workers 8 \
    --name gelan-ts-nvhyena-hybrid-concat-300ep-cocofull \
    --project train
fi
