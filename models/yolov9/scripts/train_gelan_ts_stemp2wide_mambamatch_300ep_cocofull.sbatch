#!/bin/bash
#SBATCH --job-name=gelan-ts-stemp2wide-mambamatch-300ep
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

# gelan-ts-stemp2wide (5.74M params, stem+P2 widened to gelan-s widths --
# currently the strongest gelan-ts architecture variant at matched epoch,
# confirmed via epoch-221 same-point comparison: 0.39326 vs 0.3843/0.384
# mAP@0.5:0.95 for base/stemwide) combined with the Mamba-YOLO-matched
# augmentation config (hyp.scratch-high-mambamatch.yaml: scale 0.9->0.5,
# mixup 0.15->0.0, copy_paste 0.3->0.0) plus --close-mosaic 10. Tests
# whether the best architecture AND matched augmentation together close the
# gap to Mamba-YOLO-T's 44.5 AP.
CKPT=train/gelan-ts-stemp2wide-mambamatch-300ep-cocofull/weights/last.pt
if [ -f "$CKPT" ]; then
  echo "Found existing checkpoint at $CKPT -- resuming"
  python train_backup.py --resume "$CKPT"
else
  echo "No existing checkpoint -- starting fresh"
  python train_backup.py \
    --cfg models/detect/gelan-ts-stemp2wide.yaml \
    --data ../../data/coco/coco.yaml \
    --hyp ../../data/hyps/hyp.scratch-high-mambamatch.yaml \
    --epochs 300 --batch-size 32 --imgsz 640 \
    --device 0 --workers 8 --close-mosaic 10 \
    --name gelan-ts-stemp2wide-mambamatch-300ep-cocofull \
    --project train
fi
