#!/bin/bash
set -e
set -x

source ~/.bashrc
module load CUDA/12.1.1

conda create -n mambayolo -y python=3.11
source activate mambayolo

pip install torch==2.3.0 torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
pip install seaborn thop timm einops

cd /home/denis93/seq-mods-vid-obj-detection/models/yolov9/models/mamba-yolo
cd selective_scan && pip install . && cd ..
pip install -v -e .

echo "MAMBAYOLO_SETUP_DONE"
python -c "import torch; print('torch', torch.__version__, torch.version.cuda)"
python -c "import selective_scan_cuda_core; print('selective_scan_cuda_core import OK')"
