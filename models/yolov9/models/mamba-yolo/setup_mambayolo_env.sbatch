#!/bin/bash
#SBATCH --job-name=setup-mambayolo-env
#SBATCH --account=aglandgraf
#SBATCH --partition=scavenger
#SBATCH --qos=standard
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=/home/denis93/seq-mods-vid-obj-detection/models/yolov9/models/mamba-yolo/setup_mambayolo-%j.out
#SBATCH --error=/home/denis93/seq-mods-vid-obj-detection/models/yolov9/models/mamba-yolo/setup_mambayolo-%j.err

set -x

source ~/.bashrc
module load CUDA/12.1.1
# The system default g++ (8.5.0, Red Hat) fails to compile PyTorch 2.3's C++
# headers: a known constexpr-overflow incompatibility in c10/core/DispatchKeySet.h
# between older GCC 8.x and newer torch versions (confirmed via the actual build
# log -- "error: overflow in constant expression [-fpermissive]" while building
# selective_scan's CUDA extension). GCC 11.3.0 is a well-tested version for
# PyTorch 2.x C++/CUDA extension builds; load it to override g++ for this build.
module load GCC/11.3.0
conda activate mambayolo

# Idempotent: pip install is safe to re-run, skips/upgrades as needed. If torch is
# already correctly installed this is fast; if the previous attempt was killed
# mid-install, this repairs it.
pip install torch==2.3.0 torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
pip install seaborn thop timm einops wandb

cd /home/denis93/seq-mods-vid-obj-detection/models/yolov9/models/mamba-yolo

python -c "import selective_scan_cuda_core" 2>/dev/null
if [ $? -ne 0 ]; then
  echo "Building selective_scan CUDA extension..."
  # --no-build-isolation: the extension's setup.py imports torch at build time
  # (via torch.utils.cpp_extension) -- pip's default isolated build env doesn't
  # see the already-installed torch unless isolation is disabled. Confirmed via
  # the actual build log from the first attempt: "ModuleNotFoundError: No module
  # named 'torch'" during "Getting requirements to build editable", despite torch
  # being correctly installed in the env the whole time.
  cd selective_scan && pip install --no-build-isolation . && cd ..
else
  echo "selective_scan_cuda_core already importable, skipping build."
fi

pip install --no-build-isolation -v -e .

# The compiled selective_scan_cuda_core extension dynamically links against
# libc10.so (PyTorch's C++ runtime, under torch's own lib/ dir) and
# libcudart.so.12 (CUDA runtime, shipped by the nvidia-cuda-runtime-cu12 pip
# package rather than the loaded CUDA module) -- neither is on the loader path
# by default. ANY script that imports selective_scan_cuda_core (including the
# real training run, not just this setup script) needs this same export first.
export LD_LIBRARY_PATH=/home/denis93/anaconda3/envs/mambayolo/lib/python3.11/site-packages/torch/lib:/home/denis93/anaconda3/envs/mambayolo/lib/python3.11/site-packages/nvidia/cuda_runtime/lib:$LD_LIBRARY_PATH

echo "MAMBAYOLO_SETUP_DONE"
python -c "import torch; print('torch', torch.__version__, torch.version.cuda, 'cuda available:', torch.cuda.is_available())"
python -c "import selective_scan_cuda_core; print('selective_scan_cuda_core import OK')"
