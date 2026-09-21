#!/bin/bash
#SBATCH --job-name=test-amp-hyena-check
#SBATCH --account=aglandgraf
#SBATCH --partition=scavenger
#SBATCH --qos=standard
#SBATCH --nodelist=g016
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:10:00
#SBATCH --output=slurm-%x-%j.out
#SBATCH --error=slurm-%x-%j.err

set -eo pipefail

set +eu
source ~/.bashrc
conda activate seq-obj
set -eu

echo "conda env active: $CONDA_DEFAULT_ENV"

cd /home/denis93/seq-mods-vid-obj-detection/models/yolov9

python -c "
import torch
from models.hyena_model import HyenaBlock

device = torch.device('cuda')
torch.manual_seed(0)

for stage_name, c1, img_size in [('P2', 64, 160), ('P5', 256, 20)]:
    print(f'--- {stage_name}: c1={c1}, img_size={img_size} ---')
    blk = HyenaBlock(c1=c1, img_size=img_size, filter_order=16, bands=1, kernel_layers=3,
                      bidirectional=True, w=1, use_pe=False, use_gate=True, bi_fusion='concat',
                      use_d_skip=True, learnable_pe=False, use_channel_mix_ffn=True,
                      kernel_order=1, gate_order=2).to(device)
    x = torch.randn(2, c1, img_size, img_size, device=device, requires_grad=True)

    with torch.cuda.amp.autocast(enabled=True):
        out = blk(x)
        loss = out.sum()

    print('  output dtype:', out.dtype)
    print('  output has NaN:', torch.isnan(out).any().item())
    print('  output has Inf:', torch.isinf(out).any().item())

    scaler = torch.cuda.amp.GradScaler()
    scaler.scale(loss).backward()

    grad_nan = any(p.grad is not None and torch.isnan(p.grad).any().item() for p in blk.parameters())
    grad_inf = any(p.grad is not None and torch.isinf(p.grad).any().item() for p in blk.parameters())
    print('  any grad NaN:', grad_nan)
    print('  any grad Inf:', grad_inf)
print()
print('DONE')
"
