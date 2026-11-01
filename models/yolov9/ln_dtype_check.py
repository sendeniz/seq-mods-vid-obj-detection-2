import torch
import torch.nn as nn

device = 'cuda'
print('torch version:', torch.__version__, 'cuda:', torch.version.cuda)
for C in (32, 64, 256, 512):
    ln = nn.LayerNorm(C).to(device)
    x = torch.randn(2, 20, 20, C, device=device)
    with torch.cuda.amp.autocast(True):
        out = ln(x)
    print(f'C={C}: input dtype={x.dtype}, LayerNorm output dtype under autocast={out.dtype}')

conv = nn.Conv2d(64, 64, kernel_size=1).to(device)
xc = torch.randn(2, 64, 8, 8, device=device)
with torch.cuda.amp.autocast(True):
    outc = conv(xc)
print(f'Conv2d output dtype under autocast={outc.dtype}')

# real outlier-sensitivity test: one extreme channel value, narrow vs wide group, actual half() tensors
for C in (32, 256):
    ln_half = nn.LayerNorm(C).to(device).half()
    x_half = torch.randn(2, 20, 20, C, device=device).half()
    x_half[..., 0] = 1e4  # one extreme outlier channel
    out_half = ln_half(x_half)
    print(f'half-precision LayerNorm, C={C}, one outlier=1e4: output nan={torch.isnan(out_half).any().item()} '
          f'inf={torch.isinf(out_half).any().item()} max_abs={out_half.abs().max().item()}')

# same test but under autocast (fp32 weights, fp16 input) instead of true .half() module
for C in (32, 256):
    ln_ac = nn.LayerNorm(C).to(device)
    x_ac = torch.randn(2, 20, 20, C, device=device).half()
    x_ac[..., 0] = 1e4
    with torch.cuda.amp.autocast(True):
        out_ac = ln_ac(x_ac)
    print(f'autocast LayerNorm, C={C}, one outlier=1e4, input dtype={x_ac.dtype}: output dtype={out_ac.dtype} '
          f'nan={torch.isnan(out_ac).any().item()} inf={torch.isinf(out_ac).any().item()} max_abs={out_ac.abs().float().max().item()}')
