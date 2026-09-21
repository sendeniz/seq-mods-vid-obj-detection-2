"""Mixed-precision (fp16 AMP) stability test for our Hyena hybrid.

Trains the same model for a few hundred/thousand steps under four precision modes and reports, per mode, whether
anything went non-finite. Nothing in the repository is changed: the two float32 "wrappers" are applied here, in
this script only, by replacing functions of models.hyena_model at run time.

  fp32              what the 500-epoch runs use now (autocast off)                                   -> reference
  amp_unpatched     fp16 autocast, code exactly as it is today                                       -> expected to fail
  amp_fft32         fp16 autocast, but fftconv2d casts u and the kernel to float32 for the FFT,
                    does rfft2 / multiply / irfft2 in float32, casts the result back
  amp_fft32_kernel32  as amp_fft32, and the kernel generator (Hyena2DFilter: sine-MLP, decay) also
                    runs with autocast disabled, i.e. fully in float32

NOTE (after the wrappers were moved into models/hyena_model.py): fftconv2d and Hyena2DFilter.forward now run in
float32 by themselves, so 'amp_unpatched' here is the real training AMP path and the *_fft32 modes add a second,
harmless layer of the same wrapper. Only the crash observed in the first test (before the move) needs the old code.

Training loop mirrors train_backup.py (SGD, 3-group optimizer, warmup, GradScaler, clip_grad_norm 10, loss inside
autocast) but with a compressed warmup (--warmup steps, default 200) so the learning rate reaches its full value
early: the test is harsher than real training on purpose. It counts, per mode:
  bad_loss   steps whose loss was not finite
  bad_grad   steps whose gradient norm (after unscaling) was not finite (under AMP the GradScaler skips these)
  params_finite  whether every parameter is finite at the end
and reports throughput and peak GPU memory. A crash (e.g. cuFFT / ComplexHalf error) is caught and reported.

Usage (from models/yolov9):
  python scripts/test_amp_fft_nan.py --data ../../data/coco/coco_small.yaml --device 0 --batch 16 --steps 1200
  python scripts/test_amp_fft_nan.py --synthetic --device cpu --batch 1 --steps 2 --modes fp32   # plumbing check
Prints one 'RESULT ...' line per mode.
"""
import argparse, os, sys, time
sys.path.insert(0, os.getcwd())
import numpy as np
import torch
import yaml

import models.hyena_model as HM
from models.yolo import Model
from utils.general import init_seeds
from utils.loss_tal import ComputeLoss
from utils.torch_utils import select_device, smart_optimizer

ap = argparse.ArgumentParser()
ap.add_argument('--cfg', default='models/detect/gelan-ts-hyena-hybrid-concat.yaml')
ap.add_argument('--data', default='../../data/coco/coco_small.yaml')
ap.add_argument('--hyp', default='../../data/hyps/hyp.scratch-high.yaml')
ap.add_argument('--device', default='0')
ap.add_argument('--batch', type=int, default=16)
ap.add_argument('--imgsz', type=int, default=640)
ap.add_argument('--steps', type=int, default=1200)
ap.add_argument('--warmup', type=int, default=200, help='compressed warmup, in optimizer-loop iterations')
ap.add_argument('--workers', type=int, default=8)
ap.add_argument('--modes', default='fp32,amp_unpatched,amp_fft32,amp_fft32_kernel32')
ap.add_argument('--synthetic', action='store_true', help='random images/targets instead of COCO (plumbing check only)')
ap.add_argument('--threads', type=int, default=4)
a = ap.parse_args()
torch.set_num_threads(a.threads)
device = select_device(a.device, batch_size=a.batch)
cuda = device.type != 'cpu'

# ---------------------------------------------------------------------------------------------------------------
# float32 wrappers (test-only monkeypatches)
_orig_fftconv2d = HM.fftconv2d
_orig_filter_forward = HM.Hyena2DFilter.forward


def fftconv2d_fp32(u, h, D=None, causal=True):
    with torch.autocast(device_type=u.device.type, enabled=False):
        y = _orig_fftconv2d(u.float(), h.float(), None if D is None else D.float(), causal)
    return y.to(u.dtype)


def filter_forward_fp32(self, H, W):
    with torch.autocast(device_type='cuda' if cuda else 'cpu', enabled=False):
        return _orig_filter_forward(self, H, W)


def set_patches(fft32, kernel32):
    HM.fftconv2d = fftconv2d_fp32 if fft32 else _orig_fftconv2d
    HM.Hyena2DFilter.forward = filter_forward_fp32 if kernel32 else _orig_filter_forward


# unit check: on float32 inputs the wrapper is an exact no-op
_u, _h, _D = torch.randn(2, 8, 20, 20), torch.randn(8, 20, 20), torch.randn(8)
for _c in (True, False):
    assert torch.equal(_orig_fftconv2d(_u, _h, _D, _c), fftconv2d_fp32(_u, _h, _D, _c)), 'wrapper changes fp32 output'
print('unit check: fftconv2d_fp32 is bit-identical to fftconv2d on float32 inputs', flush=True)

# ---------------------------------------------------------------------------------------------------------------
hyp = yaml.safe_load(open(a.hyp))
hyp['label_smoothing'] = 0.0
nc = 80
nbs = 64
accum_final = max(round(nbs / a.batch), 1)
wd = hyp['weight_decay'] * a.batch * accum_final / nbs

if a.synthetic:
    # one fixed random batch, kept on the device and reused every step: no data loading and no CPU-side generation,
    # so the it/s is pure model speed (loss values are meaningless here; use it for speed / plumbing only)
    def batches():
        imgs = torch.randint(0, 255, (a.batch, 3, a.imgsz, a.imgsz), dtype=torch.uint8).to(device)
        n = 3 * a.batch
        t = torch.zeros(n, 6)
        t[:, 0] = torch.arange(n) % a.batch
        t[:, 1] = torch.randint(0, nc, (n,)).float()
        t[:, 2:4] = torch.rand(n, 2) * 0.6 + 0.2
        t[:, 4:6] = torch.rand(n, 2) * 0.2 + 0.05
        t = t.to(device)
        while True:
            yield imgs, t
    class_weights = torch.ones(nc)
else:
    from utils.dataloaders import create_dataloader
    from utils.general import check_dataset, colorstr, labels_to_class_weights
    data_dict = check_dataset(a.data)
    loader, dataset = create_dataloader(data_dict['train'], a.imgsz, a.batch, 32, False, hyp=hyp, augment=True,
                                        cache=None, rect=False, rank=-1, workers=a.workers, image_weights=False,
                                        close_mosaic=False, quad=False, prefix=colorstr('train: '), shuffle=True,
                                        min_items=0)
    class_weights = labels_to_class_weights(dataset.labels, nc) * nc

    def batches():
        while True:
            for imgs, targets, paths, _ in loader:
                yield imgs, targets


def run_mode(mode):
    amp = mode != 'fp32' and cuda
    set_patches(fft32=mode in ('amp_fft32', 'amp_fft32_kernel32'), kernel32=mode == 'amp_fft32_kernel32')
    init_seeds(0)
    model = Model(a.cfg, ch=3, nc=nc, anchors=None).to(device)
    model.nc, model.hyp, model.names = nc, dict(hyp), {i: str(i) for i in range(nc)}
    model.class_weights = class_weights.to(device)
    opt = smart_optimizer(model, 'SGD', hyp['lr0'], hyp['momentum'], wd)
    for g in opt.param_groups:
        g['initial_lr'] = g['lr']  # the trainer's LambdaLR scheduler sets this; the warmup loop reads it
    compute_loss = ComputeLoss(model)
    scaler = torch.cuda.amp.GradScaler(enabled=amp)
    model.train()
    bad_loss = bad_grad = 0
    recent, status, done = [], 'OK', 0
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    t_start, last_opt = None, -1
    gen = batches()
    print(f'--- mode {mode} (autocast fp16: {amp})', flush=True)
    try:
        for i in range(a.steps):
            imgs, targets = next(gen)
            imgs = imgs.to(device, non_blocking=True).float() / 255
            accumulate = max(1, np.interp(i, [0, a.warmup], [1, accum_final]).round()) if i <= a.warmup else accum_final
            if i <= a.warmup:
                for j, g in enumerate(opt.param_groups):
                    g['lr'] = np.interp(i, [0, a.warmup], [hyp['warmup_bias_lr'] if j == 0 else 0.0, g['initial_lr']])
                    if 'momentum' in g:
                        g['momentum'] = np.interp(i, [0, a.warmup], [hyp['warmup_momentum'], hyp['momentum']])
            with torch.cuda.amp.autocast(amp):
                pred = model(imgs)
                loss, _ = compute_loss(pred, targets.to(device))
            if not torch.isfinite(loss):
                bad_loss += 1
            else:
                recent.append(loss.item())
            scaler.scale(loss).backward()
            if i - last_opt >= accumulate:
                scaler.unscale_(opt)
                gn = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
                if not torch.isfinite(gn):
                    bad_grad += 1
                scaler.step(opt)
                scaler.update()
                opt.zero_grad()
                last_opt = i
            done = i + 1
            if i == 30:
                if cuda:
                    torch.cuda.synchronize()
                t_start = time.time()
            if (i + 1) % 100 == 0:
                print(f'  step {i + 1:5d} | mean loss (last 100 finite) {np.mean(recent[-100:]):.3f} | bad_loss {bad_loss} '
                      f'bad_grad {bad_grad} | grad scale {scaler.get_scale() if amp else "-"}', flush=True)
    except Exception as e:  # noqa: BLE001 -- the crash itself is the result we want to record
        status = f'CRASH at step {done}: {type(e).__name__}: {str(e).splitlines()[0][:160]}'
    if cuda:
        torch.cuda.synchronize()
    speed = (done - 31) / (time.time() - t_start) if t_start and done > 31 else float('nan')
    finite = all(torch.isfinite(p).all().item() for p in model.parameters())
    peak = torch.cuda.max_memory_allocated() / 1e9 if cuda else float('nan')
    final = float(np.mean(recent[-100:])) if recent else float('nan')
    print(f'RESULT mode={mode} steps={done}/{a.steps} bad_loss={bad_loss} bad_grad={bad_grad} params_finite={finite} '
          f'final_loss={final:.3f} it_per_s={speed:.2f} peak_mem_GB={peak:.1f} status={status}', flush=True)
    del model, opt
    if cuda:
        torch.cuda.empty_cache()


for m in a.modes.split(','):
    run_mode(m)
set_patches(False, False)
