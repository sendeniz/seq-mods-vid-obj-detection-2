"""Evaluate one checkpoint of an operator built on Hyena2DFilter under different off-build-size resampling modes.

Modes (all on the full val set, fp32):
  rect_bilinear : standard rectangular validation, stored positional grid bilinearly resized (current behaviour)
  rect_analytic : standard rectangular validation, positional features recomputed on the actual grid with an
                  isotropic (longer-side) coordinate pitch
  rect_fixedpitch : standard rectangular validation, features recomputed on the actual grid with the BUILD-size coordinate
                  pitch 1/(img_size-1): each pixel offset keeps its trained kernel weight (Wessels et al.'s scheme)
  square        : all images letterboxed to 640x640 -> every site sees its build size, no resampling at all
Usage (from models/yolov9): python scripts/eval_resample_modes.py WEIGHTS DATA_YAML [--device 0] [--batch 32]
Prints one 'RESULT run epoch mode mAP50-95 mAP50' line per mode.
"""
import argparse, os, shutil, sys, tempfile, time
sys.path.insert(0, os.getcwd())
import torch

ap = argparse.ArgumentParser()
ap.add_argument('weights')
ap.add_argument('data')
ap.add_argument('--device', default='cpu')
ap.add_argument('--batch', type=int, default=32)
ap.add_argument('--workers', type=int, default=4)
ap.add_argument('--threads', type=int, default=8)
a = ap.parse_args()
torch.set_num_threads(a.threads)

import val as V
from models.hyena_model import set_hyena_resample
V.opt = argparse.Namespace(min_items=0)  # val.run reads this module-level global, only defined when run as a script

tmp = tempfile.mkdtemp()
snap = os.path.join(tmp, 'snap.pt')
for attempt in range(5):
    shutil.copy(a.weights, snap)
    try:
        epoch = torch.load(snap, map_location='cpu')['epoch']
        break
    except Exception as e:
        print('snapshot not loadable, retrying:', e, flush=True)
        time.sleep(5)
else:
    raise SystemExit('could not get a loadable snapshot')

run = os.path.basename(os.path.dirname(os.path.dirname(os.path.abspath(a.weights))))
orig_loader, orig_backend = V.create_dataloader, V.DetectMultiBackend

for name, resample, rect in [('rect_bilinear', 'bilinear', True), ('rect_analytic', 'analytic', True),
                             ('rect_fixedpitch', 'fixed_pitch', True), ('square', 'bilinear', False)]:
    def loader(*args, _rect=rect, **kw):
        if not _rect:
            kw['rect'] = False
        return orig_loader(*args, **kw)

    def backend(*args, _mode=resample, **kw):
        m = orig_backend(*args, **kw)
        n = set_hyena_resample(m.model, _mode)
        print(f'[{name}] resample mode "{_mode}" set on {n} Hyena2DFilter modules', flush=True)
        return m

    V.create_dataloader, V.DetectMultiBackend = loader, backend
    res, _, _ = V.run(data=a.data, weights=snap, batch_size=a.batch, imgsz=640, device=a.device,
                      half=False, plots=False, verbose=False, workers=a.workers, task='val')
    print(f'RESULT {run} epoch={epoch} {name} mAP50-95={res[3]:.4f} mAP50={res[2]:.4f}', flush=True)
