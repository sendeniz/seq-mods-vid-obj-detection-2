"""Evaluate one checkpoint twice: normal rectangular val batches vs square 640x640 letterbox.

Usage (from models/yolov9): python scripts/eval_rect_vs_square.py WEIGHTS DATA_YAML [--device 0] [--half]
Prints one 'RESULT run epoch mode mAP50-95 mAP50' line per mode.
"""
import argparse, os, shutil, sys, tempfile, time
sys.path.insert(0, os.getcwd())
import torch

ap = argparse.ArgumentParser()
ap.add_argument('weights')
ap.add_argument('data')
ap.add_argument('--device', default='cpu')
ap.add_argument('--half', action='store_true')
ap.add_argument('--batch', type=int, default=32)
ap.add_argument('--workers', type=int, default=4)
ap.add_argument('--threads', type=int, default=8)
ap.add_argument('--modes', default='rect,square')
a = ap.parse_args()
torch.set_num_threads(a.threads)

import val as V
V.opt = argparse.Namespace(min_items=0)  # val.run reads this module-level global, only defined when run as a script

# last.pt is rewritten every epoch by the running job: snapshot it and make sure the copy loads.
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
orig = V.create_dataloader
for mode in a.modes.split(','):
    def patched(*args, _mode=mode, **kw):
        if _mode == 'square':
            kw['rect'] = False
        return orig(*args, **kw)
    V.create_dataloader = patched
    res, _, _ = V.run(data=a.data, weights=snap, batch_size=a.batch, imgsz=640, device=a.device,
                      half=a.half, plots=False, verbose=False, workers=a.workers, task='val')
    print(f'RESULT {run} epoch={epoch} {mode} mAP50-95={res[3]:.4f} mAP50={res[2]:.4f}', flush=True)
