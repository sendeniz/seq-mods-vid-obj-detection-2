"""
Sweep mAP@0.5 and mAP@0.5:0.95 over several --max-det thresholds
(max detections retained per image after NMS), for gelan-s (CNN baseline)
vs structinit (Hyena, best).

Motivation: val.py's default max_det=300 differs from the COCO-standard
maxDets=100 convention (see conversation notes: the pycocotools evaluation
path never actually runs for our coco_small setup, since is_coco checks for
an exact 'val2017.txt' suffix that 'val2017_small.txt' doesn't match -- we
only ever get the custom ap_per_class evaluator, at max_det=300). This
sweep checks whether/how much the reported mAP actually depends on that
choice, for both architectures.

Note: NMS internally sorts by confidence and max_det is applied as a
simple top-K truncation of that already-sorted, already-suppressed list
(see utils/general.py non_max_suppression, line ~977) -- so each run here
is a correct, independent re-evaluation at that exact threshold, not an
approximation.

Calls val.py as a subprocess (reuses the exact tested evaluation path --
ap_per_class, confusion matrix, etc. -- rather than reimplementing metric
computation, which would risk subtle discrepancies) and parses its printed
summary line.

Run from models/yolov9/:
    python max_det_sweep.py --output-dir erf_results --device 0
"""
import argparse
import os
import re
import subprocess
import sys

parser = argparse.ArgumentParser()
parser.add_argument('--output-dir', type=str, default='erf_results')
parser.add_argument('--device', type=str, default='0')
parser.add_argument('--batch-size', type=int, default=32)
parser.add_argument('--imgsz', type=int, default=640)
args = parser.parse_args()

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

YOLO_ROOT = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(YOLO_ROOT))

MAX_DETS = [50, 100, 150, 200, 250, 300]

MODELS = {
    'gelan-s (CNN baseline)': f'{YOLO_ROOT}/train/gelan-s-baseline-100ep-cocosmall-seed1/weights/best.pt',
    'structinit (Hyena, best)': f'{YOLO_ROOT}/train/gelan-s-hyena-full-simple-concat-gate-fusegate-structinit-100ep-cocosmall/weights/best.pt',
}

DATA = f'{REPO_ROOT}/data/coco/coco_small.yaml'
os.makedirs(args.output_dir, exist_ok=True)
RESULTS_PATH = os.path.join(args.output_dir, 'max_det_sweep_results.npy')

SUMMARY_RE = re.compile(r'^\s*all\s+\d+\s+\d+\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s*$')


def run_val(weights, max_det):
    cmd = [
        sys.executable, 'val.py',
        '--data', DATA,
        '--weights', weights,
        '--batch-size', str(args.batch_size),
        '--imgsz', str(args.imgsz),
        '--max-det', str(max_det),
        '--device', args.device,
        '--task', 'val',
        '--project', args.output_dir,
        '--name', f'sweep_md{max_det}',
        '--exist-ok',
    ]
    out = subprocess.run(cmd, cwd=YOLO_ROOT, capture_output=True, text=True)
    # val.py's LOGGER writes to stderr by default (standard Python logging
    # behavior), not stdout -- the "all ..." summary line lands there, not
    # in stdout. Search both to be safe.
    for line in (out.stdout + '\n' + out.stderr).splitlines():
        m = SUMMARY_RE.match(line)
        if m:
            mp, mr, map50, map5095 = (float(x) for x in m.groups())
            return map50, map5095
    print('--- val.py stdout (no summary line matched) ---')
    print(out.stdout[-3000:])
    print('--- val.py stderr ---')
    print(out.stderr[-3000:])
    raise RuntimeError(f'Could not parse summary line for weights={weights} max_det={max_det}')


def main():
    results = {}
    if os.path.exists(RESULTS_PATH):
        results = np.load(RESULTS_PATH, allow_pickle=True).item()
        print(f'Resuming, {len(results)} combos already done')

    for name, weights in MODELS.items():
        for md in MAX_DETS:
            key = (name, md)
            if key in results:
                continue
            print(f'{name}  max_det={md} ...')
            map50, map5095 = run_val(weights, md)
            results[key] = dict(map50=map50, map5095=map5095)
            print(f'  mAP@0.5={map50:.4f}  mAP@0.5:0.95={map5095:.4f}')
            np.save(RESULTS_PATH, results, allow_pickle=True)

    models_list = list(MODELS.keys())
    colors = {'gelan-s (CNN baseline)': '#4C72B0', 'structinit (Hyena, best)': '#DD8452'}

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, metric, title in zip(axes, ['map50', 'map5095'], ['mAP@0.5', 'mAP@0.5:0.95']):
        for name in models_list:
            ys = [results[(name, md)][metric] for md in MAX_DETS]
            ax.plot(MAX_DETS, ys, marker='o', label=name, color=colors[name])
        ax.set_xlabel('max_det (detections retained per image)')
        ax.set_ylabel(title)
        ax.set_title(title)
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
    fig.suptitle('mAP vs max_det: gelan-s vs structinit', fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(args.output_dir, 'max_det_sweep.png'), dpi=150, bbox_inches='tight')
    print(f'Done. Outputs in {args.output_dir}/: max_det_sweep.png, max_det_sweep_results.npy')


if __name__ == '__main__':
    main()
