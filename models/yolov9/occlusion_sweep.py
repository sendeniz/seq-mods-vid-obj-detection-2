"""
Sweep mAP@0.5 and mAP@0.5:0.95 over several occlusion severities (0 = clean
baseline, then increasing numbers of large solid black square patches
covering 20% of the image each -- see generate_occluded_val.py) for
gelan-s (CNN baseline) vs structinit (Hyena, best).

Motivation: tests whether structinit's non-local mixing lets it recover
information about occluded objects from distant context, degrading LESS
than the CNN baseline as more of each image is blacked out. Requires
generate_occluded_val.py to have been run first (creates
coco_occ_sev{0,1,2,3}.yaml and the corresponding occluded image sets).

Calls val.py as a subprocess (reuses the exact tested evaluation path
rather than reimplementing metric computation), same pattern as
max_det_sweep.py.

Run from models/yolov9/ (after generate_occluded_val.py has been run once):
    python occlusion_sweep.py --output-dir occlusion_results --device 0
"""
import argparse
import os
import re
import subprocess
import sys

parser = argparse.ArgumentParser()
parser.add_argument('--output-dir', type=str, default='occlusion_results')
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

SEVERITIES = [0, 1, 2, 3, 4, 5]  # must match generate_occluded_val.py's SEVERITIES keys
N_PATCHES = {0: 0, 1: 1, 2: 2, 3: 4, 4: 8, 5: 16}  # for axis labels only

MODELS = {
    'gelan-s (CNN baseline)': f'{YOLO_ROOT}/train/gelan-s-baseline-100ep-cocosmall-seed1/weights/best.pt',
    'structinit (Hyena, best)': f'{YOLO_ROOT}/train/gelan-s-hyena-full-simple-concat-gate-fusegate-structinit-100ep-cocosmall/weights/best.pt',
}

os.makedirs(args.output_dir, exist_ok=True)
RESULTS_PATH = os.path.join(args.output_dir, 'occlusion_sweep_results.npy')

SUMMARY_RE = re.compile(r'^\s*all\s+\d+\s+\d+\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s*$')


def run_val(weights, sev):
    data_yaml = f'{REPO_ROOT}/data/coco/coco_occ_sev{sev}.yaml'
    if not os.path.exists(data_yaml):
        raise FileNotFoundError(
            f'{data_yaml} not found -- run generate_occluded_val.py first')
    cmd = [
        sys.executable, 'val.py',
        '--data', data_yaml,
        '--weights', weights,
        '--batch-size', str(args.batch_size),
        '--imgsz', str(args.imgsz),
        '--device', args.device,
        '--task', 'val',
        '--project', args.output_dir,
        '--name', f'sweep_sev{sev}',
        '--exist-ok',
    ]
    out = subprocess.run(cmd, cwd=YOLO_ROOT, capture_output=True, text=True)
    # val.py's LOGGER writes to stderr by default -- the "all ..." summary
    # line lands there, not stdout. Search both (same fix as max_det_sweep.py).
    for line in (out.stdout + '\n' + out.stderr).splitlines():
        m = SUMMARY_RE.match(line)
        if m:
            mp, mr, map50, map5095 = (float(x) for x in m.groups())
            return map50, map5095
    print('--- val.py stdout (no summary line matched) ---')
    print(out.stdout[-3000:])
    print('--- val.py stderr ---')
    print(out.stderr[-3000:])
    raise RuntimeError(f'Could not parse summary line for weights={weights} severity={sev}')


def main():
    results = {}
    if os.path.exists(RESULTS_PATH):
        results = np.load(RESULTS_PATH, allow_pickle=True).item()
        print(f'Resuming, {len(results)} combos already done')

    for name, weights in MODELS.items():
        for sev in SEVERITIES:
            key = (name, sev)
            if key in results:
                continue
            print(f'{name}  severity={sev} ({N_PATCHES[sev]} patches) ...')
            map50, map5095 = run_val(weights, sev)
            results[key] = dict(map50=map50, map5095=map5095)
            print(f'  mAP@0.5={map50:.4f}  mAP@0.5:0.95={map5095:.4f}')
            np.save(RESULTS_PATH, results, allow_pickle=True)

    models_list = list(MODELS.keys())
    colors = {'gelan-s (CNN baseline)': '#4C72B0', 'structinit (Hyena, best)': '#DD8452'}

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, metric, title in zip(axes, ['map50', 'map5095'], ['mAP@0.5', 'mAP@0.5:0.95']):
        for name in models_list:
            ys = [results[(name, sev)][metric] for sev in SEVERITIES]
            ax.plot(SEVERITIES, ys, marker='o', label=name, color=colors[name])
        ax.set_xlabel('occlusion severity (# of 20%-width black patches)')
        ax.set_xticks(SEVERITIES)
        ax.set_xticklabels([f'{sev}\n({N_PATCHES[sev]}p)' for sev in SEVERITIES])
        ax.set_ylabel(title)
        ax.set_title(title)
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
    fig.suptitle('mAP vs occlusion severity: gelan-s vs structinit', fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(args.output_dir, 'occlusion_sweep.png'), dpi=150, bbox_inches='tight')

    # also print relative degradation (worst severity vs severity 0) per model,
    # since that's the actual comparison of interest
    worst_sev = SEVERITIES[-1]
    print(f'\nRelative mAP@0.5 degradation (severity {worst_sev} vs 0):')
    for name in models_list:
        base = results[(name, 0)]['map50']
        worst = results[(name, worst_sev)]['map50']
        drop_pct = 100 * (base - worst) / base if base > 0 else float('nan')
        print(f'  {name}: {base:.4f} -> {worst:.4f}  ({drop_pct:.1f}% relative drop)')

    print(f'\nDone. Outputs in {args.output_dir}/: occlusion_sweep.png, occlusion_sweep_results.npy')


if __name__ == '__main__':
    main()
