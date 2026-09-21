"""Merge a training run that was split across several wandb runs (one per resume) into ONE
continuous wandb run, built from the run's own results.csv (contiguous epochs, x-axis = epoch).
The original split runs are left untouched.

Usage (from models/yolov9): python scripts/wandb_merge_run.py RUN_NAME [--project train] [--dry-run]
Re-running is safe: the merged run has a deterministic id and is resumed, not duplicated.
"""
import argparse, csv, hashlib, os
import yaml

ap = argparse.ArgumentParser()
ap.add_argument('name')
ap.add_argument('--project', default='train')
ap.add_argument('--dry-run', action='store_true')
a = ap.parse_args()

save_dir = os.path.join(a.project, a.name)
with open(os.path.join(save_dir, 'results.csv')) as f:
    rows = list(csv.reader(f))
header = [h.strip() for h in rows[0]]
data = []
for r in rows[1:]:
    if not r or not r[0].strip():
        continue
    d = {k: float(v) for k, v in zip(header, r)}
    data.append(d)
seen, dedup = set(), []
for d in data:  # keep the last row per epoch (a final re-eval can repeat the last epoch)
    seen.add(int(d['epoch']))
    dedup = [x for x in dedup if int(x['epoch']) != int(d['epoch'])] + [d]
data = sorted(dedup, key=lambda d: d['epoch'])
epochs = [int(d['epoch']) for d in data]
assert epochs == list(range(epochs[0], epochs[0] + len(epochs))), 'epochs are not contiguous'
with open(os.path.join(save_dir, 'opt.yaml')) as f:
    opt = yaml.safe_load(f)

import wandb
api = wandb.Api(timeout=60)
ent = api.default_entity
src = [(r.id, r.state, r.summary.get('_step')) for r in api.runs(f'{ent}/{a.project}', filters={'display_name': a.name})]
run_id = 'merged-' + hashlib.md5(a.name.encode()).hexdigest()[:10]
print(f'entity={ent} project={a.project} merged_name={a.name}-merged id={run_id}')
print(f'source wandb runs (untouched): {src}')
print(f'results.csv: {len(data)} epochs, {epochs[0]}..{epochs[-1]}, keys={[k for k in header if k != "epoch"]}')
print(f'final row: epoch {epochs[-1]}, mAP@.5:.95 = {data[-1]["metrics/mAP_0.5:0.95"]:.5f}')
if a.dry_run:
    raise SystemExit(0)

run = wandb.init(project=a.project, name=f'{a.name}-merged', id=run_id, resume='allow', config=opt,
                 tags=['merged'], notes=f'Continuous view of {a.name}, built from results.csv. '
                 f'Source split runs: {[s[0] for s in src]}')
for d in data:
    run.log({k: v for k, v in d.items() if k != 'epoch'} | {'epoch': int(d['epoch'])}, step=int(d['epoch']))
run.finish()
print('done:', run.url)
