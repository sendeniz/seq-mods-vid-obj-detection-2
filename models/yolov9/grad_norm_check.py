import sys
sys.path.insert(0, '/home/denis93/seq-mods-vid-obj-detection/models/yolov9')
import torch
import yaml
import numpy as np
from models.yolo import Model
from utils.dataloaders import create_dataloader
from utils.loss_tal import ComputeLoss
from utils.general import check_dataset, labels_to_class_weights

torch.manual_seed(0)
device = 'cuda'

with open('../../data/hyps/hyp.scratch-mambamatch.yaml') as f:
    hyp = yaml.safe_load(f)
data_dict = check_dataset('../../data/coco/coco.yaml')
train_path = data_dict['train']
names = data_dict['names']
nc = len(names)

N_BATCHES = 20

def run(cfg, tag):
    print(f'\n=== {tag}: {cfg} ===', flush=True)
    model = Model(cfg, ch=3, nc=nc, anchors=hyp.get('anchors')).to(device)
    gs = max(int(model.stride.max()), 32)
    train_loader, dataset = create_dataloader(train_path, 640, 16, gs, False, hyp=hyp,
                                               augment=True, workers=4, prefix='train: ', shuffle=True)
    hyp['label_smoothing'] = 0.0
    model.nc = nc
    model.hyp = hyp
    model.class_weights = labels_to_class_weights(dataset.labels, nc).to(device) * nc
    model.names = names
    model.train()

    compute_loss = ComputeLoss(model)
    scaler = torch.cuda.amp.GradScaler(enabled=True)
    opt = torch.optim.SGD(model.parameters(), lr=0.001, momentum=0.9)

    # find all in_proj / short_conv weight params across every HyenaBlock site
    target_params = {}
    for name, p in model.named_parameters():
        if name.endswith('cv_hyena.in_proj.weight') or name.endswith('cv_hyena.short_conv.weight'):
            target_params[name] = p

    per_param_norms = {k: [] for k in target_params}
    overall_grad_norms = []

    for i, (imgs, targets, paths, _) in enumerate(train_loader):
        if i >= N_BATCHES:
            break
        imgs = imgs.to(device, non_blocking=True).float() / 255
        targets = targets.to(device)
        with torch.cuda.amp.autocast(True):
            preds = model(imgs)
            loss, loss_items = compute_loss(preds, targets)
        opt.zero_grad()
        scaler.scale(loss).backward()
        scaler.unscale_(opt)  # grads are now in real (unscaled) units, same as clip_grad_norm_ would see

        total_norm = torch.norm(torch.stack([p.grad.detach().norm() for p in model.parameters() if p.grad is not None]))
        overall_grad_norms.append(total_norm.item())

        for k, p in target_params.items():
            if p.grad is not None:
                per_param_norms[k].append(p.grad.detach().norm().item())

        scaler.step(opt)
        scaler.update()

    print(f'  total-grad-norm over {N_BATCHES} batches: mean={np.mean(overall_grad_norms):.4f} '
          f'std={np.std(overall_grad_norms):.4f} max={np.max(overall_grad_norms):.4f}', flush=True)
    print(f'  per-site in_proj/short_conv grad norms (mean +/- std over {N_BATCHES} batches):', flush=True)
    for k, vals in per_param_norms.items():
        print(f'    {k}: mean={np.mean(vals):.4f} std={np.std(vals):.4f} max={np.max(vals):.4f}', flush=True)

    del model
    torch.cuda.empty_cache()
    return overall_grad_norms, per_param_norms

o1, p1 = run('models/detect/gelan-ts-hyena-hybrid-concat-p2x3-p3x3.yaml', 'CONTROL (bidirectional=True, concat, 2 kernels)')
o2, p2 = run('models/detect/gelan-ts-hyena-hybrid-concat-p2x3-p3x3-nobidir.yaml', 'bidirectional=False (1 kernel)')

print('\n=== SUMMARY ===')
print(f'control  total-grad-norm: mean={np.mean(o1):.4f} std={np.std(o1):.4f}')
print(f'nobidir  total-grad-norm: mean={np.mean(o2):.4f} std={np.std(o2):.4f}')
