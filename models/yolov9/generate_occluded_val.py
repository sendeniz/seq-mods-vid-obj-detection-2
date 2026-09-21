"""
Generates occluded copies of the validation image set at several severity
levels (0 = unoccluded baseline, then increasing numbers of large solid
black square patches), for the context/occlusion-robustness test: does
mAP degrade less for structinit (Hyena) than gelan-s (CNN) as more of the
image gets occluded?

Deliberately NOT a reuse of utils/augmentations.py's existing cutout() --
that function (a) fills with random gray, not black, (b) applies a fixed
31-patch multiscale cascade rather than a controllable severity, and
critically (c) REMOVES the ground-truth label for any object more than 60%
occluded. That last behavior would defeat the point of this test: we want
to keep testing whether the model can still find heavily-occluded objects,
not have the hardest cases silently excluded from scoring.

Solid contiguous blocks (not scattered pixels) are used deliberately --
scattered pixel noise always leaves an unoccluded neighbor immediately
adjacent to any given pixel, so even a tiny-receptive-field CNN can trivially
"see through" it via local redundancy. A large solid block removes ALL local
information in that region; the only way to still recover what's under it is
via information from outside that neighborhood entirely -- exactly the
scenario where a genuinely non-local mechanism could show an advantage, if
one exists.

Uses the SAME val2017_small.txt image list as every other analysis this
session, and the SAME occlusion mask per image across all severities (a
fixed per-image-index seed, independent of which model will later be
evaluated on it) -- both models see IDENTICAL occlusion patterns at a given
severity, so any mAP difference is attributable to the model, not to random
luck of where an occluder happened to land relative to an object.

Run from models/yolov9/:
    python generate_occluded_val.py
"""
import os
import cv2
import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
COCO_ROOT = f'{REPO_ROOT}/data/coco'

SEVERITIES = {
    0: 0,   # baseline, no occlusion
    1: 1,   # 1 patch
    2: 2,   # 2 patches
    3: 4,   # 4 patches
    4: 8,   # 8 patches
    5: 16,  # 16 patches
}
PATCH_FRAC = 0.20  # each patch is 20% of image width/height

with open(f'{COCO_ROOT}/val2017_small.txt') as f:
    img_rel_paths = [l.strip().lstrip('./') for l in f.readlines()]


def occlude(im, n_patches, rng):
    im = im.copy()
    h, w = im.shape[:2]
    ph, pw = int(h * PATCH_FRAC), int(w * PATCH_FRAC)
    for _ in range(n_patches):
        y0 = int(rng.integers(0, max(h - ph, 1)))
        x0 = int(rng.integers(0, max(w - pw, 1)))
        im[y0:y0 + ph, x0:x0 + pw] = 0  # pure black, not cutout()'s random gray
    return im


def main():
    for sev, n_patches in SEVERITIES.items():
        out_img_dir = f'{COCO_ROOT}/images/val2017_occ_sev{sev}'
        out_label_dir = f'{COCO_ROOT}/labels/val2017_occ_sev{sev}'
        os.makedirs(out_img_dir, exist_ok=True)
        if not os.path.exists(out_label_dir):
            os.symlink(f'{COCO_ROOT}/labels/val2017', out_label_dir)
            # symlink, not a copy: labels are unchanged by occlusion (the
            # objects are still there, just visually obscured), and no
            # labels are ever removed here regardless of occlusion severity

        list_path = f'{COCO_ROOT}/val2017_occ_sev{sev}.txt'
        with open(list_path, 'w') as lf:
            for idx, rel in enumerate(img_rel_paths):
                fname = os.path.basename(rel)
                out_path = f'{out_img_dir}/{fname}'
                if not os.path.exists(out_path):
                    im = cv2.imread(f'{COCO_ROOT}/{rel}')
                    if n_patches > 0:
                        rng = np.random.default_rng(idx)  # same seed per image index at every severity
                        im = occlude(im, n_patches, rng)
                    cv2.imwrite(out_path, im)
                lf.write(f'./images/val2017_occ_sev{sev}/{fname}\n')

        yaml_path = f'{COCO_ROOT}/coco_occ_sev{sev}.yaml'
        with open(f'{COCO_ROOT}/coco_small.yaml') as base:
            base_lines = base.readlines()
        names_start = next(i for i, l in enumerate(base_lines) if l.startswith('names:'))
        with open(yaml_path, 'w') as yf:
            yf.write(f"path: {COCO_ROOT}/  # dataset root dir\n")
            yf.write(f"train: ../val2017_small.txt  # unused, val.py requires this key to exist\n")
            yf.write(f"val: ../val2017_occ_sev{sev}.txt\n")
            yf.write(f"test: ../val2017_occ_sev{sev}.txt\n\n")
            yf.write("# Classes\n")
            yf.writelines(base_lines[names_start:])
        print(f'severity {sev} ({n_patches} patches): {len(img_rel_paths)} images -> {out_img_dir}')

    print('Done.')


if __name__ == '__main__':
    main()
