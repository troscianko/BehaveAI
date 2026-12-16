#!/usr/bin/env python3
"""
T6 evaluation for the 224-crop experiment (plan docs/plans/2026-12-14-224-crop-pipeline-plan.md).

Measures, from one script, all numbers quoted in
docs/2026-12-14-224-crop-vs-640-fullframe.md:
  A) per-class accuracy + confusion for each cls arm on ITS OWN val view;
  B) ablation: rgb-arm vs motion-arm on the matched val subset (crops that have
     both arms) -> isolates the input-modality contribution;
  C) 640 full-frame baseline (model_primary_motion best.pt) on the SAME val frames:
     per-GT detection recall + class correctness (IoU>=0.5, low conf), and
     background false-positive rate over the SAME background-labelled proposals.

Usage: python3 eval_crops.py --ini projects/drone/BehaveAI_settings.ini [--conf 0.25]
Out:   projects/drone/crops_224/eval_compare.json
"""
import argparse
import collections
import csv
import json
import os
import re
import sys

import cv2
import numpy as np

import crop_dataset as cd
from proposal import hot_proposals, HOT_THRESH, MIN_AREA

CLASSES = ['drone', 'bird', 'background']
IOU_GATE = 0.5


def load_best(arm, crops):
    p = os.path.join(crops, 'runs', f'cls_{arm}', 'weights', 'best.pt')
    if not os.path.isfile(p):
        raise SystemExit(f'missing arm weights: {p}')
    return p


def arm_confusion(model, files, truth):
    """files: list of crop paths; truth: CLASSES-index list. Predictions mapped by NAME
    (the cls model's index order comes from the symlink dir names, not our CLASSES)."""
    preds = []
    for out in model.predict(files, imgsz=224, verbose=False, batch=64):
        preds.append(CLASSES.index(str(out.names[int(out.probs.top1)])))
    conf = np.zeros((len(CLASSES), len(CLASSES)), int)
    for t, p in zip(truth, preds):
        conf[t][p] += 1
    return conf, preds


def val_files(crops, arm):
    """val crops from the manifest (the authoritative list), per arm."""
    rows = list(csv.DictReader(open(os.path.join(crops, 'manifest.csv'))))
    out = []
    for r in rows:
        if r['split'] != 'val' or r['status'] == 'discarded':
            continue
        if arm == 'rgb' and r['arms'] != 'rgb':
            continue
        d = os.path.join(crops, arm, r['label'], 'val', r['file'])
        if os.path.exists(d):
            out.append((d, r['label']))
    return out


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def baseline_640(cfg, crops, conf_th):
    """Run the current 640 full-frame motion detector on the SAME val frames."""
    from ultralytics import YOLO
    weights = os.path.join(cfg['project_dir'], 'model_primary_motion', 'train', 'weights', 'best.pt')
    model = YOLO(weights)
    frames = cd.enumerate_frames(cfg['project_dir'])
    by_base = {f['base']: f for f in frames}
    rows = list(csv.DictReader(open(os.path.join(crops, 'manifest.csv'))))
    # base recovered from the crop filename ("<base>_<propidx>.jpg") to avoid zero-pad mismatch
    val_bases = sorted({re.sub(r'_\d+\.jpg$', '', r['file']) for r in rows if r['split'] == 'val'})
    gt_hit = collections.Counter()      # per GT class: correct / total
    bg_fp = [0, 0]                      # [false-positive, total] background proposals
    details = []
    for base in val_bases:
        fr = by_base.get(base)
        mj = os.path.join(cfg['project_dir'], 'annot_motion', 'images', 'train', base + '.jpg')
        if not os.path.exists(mj):
            mj = mj.replace('/train/', '/val/')
        img = cv2.imread(mj)
        if img is None or fr is None:
            continue
        W, H = img.shape[1], img.shape[0]
        gts = cd.load_frame_gt(fr['label_path'], cfg['motion_classes'], W, H) if fr['n_gt'] else []
        det = []
        for out in model.predict(mj, imgsz=640, conf=conf_th, verbose=False):
            for b, c in zip(out.boxes.xyxy.cpu().numpy().tolist(), out.boxes.cls.cpu().numpy().tolist()):
                det.append((b, cfg['motion_classes'][int(c)]))
        for g in gts:
            box = (g['x1'], g['y1'], g['x2'], g['y2'])
            best = max(((iou(box, d[0]), d[1]) for d in det), default=(0.0, None))
            ok = best[0] >= IOU_GATE and best[1] == g['cls_name']
            gt_hit[(g['cls_name'], 'total')] += 1
            if ok:
                gt_hit[(g['cls_name'], 'correct')] += 1
            details.append({'base': base, 'kind': 'gt', 'cls': g['cls_name'],
                            'det_iou': round(best[0], 3), 'det_cls': best[1], 'correct': ok})
        # background side: same proposal generator, GT set of the frame for the hit test
        props = hot_proposals(img, HOT_THRESH, MIN_AREA)
        recs, _ = cd.match_proposals_to_gt(props, gts)
        for r in recs:
            if r['status'] != 'background':
                continue
            p = r['prop']
            fp = any(d[1] != 'background' and (d[0][0] - 8) <= p['cx'] <= (d[0][2] + 8)
                     and (d[0][1] - 8) <= p['cy'] <= (d[0][3] + 8) for d in det)
            bg_fp[1] += 1
            if fp:
                bg_fp[0] += 1
    per_class = {c: {'gts': gt_hit[(c, 'total')], 'correct': gt_hit[(c, 'correct')],
                     'acc': (gt_hit[(c, 'correct')] / gt_hit[(c, 'total')]) if gt_hit[(c, 'total')] else None}
                 for c in set(k[0] for k in gt_hit)}
    return {'weights': weights, 'conf': conf_th, 'val_frames': len(val_bases),
            'per_gt_class': per_class, 'bg_proposals': {'total': bg_fp[1], 'model_calls_target': bg_fp[0],
                                                        'fp_rate': bg_fp[0] / bg_fp[1] if bg_fp[1] else None},
            'details': details}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ini', default='projects/drone/BehaveAI_settings.ini')
    ap.add_argument('--conf', type=float, default=0.25)
    args = ap.parse_args()
    cfg = cd.load_config(args.ini)
    crops = os.path.join(cfg['project_dir'], 'crops_224')

    from ultralytics import YOLO
    result = {}

    # A) per-arm confusion on its own val view
    for arm in ('rgb', 'motion'):
        files = val_files(crops, arm)
        model = YOLO(load_best(arm, crops))
        names = {i: n for i, n in enumerate(model.names.values())}
        truth = [CLASSES.index(l) for _, l in files]
        conf, preds = arm_confusion(model, [f for f, _ in files], truth)
        per_cls = {}
        for i, c in enumerate(CLASSES):
            tot = int(conf[i].sum())
            per_cls[c] = {'n': tot, 'correct': int(conf[i][i]),
                          'acc': (conf[i][i] / tot) if tot else None}
        result[arm] = {'val_n': len(files), 'class_names': names,
                       'confusion_rows_truth': conf.tolist(), 'per_class': per_cls,
                       'top1': float(conf.trace() / conf.sum())}
        print(f'{arm}: top1={result[arm]["top1"]:.4f} ' +
              ' '.join(f'{c}={per_cls[c]["correct"]}/{per_cls[c]["n"]}' for c in CLASSES))

    # B) matched-subset ablation (rgb files ⊗ motion files, same crop population)
    rgb_f = {os.path.basename(p): (p, l) for p, l in val_files(crops, 'rgb')}
    mot_f = {os.path.basename(p): (p, l) for p, l in val_files(crops, 'motion')}
    shared = sorted(set(rgb_f) & set(mot_f))
    truth = [CLASSES.index(rgb_f[b][1]) for b in shared]
    abl = {}
    for arm, fs in (('rgb', [rgb_f[b][0] for b in shared]), ('motion', [mot_f[b][0] for b in shared])):
        model = YOLO(load_best(arm, crops))
        conf, _ = arm_confusion(model, fs, truth)
        per_cls = {c: {'n': int(conf[i].sum()), 'correct': int(conf[i][i]),
                       'acc': (conf[i][i] / conf[i].sum()) if conf[i].sum() else None}
                   for i, c in enumerate(CLASSES)}
        abl[arm] = {'n': len(shared), 'top1': float(conf.trace() / conf.sum()), 'per_class': per_cls}
    result['ablation_matched_subset'] = abl
    print(f'ablation (n={len(shared)}): rgb top1={abl["rgb"]["top1"]:.4f} motion top1={abl["motion"]["top1"]:.4f}')

    # C) 640 full-frame baseline on the same val frames
    result['baseline_640'] = baseline_640(cfg, crops, args.conf)
    b = result['baseline_640']
    print(f"640 baseline: frames={b['val_frames']} per_gt={ {k: v['correct'] for k, v in b['per_gt_class'].items()} } "
          f"bg_fp={b['bg_proposals']['model_calls_target']}/{b['bg_proposals']['total']}")

    out = os.path.join(crops, 'eval_compare.json')
    with open(out, 'w') as f:
        json.dump(result, f, ensure_ascii=False, indent=1)
    print(f'-> {out}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
