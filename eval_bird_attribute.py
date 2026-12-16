#!/usr/bin/env python3
"""
Per-GT failure attribution for the crop_detect arm (plan T2c follow-up ②).

Bird e2e dropped 0.611->0.500 vs the full-frame arm; this classifies every
MISSED GT into the mechanism buckets so the fix can target the real cause:

  window_miss   no inference window covers >=50% of the GT area (proposal gap)
  low_conf      a correct-class candidate hits IoU>=0.5 but conf < production conf
  nms_suppressed correct-class IoU>=0.5 conf>=gate box removed by cross-window NMS
  cls_competed  correct box survives but a WRONG-class box has higher IoU (score() picks it)
  iou_close     best correct-class candidate IoU in [0.4, 0.5) (localisation near-miss)
  edge_trunc    best correct-class candidate flush against a window edge (anchor shift)
  no_det        nothing else (model simply did not fire on this target)

Self-check gate: recounting with the exact eval_three_arm score() rule MUST
reproduce that JSON's correct counts (drone 81/87, bird 36/72) — assert, no silent drift.

Usage: python3 eval_bird_attribute.py --ini projects/drone/BehaveAI_settings.ini [--cls bird] [--limit 0]
Out:   projects/drone/detect_crops_640/attribute_crop_arm.json
"""
import argparse
import csv
import json
import os
import sys

import cv2
import numpy as np

import crop_dataset as cd
from proposal import hot_proposals, HOT_THRESH, MIN_AREA
import anno_suggest

IOU_GATE = 0.5
IOU_CONF_GATE = 0.5  # production conf, must equal eval_three_arm.json's conf
CLOSE_LO = 0.4
CONF_PRED = 0.25  # predict lower than the production gate so low_conf bucket is observable


def iou(a, b):
	ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
	ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
	inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
	ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
	return inter / ua if ua > 0 else 0.0


def flush_edge(box, origin, win=640, tol=2.0):
	x0, y0 = origin
	return (abs(box[0] - x0) <= tol or abs(box[1] - y0) <= tol
	        or abs(box[2] - (x0 + win)) <= tol or abs(box[3] - (y0 + win)) <= tol)


def candidates_and_kept(img, model, cfg, conf_gate, win=640):
	"""One predict pass at CONF_PRED; kept reproduces the eval crop arm EXACTLY
	(int remap + conf filter + nms_global, real conf — post b86f314+ eval fix)."""
	props = hot_proposals(img, HOT_THRESH, MIN_AREA)
	origins = anno_suggest.cluster_windows(props, img.shape[1], img.shape[0], win=win)
	if not origins:
		return [], [], []
	crops = [img[y:y + win, x:x + win] for (x, y) in origins]
	cands = []
	for (x0, y0), o in zip(origins, model.predict(crops, imgsz=win, conf=CONF_PRED, verbose=False, batch=16)):
		for b, cf, c in zip(o.boxes.xyxy.cpu().numpy().tolist(),
		                    o.boxes.conf.cpu().numpy().tolist(),
		                    o.boxes.cls.cpu().numpy().tolist()):
			box = (int(x0 + b[0]), int(y0 + b[1]), int(x0 + b[2]), int(y0 + b[3]))
			cands.append((float(cf), cfg['motion_classes'][int(c)], box, (x0, y0)))
	nms_in = [(cf, cl, *bx) for cf, cl, bx, _o in cands if cf >= conf_gate]
	kept = anno_suggest.nms_global(nms_in, 0.5)
	kept_c = [c for c in cands if c[0] >= conf_gate
	          and any(k[1] == c[1] and k[2] == c[2][0] and k[3] == c[2][1] and k[4] == c[2][2] and k[5] == c[2][3]
	                  for k in kept)]
	return cands, kept_c, origins


def eval_correct(gt, kept_c):
	"""Mirror eval score(): first strict-max IoU over kept arm boxes decides class."""
	gb = (gt['x1'], gt['y1'], gt['x2'], gt['y2'])
	best_iou, best_cls = 0.0, None
	for cf, cls, box, _o in kept_c:
		i = iou(box, gb)
		if i > best_iou:
			best_iou, best_cls = i, cls
	return bool(best_iou >= IOU_GATE and best_cls == gt['cls_name'])


def attribute(gt, cands, kept, origins):
	gb = (gt['x1'], gt['y1'], gt['x2'], gt['y2'])
	area = max(1, (gb[2] - gb[0]) * (gb[3] - gb[1]))
	cov = 0.0
	for (x0, y0) in origins:
		w = (x0, y0, x0 + 640, y0 + 640)
		ix = max(0, min(w[2], gb[2]) - max(w[0], gb[0]))
		iy = max(0, min(w[3], gb[3]) - max(w[1], gb[1]))
		cov = max(cov, ix * iy / area)
	ok_all = [c for c in cands if c[1] == gt['cls_name']]
	best_i, best_c = 0.0, None
	for c in ok_all:
		i = iou(c[2], gb)
		if i > best_i:
			best_i, best_c = i, c
	correct = eval_correct(gt, kept)
	info = {'gt_iou_best_gate_correct': round(best_i, 3), 'gt_conf_best_gate_correct': round(best_c[0], 3) if best_c else None,
	        'gt_window_cov': round(cov, 3), 'gt_wh': [int(gb[2] - gb[0]), int(gb[3] - gb[1])],
	        'correct': correct}
	if correct:
		return 'counted_correct', info
	if cov < 0.5:
		return 'window_miss', info
	if best_i >= IOU_GATE:  # 定位到位却没算对
		if best_c[0] < IOU_CONF_GATE:
			return 'low_conf', info
		if not any(k[1] == gt['cls_name'] and iou(k[2], gb) >= IOU_GATE for k in kept):
			return 'nms_suppressed', info
		return 'cls_competed', info
	if best_c is None:
		return 'no_det', info
	if flush_edge(best_c[2], best_c[3]):
		return 'edge_trunc', info
	if best_i >= CLOSE_LO:
		return 'iou_close', info
	return 'no_det', info


def main():
	ap = argparse.ArgumentParser()
	ap.add_argument('--ini', default='projects/drone/BehaveAI_settings.ini')
	ap.add_argument('--cls', default='all', help='bird|drone|all')
	ap.add_argument('--limit', type=int, default=0)
	ap.add_argument('--conf', type=float, default=0.5)
	ap.add_argument('--model', default=None)
	args = ap.parse_args()
	cfg = cd.load_config(args.ini)
	crops_dir = os.path.join(cfg['project_dir'], 'detect_crops_640')

	man = list(csv.DictReader(open(os.path.join(crops_dir, 'manifest.csv'))))
	val_bases = sorted({r['file'].rsplit('_', 2)[0] for r in man if r['split'] == 'val' and r['file']})
	if args.limit:
		val_bases = val_bases[:args.limit]

	from ultralytics import YOLO
	model = YOLO(args.model or os.path.join(cfg['project_dir'], 'runs', 'crop_motion_pure', 'weights', 'best.pt'))
	frame_map = {f['base']: f for f in cd.enumerate_frames(cfg['project_dir'])}

	rows = []
	seen = 0
	for b in val_bases:
		mj = os.path.join(cfg['project_dir'], 'annot_motion', 'images', 'train', b + '.jpg')
		if not os.path.exists(mj):
			mj = mj.replace('/train/', '/val/')
		img = cv2.imread(mj)
		if img is None:
			continue
		W, H = img.shape[1], img.shape[0]
		fr = frame_map.get(b)
		if fr is None or not fr['n_gt']:
			continue
		gts = cd.load_frame_gt(fr['label_path'], cfg['motion_classes'], W, H)
		if args.cls != 'all':
			gts = [g for g in gts if g['cls_name'] == args.cls]
		if not gts:
			continue
		cands, kept, origins = candidates_and_kept(img, model, cfg, args.conf)
		for i, g in enumerate(gts):
			bucket, info = attribute(g, cands, kept, origins)
			info.update({'base': b, 'gt_idx': i, 'cls': g['cls_name'], 'bucket': bucket})
			rows.append(info)
			seen += 1
		if seen % 20 == 0:
			print(f"processed bases so far rows={len(rows)}", flush=True)

	# self-check vs eval_three_arm.json (full val only)
	out = {'conf': args.conf, 'rows': rows, 'buckets': {}}
	for r in rows:
		out['buckets'].setdefault(r['cls'], {})
		out['buckets'][r['cls']][r['bucket']] = out['buckets'][r['cls']].get(r['bucket'], 0) + 1
	if not args.limit and args.cls == 'all':
		ev = json.load(open(os.path.join(crops_dir, 'eval_three_arm.json')))['arms']['crop_detect']['per_class_correct_of_gt']
		for c, v in ev.items():
			got = sum(1 for r in rows if r['cls'] == c and r['correct'])
			assert got == v['correct'], f"recount mismatch {c}: attrib {got} vs eval {v['correct']}"
			assert len([r for r in rows if r['cls'] == c]) == v['gt'], f"gt count mismatch {c}"
		out['selfcheck'] = 'recount==eval_three_arm: ok'
	with open(os.path.join(crops_dir, 'attribute_crop_arm.json'), 'w') as f:
		json.dump(out, f, ensure_ascii=False, indent=1)
	print(json.dumps(out['buckets'], ensure_ascii=False, indent=1))
	print("-> ", os.path.join(crops_dir, 'attribute_crop_arm.json'))
	return 0


if __name__ == '__main__':
	sys.exit(main())
