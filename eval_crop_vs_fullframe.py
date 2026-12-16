#!/usr/bin/env python3
"""
Same-frames three-arm end-to-end comparison (plan T2 对照门).

Unit = GT box on the val frames of the crop-dataset run split (same frames the
crop arm trained away from). Metric = 检出且分对 per GT (IoU>=0.5), low-conf not
applied (production conf), plus background FP over the same 60/50 proposals.

Arms:
  fullframe640 : current model_primary_motion best.pt on the 4K motion jpg (letterbox->640)
  crop_detect  : crops640 best.pt via anno_suggest proposal windows (full-frame remap + NMS)
  cls640       : crops640_clsview arm; box = proposal bbox + suggest_box_pad (classification only)

Usage: python3 eval_crop_vs_fullframe.py --ini projects/drone/BehaveAI_settings.ini [--conf 0.5]
Out:   projects/drone/detect_crops_640/eval_three_arm.json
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


def gt_rows(cfg, val_bases):
	frames = {f['base']: f for f in cd.enumerate_frames(cfg['project_dir'])}
	rows = []
	for b in val_bases:
		fr = frames.get(b)
		mj = os.path.join(cfg['project_dir'], 'annot_motion', 'images', 'train', b + '.jpg')
		if not os.path.exists(mj):
			mj = mj.replace('/train/', '/val/')
		img = cv2.imread(mj)
		if img is None or fr is None:
			continue
		W, H = img.shape[1], img.shape[0]
		gts = cd.load_frame_gt(fr['label_path'], cfg['motion_classes'], W, H) if fr['n_gt'] else []
		props = hot_proposals(img, HOT_THRESH, MIN_AREA)
		rows.append({'base': b, 'img': mj, 'gts': gts, 'props': props})
	return rows


def score(arm_boxes, gts, props, pad=8):
	"""arm_boxes: [cls_name,(x1,y1,x2,y2)] per frame. Returns per-GT correct dict + bg FP."""
	res = {}
	for i, g in enumerate(gts):
		box = (g['x1'], g['y1'], g['x2'], g['y2'])
		best_iou, best_cls = 0.0, None
		for cls, b in arm_boxes:
			ix1, iy1 = max(b[0], box[0]), max(b[1], box[1])
			ix2, iy2 = min(b[2], box[2]), min(b[3], box[3])
			inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
			ua = (b[2] - b[0]) * (b[3] - b[1]) + (box[2] - box[0]) * (box[3] - box[1]) - inter
			iou = inter / ua if ua > 0 else 0.0
			if iou > best_iou:
				best_iou, best_cls = iou, cls
		res[f"{g['cls_name']}:{i}"] = bool(best_iou >= IOU_GATE and best_cls == g['cls_name'])
	# background side: proposals matching no GT -> FP if arm box covers center
	fp = 0
	recs, _ = cd.match_proposals_to_gt(props, gts)
	for r in recs:
		if r['status'] != 'background':
			continue
		p = r['prop']
		for cls, b in arm_boxes:
			if cls == 'background':
				continue
			if (b[0] - pad) <= p['cx'] <= (b[2] + pad) and (b[1] - pad) <= p['cy'] <= (b[3] + pad):
				fp += 1
				break
	return res, fp


def main():
	ap = argparse.ArgumentParser()
	ap.add_argument('--ini', default='projects/drone/BehaveAI_settings.ini')
	ap.add_argument('--conf', type=float, default=0.5, help='production conf for all arms')
	ap.add_argument('--limit', type=int, default=0)
	ap.add_argument('--arms', default='all', help='comma list of fullframe640,crop_detect,cls640')
	ap.add_argument('--crop-model', default=None, help='default detect_crops_640/runs/crop_motion/weights/best.pt')
	args = ap.parse_args()
	cfg = cd.load_config(args.ini)
	crops = os.path.join(cfg['project_dir'], 'detect_crops_640')

	man = list(csv.DictReader(open(os.path.join(crops, 'manifest.csv'))))
	val_bases = sorted({r['file'].rsplit('_', 2)[0] for r in man if r['split'] == 'val' and r['file']})
	if args.limit:
		val_bases = val_bases[:args.limit]
	rows = gt_rows(cfg, val_bases)
	print(f"val frames resolved: {len(rows)} / {len(val_bases)}")

	from ultralytics import YOLO
	arms = {
		'fullframe640': YOLO(os.path.join(cfg['project_dir'], 'model_primary_motion', 'train', 'weights', 'best.pt')),
		'crop_detect': YOLO(args.crop_model or os.path.join(crops, 'runs', 'crop_motion', 'weights', 'best.pt')),
	}
	cls_cands = [os.path.join(cfg['project_dir'], 'crops_224', 'runs', 'cls_motion640', 'weights', 'best.pt'),
	             os.path.join(cfg['project_dir'], '..', '..', 'runs', 'classify', 'projects', 'drone',
	                          'crops_224', 'runs', 'cls_motion640', 'weights', 'best.pt')]
	cls_path = next((p for p in cls_cands if os.path.exists(p)), cls_cands[0])
	if os.path.exists(cls_path):
		arms['cls640'] = YOLO(cls_path)
	else:
		print(f"WARN: cls640 weights not found, tried: {cls_cands}")
	if args.arms != 'all':
		wanted = {a.strip() for a in args.arms.split(',') if a.strip()}
		missing = wanted - set(arms)
		if missing:
			print(f"WARN: requested arms unavailable: {sorted(missing)}")
		arms = {k: v for k, v in arms.items() if k in wanted}

	out_path = os.path.join(crops, 'eval_three_arm.json')
	out = {'conf': args.conf, 'iou_gate': IOU_GATE, 'frames': len(rows), 'arms': {}}
	if args.arms != 'all' and os.path.exists(out_path):
		with open(out_path) as f:
			out = json.load(f)
		out['frames'] = len(rows)
	for name, model in arms.items():
		hits, fp_total, n_bg = {}, 0, 0
		for row in rows:
			img = cv2.imread(row['img'])
			if name == 'fullframe640':
				boxes = []
				for o in model.predict(img, imgsz=640, conf=args.conf, verbose=False):
					for b, c in zip(o.boxes.xyxy.cpu().numpy().tolist(), o.boxes.cls.cpu().numpy().tolist()):
						boxes.append((cfg['motion_classes'][int(c)], tuple(b)))
			elif name == 'crop_detect':
				def cb(crops_, _m=model):
					outp = []
					for o in _m.predict(crops_, imgsz=640, conf=args.conf, verbose=False):
						per = []
						for b, cf, c in zip(o.boxes.xyxy.cpu().numpy().tolist(),
						                    o.boxes.conf.cpu().numpy().tolist(),
						                    o.boxes.cls.cpu().numpy().tolist()):
							per.append((cfg['motion_classes'][int(c)], float(cf), *b))
						outp.append(per)
					return outp
				sug = anno_suggest.crop_detect_suggestions(img, cb, conf_min=args.conf, nms_iou=0.5)
				boxes = [(c, (x1, y1, x2, y2)) for _cf, c, x1, y1, x2, y2 in sug]
			else:  # cls640: proposal geometry + cls label
				props = row['props']
				origins = anno_suggest.cluster_windows(props, img.shape[1], img.shape[0], win=640)
				crops_ = [img[y:y + 640, x:x + 640] for (x, y) in origins]
				boxes = []
				if crops_:
					for (x0, y0), o in zip(origins, model.predict(crops_, imgsz=640, verbose=False, batch=16)):
						cls = o.names[int(o.probs.top1)]
						if cls != 'background' and float(o.probs.top1conf) >= args.conf:
							p = min(props, key=lambda q: (q['cx'] - (x0 + 320)) ** 2 + (q['cy'] - (y0 + 320)) ** 2)
							pad = 16
							boxes.append((cls, (p['x'] - pad, p['y'] - pad, p['x'] + p['w'] + pad, p['y'] + p['h'] + pad)))
			res, fp = score(boxes, row['gts'], row['props'])
			for k, v in res.items():
				hits.setdefault(k.split(':')[0], [0, 0])
				hits[k.split(':')[0]][1] += 1
				if v:
					hits[k.split(':')[0]][0] += 1
			fp_total += fp
			n_bg += sum(1 for r in cd.match_proposals_to_gt(row['props'], row['gts'])[0] if r['status'] == 'background')
		out['arms'][name] = {
			'per_class_correct_of_gt': {c: {'correct': a, 'gt': b, 'rate': a / b if b else None}
		                                    for c, (a, b) in hits.items()},
			'bg_fp': {'fp': fp_total, 'proposals': n_bg,
			          'rate': fp_total / n_bg if n_bg else None}}
		print(name, json.dumps(out['arms'][name], ensure_ascii=False))

	with open(out_path, 'w') as f:
		json.dump(out, f, ensure_ascii=False, indent=1)
	print(f"-> {out_path}")
	return 0


if __name__ == '__main__':
	sys.exit(main())
