#!/usr/bin/env python3
"""
Train/eval the crop-domain detect model (plan T2). Cold start from yolo26n.pt —
the full-frame weights are out of distribution for native-res crops, warm start
is deliberately NOT used (user-approved plan default).

Usage:
	python3 train_detect_crops.py --data projects/drone/detect_crops_640 [--smoke] [--epochs 100]
Outputs:
	<project>/runs/detect/crop_motion{,_smoke}/ + metrics.json + per-class val table
"""
import argparse
import json
import os
import sys


def main():
	ap = argparse.ArgumentParser()
	ap.add_argument('--data', required=True)
	ap.add_argument('--base', default='yolo26n.pt')
	ap.add_argument('--epochs', type=int, default=100)
	ap.add_argument('--smoke', action='store_true', help='5 epochs pipeline gate only')
	ap.add_argument('--imgsz', type=int, default=640)
	ap.add_argument('--name', default=None)
	args = ap.parse_args()
	args.data = os.path.abspath(args.data)

	from ultralytics import YOLO
	epochs = 5 if args.smoke else args.epochs
	name = args.name or f"crop_motion{'_smoke' if args.smoke else ''}"
	model = YOLO(args.base)
	model.train(data=args.data, epochs=epochs, imgsz=args.imgsz, cache='ram',
	            project=os.path.join(os.path.dirname(args.data), 'runs'),
	            name=name, exist_ok=True, seed=0)
	save_dir = str(getattr(model.trainer, 'save_dir', ''))
	res = model.val(data=args.data, project=os.path.join(os.path.dirname(args.data), 'runs'),
	                name=name + '_val', exist_ok=True)
	rd = res.results_dict
	try:
		# ultralytics>=8.3: per-class scores live on res.box matrices, not rd lists
		support = {}
		lbl_dir = os.path.join(args.data, 'labels', 'val')
		for fn in os.listdir(lbl_dir):
			if fn.endswith('.txt'):
				for line in open(os.path.join(lbl_dir, fn)):
					if line.strip():
						cid = int(line.split()[0])
						support[res.names[cid]] = support.get(res.names[cid], 0) + 1
		per_class = {res.names[i]: {'precision': float(res.box.p[i]), 'recall': float(res.box.r[i]),
		                            'mAP50': float(res.box.ap50[i]), 'mAP50_95': float(res.box.ap[i]),
		                            'support': support.get(res.names[i])}
		             for i in range(len(res.box.p))}
	except (AttributeError, TypeError, IndexError, KeyError):
		per_class = None
	metrics = {'data': args.data, 'base': args.base, 'epochs': epochs, 'imgsz': args.imgsz,
	           'mAP50': float(rd.get('metrics/mAP50(B)', 0)),
	           'mAP50_95': float(rd.get('metrics/mAP50-95(B)', rd.get('metrics/mAP50-95', 0))),
	           'precision': float(rd.get('metrics/precision(B)', 0)),
	           'recall': float(rd.get('metrics/recall(B)', 0)),
	           'per_class': per_class}
	if save_dir and os.path.isdir(save_dir):
		with open(os.path.join(save_dir, 'metrics.json'), 'w') as f:
			json.dump(metrics, f, ensure_ascii=False, indent=1)
		print(f"metrics -> {save_dir}/metrics.json: mAP50={metrics['mAP50']:.4f} "
		      f"mAP50-95={metrics['mAP50_95']:.4f} P={metrics['precision']:.4f} R={metrics['recall']:.4f} "
		      f"per-class={metrics['per_class']}")
	return 0


if __name__ == '__main__':
	sys.exit(main())
