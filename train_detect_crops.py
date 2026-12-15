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
	metrics = {'data': args.data, 'base': args.base, 'epochs': epochs, 'imgsz': args.imgsz,
	           'mAP50': float(rd.get('metrics/mAP50', 0)),
	           'mAP50_95': float(rd.get('metrics/mAP50-95', 0)),
	           'per_class_map50': {res.names[i]: float(v) for i, v in enumerate(rd.get('metrics/mAP50(B)', [0]))}
	           if 'metrics/mAP50(B)' in rd else None}
	if save_dir and os.path.isdir(save_dir):
		with open(os.path.join(save_dir, 'metrics.json'), 'w') as f:
			json.dump(metrics, f, ensure_ascii=False, indent=1)
		print(f"metrics -> {save_dir}/metrics.json: mAP50={metrics['mAP50']:.4f} "
		      f"mAP50-95={metrics['mAP50_95']:.4f} per-class={metrics['per_class_map50']}")
	return 0


if __name__ == '__main__':
	sys.exit(main())
