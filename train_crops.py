#!/usr/bin/env python3
"""
Train/eval the 224-crop cls arms (rgb | motion) built by crop_dataset.py.

Ultralytics cls needs <data>/{train,val}/<class>/; our storage is class-first,
so we materialise a symlink mirror tree first (no data duplication).

Usage:
	python train_crops.py --crops projects/drone/crops_224 --arm rgb [--smoke]
	                      [--epochs 100] [--bg-keep 3]
	--bg-keep N : subsample background to N x largest target-class count per split
"""
import argparse
import collections
import json
import os
import random
import shutil
import sys


def build_view(crops_dir, arm, bg_keep_factor, view_root):
	src = os.path.join(crops_dir, arm)
	dst = os.path.join(view_root, arm)
	if os.path.isdir(dst):
		shutil.rmtree(dst)
	counts = {}
	for split in ('train', 'val'):
		for cls in os.listdir(src):
			d = os.path.join(src, cls, split)
			if os.path.isdir(d):
				counts[(cls, split)] = len(os.listdir(d))
	target_max = max((n for (c, s), n in counts.items() if c != 'background' and s == 'train'), default=0)
	manifest = {'arm': arm, 'counts_before': {f"{c}/{s}": n for (c, s), n in sorted(counts.items())},
	            'bg_targets': {}}
	for split in ('train', 'val'):
		for cls in sorted(os.listdir(src)):
			src_dir = os.path.join(src, cls, split)
			if not os.path.isdir(src_dir):
				continue
			files = sorted(f for f in os.listdir(src_dir) if f.endswith('.jpg'))
			if cls == 'background' and target_max:
				# per-split cap: factor x largest target class (train-side reference)
				cap = max(1, int(bg_keep_factor * target_max))
				if len(files) > cap:
					files = sorted(random.Random(42).sample(files, cap))
				manifest['bg_targets'][split] = len(files)
			out_cls = os.path.join(dst, split, cls)
			os.makedirs(out_cls, exist_ok=True)
			for fn in files:
				os.symlink(os.path.abspath(os.path.join(src_dir, fn)), os.path.join(out_cls, fn))
	with open(os.path.join(view_root, f'{arm}_view_manifest.json'), 'w') as f:
		json.dump(manifest, f, ensure_ascii=False, indent=1)
	return dst, manifest


def main():
	ap = argparse.ArgumentParser()
	ap.add_argument('--crops', required=True)
	ap.add_argument('--arm', choices=['rgb', 'motion'], required=True)
	ap.add_argument('--epochs', type=int, default=100)
	ap.add_argument('--smoke', action='store_true', help='5 epochs, pipeline check only')
	ap.add_argument('--bg-keep', type=float, default=3.0)
	args = ap.parse_args()
	args.crops = os.path.abspath(args.crops)

	view_root = os.path.join(args.crops, '_clsview')
	os.makedirs(view_root, exist_ok=True)
	data, mf = build_view(args.crops, args.arm, args.bg_keep, view_root)
	print(f"view: {data}")
	print(f"counts: {mf['counts_before']}")
	print(f"background after subsample: {mf['bg_targets']}")

	from ultralytics import YOLO
	epochs = 5 if args.smoke else args.epochs
	model = YOLO('yolo26n-cls.pt')
	model.train(data=data, epochs=epochs, imgsz=224, cache='ram',
	            project=os.path.join(args.crops, 'runs'), name=f'cls_{args.arm}{"_smoke" if args.smoke else ""}',
	            exist_ok=True, seed=0)
	save_dir = getattr(model.trainer, 'save_dir', None)
	res = model.val(data=data, project=os.path.join(args.crops, 'runs'),
	                name=f'cls_{args.arm}{"_smoke" if args.smoke else ""}_val', exist_ok=True)
	metrics = {'arm': args.arm, 'epochs': epochs,
	           'view_manifest': mf,
	           'top1': float(res.results_dict.get('metrics/accuracy_top1', 0)),
	           'top5': float(res.results_dict.get('metrics/accuracy_top5', 0))}
	for base in (save_dir, os.path.join(args.crops, 'runs')):
		if base and os.path.isdir(str(base)):
			with open(os.path.join(str(base), 'metrics.json'), 'w') as f:
				json.dump(metrics, f, ensure_ascii=False, indent=1)
			print(f"metrics -> {os.path.join(str(base), 'metrics.json')}: top1={metrics['top1']:.4f} top5={metrics['top5']:.4f}")
			break


if __name__ == '__main__':
	sys.exit(main())
