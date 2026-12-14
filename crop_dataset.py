#!/usr/bin/env python3
"""
224-crop dataset pipeline for BehaveAI projects (stage-A experiment).

BE hot-region proposals on the saved 4K pseudo-colour motion images, matched
against existing motion GT boxes, cropped as 224x224 from BOTH the RGB source
frame and the motion image, for a drone/bird/background cls model.

Usage:
	python crop_dataset.py --ini path/to/project/BehaveAI_settings.ini [--out DIR]
	                       [--hot-thresh 30] [--min-area 8]
	                       [--limit-frames N] [--dry-run]

See docs/plans/2026-12-14-224-crop-pipeline-plan.md
"""
import argparse
import configparser
import glob
import os
import re
import sys

import cv2

from proposal import hot_proposals

CROP = 224
MATCH_PAD = 8  # px expansion of GT box for the "proposal center inside" test


def load_frame_gt(label_path, motion_classes, W, H):
	"""Parse a YOLO txt into pixel boxes [{cls, cls_name, x1,y1,x2,y2}] (motion-local ids)."""
	gts = []
	with open(label_path) as f:
		for line in f:
			parts = line.split()
			if len(parts) < 5:
				continue
			c = int(float(parts[0]))
			xc, yc, bw, bh = map(float, parts[1:5])
			if c >= len(motion_classes):
				continue
			x1, y1 = (xc - bw / 2) * W, (yc - bh / 2) * H
			x2, y2 = (xc + bw / 2) * W, (yc + bh / 2) * H
			gts.append({'cls': c, 'cls_name': motion_classes[c],
			            'x1': x1, 'y1': y1, 'x2': x2, 'y2': y2})
	return gts


def match_proposals_to_gt(props, gts, pad=MATCH_PAD):
	"""Best proposal per GT inherits its class; sibling hits are discarded (they are
	trail fragments of an already-labelled object, NOT valid background);
	unmatched proposals are background; GTs never hit are misses.
	Returns (records, stats)."""
	per_gt = {}
	tagged = {}
	for i, p in enumerate(props):
		hit = None
		for j, g in enumerate(gts):
			if (g['x1'] - pad) <= p['cx'] <= (g['x2'] + pad) and (g['y1'] - pad) <= p['cy'] <= (g['y2'] + pad):
				hit = j
				break
		if hit is None:
			tagged[i] = ('background', None)
		else:
			tagged[i] = ('hit', hit)
			if hit not in per_gt or p['area'] > props[per_gt[hit]]['area']:
				per_gt[hit] = i
	records, stats = [], {'proposals': len(props), 'gts': len(gts),
	                      'labelled': 0, 'discarded': 0, 'background': 0, 'missed_gt': 0}
	for j in range(len(gts)):
		if j not in per_gt:
			stats['missed_gt'] += 1
	for i, p in enumerate(props):
		kind, gt_j = tagged[i]
		if kind == 'background':
			label, status = 'background', 'background'
			stats['background'] += 1
		elif per_gt.get(gt_j) == i:
			label, status = gts[gt_j]['cls_name'], 'labelled'
			stats['labelled'] += 1
		else:
			label, status = None, 'discarded'
			stats['discarded'] += 1
		records.append({'prop_idx': i, 'prop': p, 'label': label, 'status': status})
	return records, stats


def run_stats(frames, cfg, args):
	"""Per-frame proposal + matching stats on saved motion images (no cropping)."""
	totals = {'frames': 0, 'proposals': 0, 'labelled': 0, 'discarded': 0,
	          'background': 0, 'missed_gt': 0, 'gts': 0}
	class_counts = {}
	size = None
	for fr in frames:
		mj = os.path.join(cfg['project_dir'], 'annot_motion', 'images', fr['split'], fr['base'] + '.jpg')
		img = cv2.imread(mj)
		if img is None:
			print(f"  skip (no image): {fr['base']}")
			continue
		if size is None:
			size = (img.shape[1], img.shape[0])
			print(f"image size: {size[0]}x{size[1]}")
		W, H = img.shape[1], img.shape[0]
		gts = load_frame_gt(fr['label_path'], cfg['motion_classes'], W, H)
		props = hot_proposals(img, args.hot_thresh, args.min_area)
		_, st = match_proposals_to_gt(props, gts)
		totals['frames'] += 1
		for k in ('proposals', 'labelled', 'discarded', 'background', 'gts', 'missed_gt'):
			totals[k] += st[k]
		for r_g in gts:
			class_counts[r_g['cls_name']] = class_counts.get(r_g['cls_name'], 0) + 1
		print(f"  {fr['base']}: props={st['proposals']:>3} labelled={st['labelled']} "
		      f"disc={st['discarded']} bg={st['background']} missed_gt={st['missed_gt']}")
	recall = (totals['gts'] - totals['missed_gt']) / totals['gts'] if totals['gts'] else 0
	print(f"\n== totals ({totals['frames']} frames) ==")
	print(f"GT classes: {class_counts}")
	print(f"proposals/frame: {totals['proposals']/max(1,totals['frames']):.1f}")
	print(f"BE 提议器对 GT 的召回: {recall:.3f}  ({totals['gts']-totals['missed_gt']}/{totals['gts']})")
	print(f"labelled={totals['labelled']} discarded={totals['discarded']} background={totals['background']}")
	return 0


def _selftest():
	gts = [
		{'cls': 0, 'cls_name': 'drone', 'x1': 100, 'y1': 100, 'x2': 150, 'y2': 130},
		{'cls': 1, 'cls_name': 'bird', 'x1': 400, 'y1': 200, 'x2': 480, 'y2': 240},
		{'cls': 0, 'cls_name': 'drone', 'x1': 700, 'y1': 700, 'x2': 720, 'y2': 720},
	]
	props = [
		{'cx': 120, 'cy': 115, 'area': 100, 'x': 110, 'y': 105, 'w': 20, 'h': 15},  # A -> drone
		{'cx': 130, 'cy': 120, 'area': 50, 'x': 125, 'y': 115, 'w': 10, 'h': 10},   # B -> discarded
		{'cx': 440, 'cy': 220, 'area': 80, 'x': 430, 'y': 210, 'w': 25, 'h': 20},   # C -> bird
		{'cx': 50, 'cy': 500, 'area': 60, 'x': 40, 'y': 490, 'w': 15, 'h': 15},     # D -> background
	]
	recs, st = match_proposals_to_gt(props, gts, pad=8)
	by_idx = {r['prop_idx']: r for r in recs}
	assert by_idx[0]['label'] == 'drone' and by_idx[0]['status'] == 'labelled'
	assert by_idx[1]['status'] == 'discarded'
	assert by_idx[2]['label'] == 'bird'
	assert by_idx[3]['label'] == 'background'
	assert st == {'proposals': 4, 'gts': 3, 'labelled': 2, 'discarded': 1,
	              'background': 1, 'missed_gt': 1}, st
	print("ok")



def resolve_project_path(project_dir, value, fallback):
	if value is None or str(value).strip() == '':
		value = fallback
	value = str(value)
	if os.path.isabs(value):
		return os.path.normpath(value)
	return os.path.normpath(os.path.join(project_dir, value))


def load_config(ini_path):
	"""Read project INI; return dict with paths, motion class names and render params."""
	config = configparser.ConfigParser()
	config.optionxform = str
	config.read(ini_path)
	if not config.defaults():
		raise SystemExit(f"ERROR: no [DEFAULT] section in {ini_path}")
	d = config['DEFAULT']

	def lst(key):
		s = d.get(key, '0').strip()
		return [] if s == '0' else [x.strip() for x in s.split(',') if x.strip()]

	motion_classes = lst('primary_motion_classes')
	if not motion_classes:
		raise SystemExit("ERROR: primary_motion_classes is empty; nothing to label crops with")

	return {
		'project_dir': os.path.dirname(os.path.abspath(ini_path)),
		'input_dir': resolve_project_path(os.path.dirname(os.path.abspath(ini_path)),
		                                  d.get('input_dir'), 'input'),
		'motion_classes': motion_classes,
		'render': {k: d.get(k) for k in ('strategy', 'expA', 'expB', 'lum_weight',
		                                  'rgb_multipliers', 'frame_skip',
		                                  'motion_threshold', 'chromatic_tail_only')},
	}


def enumerate_frames(project_dir):
	"""Return list of dicts {split, video, frame, n_gt} from annot_motion labels."""
	frames = []
	for split in ('train', 'val'):
		for lf in sorted(glob.glob(os.path.join(project_dir, 'annot_motion', 'labels', split, '*.txt'))):
			base = os.path.basename(lf)[:-4]
			m = re.match(r'(.+)_(\d+)$', base)
			if not m:
				continue
			with open(lf) as f:
				n_gt = sum(1 for line in f if line.strip())
			frames.append({'split': split, 'video': m.group(1),
			               'frame': int(m.group(2)), 'n_gt': n_gt,
			               'label_path': lf, 'base': base})
	frames.sort(key=lambda r: (r['video'], r['frame']))
	return frames


def main():
	ap = argparse.ArgumentParser(description='BehaveAI 224-crop dataset builder')
	ap.add_argument('--ini', default=None, help='path to project BehaveAI_settings.ini')
	ap.add_argument('--out', default=None, help='output dir (default: <project>/crops_224)')
	ap.add_argument("--hot-thresh", type=int, default=60)
	ap.add_argument("--min-area", type=int, default=50)
	ap.add_argument('--limit-frames', type=int, default=0, help='max frames with GT to process (0=all)')
	ap.add_argument('--dry-run', action='store_true', help='print plan, write nothing')
	ap.add_argument('--stats', type=int, default=0, help='run proposal+matching stats on N frames, no crops')
	ap.add_argument('--selftest', action='store_true')
	args = ap.parse_args()

	if args.selftest:
		return _selftest()
	if not args.ini:
		ap.error('--ini is required for pipeline modes')
	if not os.path.isfile(args.ini):
		raise SystemExit(f"ERROR: INI not found: {args.ini}")
	cfg = load_config(args.ini)
	out_dir = args.out or os.path.join(cfg['project_dir'], 'crops_224')

	frames = enumerate_frames(cfg['project_dir'])
	with_gt = [f for f in frames if f['n_gt'] > 0]
	empty = [f for f in frames if f['n_gt'] == 0]
	if args.limit_frames > 0:
		with_gt = with_gt[:args.limit_frames]

	videos = sorted({f['video'] for f in with_gt})
	print(f"project      : {cfg['project_dir']}")
	print(f"classes      : {cfg['motion_classes']}")
	print(f"render params: {cfg['render']}")
	print(f"out dir      : {out_dir}")
	print(f"hot-thresh={args.hot_thresh}  min-area={args.min_area}  crop={CROP}")
	print(f"frames: {len(with_gt)} with GT, {len(empty)} background-only, videos: {videos}")
	for v in videos:
		n = sum(1 for f in with_gt if f['video'] == v)
		ftotal = sum(1 for f in frames if f['video'] == v)
		print(f"  {v}: {n} GT frames / {ftotal} total, "
		      f"input mp4 {'FOUND' if os.path.exists(os.path.join(cfg['input_dir'], v + '.mp4')) else 'MISSING'}")
	if args.dry_run:
		print("dry-run: nothing written")
		return 0

	if args.stats > 0:
		return run_stats(with_gt[:args.stats], cfg, args)

	# T4 plug-in point (crop writing) runs below this line
	print("ERROR: crop writing not yet implemented (T4 in plan)")
	return 1


if __name__ == '__main__':
	sys.exit(main())
