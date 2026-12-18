#!/usr/bin/env python3
"""
224-crop dataset pipeline for BehaveAI projects (stage-A experiment).

BE hot-region proposals on the saved 4K pseudo-colour motion images, matched
against existing motion GT boxes, cropped as 224x224 from BOTH the RGB source
frame and the motion image, for a drone/bird/background cls model.

Usage:
	python crop_dataset.py --ini path/to/project/BehaveAI_settings.ini [--out DIR]
	                       [--hot-thresh 60] [--min-area 12]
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

from proposal import hot_proposals, HOT_THRESH, MIN_AREA
import video_alias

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
		'video_aliases': video_alias.parse_aliases(d.get('video_label_aliases', '')),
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


def crop_topleft(cx, cy, W, H, size=CROP):
	"""224 crop centred on (cx, cy), clamped INSIDE the frame (shift, never pad/scale)."""
	x = int(round(cx - size / 2))
	y = int(round(cy - size / 2))
	x = max(0, min(W - size, x))
	y = max(0, min(H - size, y))
	return x, y


def assign_runs(frames, run_len=5, val_every=5):
	"""Split by whole consecutive runs per video (run_len frames each);
	every val_every-th run goes to val -> ~20% and no twin-frame leakage."""
	out = []
	by_video = {}
	for f in frames:
		by_video.setdefault(f['video'], []).append(f)
	for vid in sorted(by_video):
		fs = sorted(by_video[vid], key=lambda r: r['frame'])
		for i in range(0, len(fs), run_len):
			chunk = fs[i:i + run_len]
			split = 'val' if (i // run_len) % val_every == val_every - 1 else 'train'
			for f in chunk:
				g = dict(f)
				g['split'] = split
				out.append(g)
	return out


def write_crops(frames, cfg, args, out_dir):
	"""Crop labelled/background proposals from RGB (video decode) and motion (saved jpg)."""
	manifest_path = os.path.join(out_dir, 'manifest.csv')
	rows = []
	caps = {}
	frame_ptrs = {}  # video -> next sequential read index
	for f in frames:
		frame_ptrs.setdefault(f['video'], 0)

	for f in frames:
		mj = os.path.join(cfg['project_dir'], 'annot_motion', 'images', 'train', f['base'] + '.jpg')
		if not os.path.exists(mj):
			mj = mj.replace('/train/', '/val/')
		mimg = cv2.imread(mj)
		if mimg is None:
			print(f"  skip (motion jpg missing): {f['base']}")
			continue
		W, H = mimg.shape[1], mimg.shape[0]
		gts = load_frame_gt(f['label_path'], cfg['motion_classes'], W, H) if f['n_gt'] else []
		props = hot_proposals(mimg, args.hot_thresh, args.min_area)
		recs, _st = match_proposals_to_gt(props, gts)

		# RGB frame: sequential advance-decode to target frame (exact, no seek drift)
		rgb = None
		mp4 = os.path.join(cfg['input_dir'], f['video'] + '.mp4')
		if os.path.exists(mp4):
			if f['video'] not in caps:
				c = cv2.VideoCapture(mp4)
				caps[f['video']] = c
				frame_ptrs[f['video']] = 0
			cap = caps[f['video']]
			ptr = frame_ptrs[f['video']]
			if f['frame'] < ptr:  # frames sorted ascending per video; only on video switch
				cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
				ptr = 0
			while ptr < f['frame']:
				ok, _ = cap.read()
				if not ok:
					break
				ptr += 1
			ok, rgb = cap.read()
			if ok:
				ptr += 1
			else:
				rgb = None
			frame_ptrs[f['video']] = ptr
		if rgb is not None and (rgb.shape[1], rgb.shape[0]) != (W, H):
			rgb = cv2.resize(rgb, (W, H))

		for r in recs:
			if r['status'] == 'discarded':
				continue
			p = r['prop']
			x, y = crop_topleft(p['cx'], p['cy'], W, H)
			name = f"{f['base']}_{r['prop_idx']}.jpg"
			for arm, img in (('rgb', rgb), ('motion', mimg)):
				if img is None:
					continue
				dst = os.path.join(out_dir, arm, r['label'], f['split'])
				os.makedirs(dst, exist_ok=True)
				cv2.imwrite(os.path.join(dst, name), img[y:y + CROP, x:x + CROP])
			rows.append([f['video'], f['frame'], f['split'], r['prop_idx'], r['label'],
			             r['status'], round(p['cx']), round(p['cy']), p['area'],
			             'rgb' if rgb is not None else 'motion_only', name])
	for c in caps.values():
		c.release()
	import csv as _csv
	with open(manifest_path, 'w', newline='') as fh:
		w = _csv.writer(fh)
		w.writerow(['video', 'frame', 'split', 'prop_idx', 'label', 'status',
		            'cx', 'cy', 'area', 'arms', 'file'])
		w.writerows(rows)
	print(f"\nmanifest: {manifest_path} ({len(rows)} rows)")
	return rows


def contact_sheet(rows, cfg, out_dir, per_cell=8):
	"""One review sheet per arm: rows=classes, 2x nearest upscale, red X = crop centre."""
	import numpy as np
	arms = ('rgb', 'motion')
	labels = list(cfg['motion_classes']) + ['background']
	for arm in arms:
		cells, titles = [], []
		for lab in labels:
			cands = [r for r in rows if r[4] == lab and r[9] == 'rgb' and r[2] == 'val'] \
				if arm == 'rgb' else [r for r in rows if r[4] == lab and r[2] == 'val']
			cands = cands[:per_cell]
			for r in cands:
				p = os.path.join(out_dir, arm, lab, r[2], r[10])
				im = cv2.imread(p)
				if im is None:
					continue
				im = cv2.resize(im, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
				cv2.drawMarker(im, (CROP, CROP), (0, 0, 255), cv2.MARKER_CROSS, 30, 2)
				cells.append(im)
				titles.append(f"{lab} {r[0][-11:]}#{r[1]}")
		if not cells:
			continue
		w = 4
		hs = [cells[i:i + w] for i in range(0, len(cells), w)]
		pad = 6
		rows_imgs = []
		for hrow in hs:
			h = max(c.shape[0] for c in hrow)
			pieces = []
			for c in hrow:
				canvas = np.full((h, CROP * 2, 3), 30, np.uint8)
				canvas[:c.shape[0], :c.shape[1]] = c
				pieces.append(canvas)
			while len(pieces) < w:
				pieces.append(np.full((h, CROP * 2, 3), 30, np.uint8))
			rows_imgs.append(np.hstack(pieces))
		sheet = np.vstack([np.concatenate([r, np.full((pad, r.shape[1], 3), 30, np.uint8)], 0) for r in rows_imgs])
		out = os.path.join(out_dir, 'review', f'sheet_{arm}.jpg')
		os.makedirs(os.path.dirname(out), exist_ok=True)
		cv2.imwrite(out, sheet)
		print(f"contact sheet ({arm}, val crops, {len(cells)} cells) -> {out}  [判读待用户复核]")


def main():
	ap = argparse.ArgumentParser(description='BehaveAI 224-crop dataset builder')
	ap.add_argument('--ini', default=None, help='path to project BehaveAI_settings.ini')
	ap.add_argument('--out', default=None, help='output dir (default: <project>/crops_224)')
	ap.add_argument("--hot-thresh", type=int, default=HOT_THRESH)
	ap.add_argument("--min-area", type=int, default=MIN_AREA)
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

	all_frames = with_gt + empty
	assigned = assign_runs(all_frames)
	os.makedirs(out_dir, exist_ok=True)
	rows = write_crops(assigned, cfg, args, out_dir)
	contact_sheet(rows, cfg, out_dir)
	print("done")
	return 0


if __name__ == '__main__':
	sys.exit(main())
