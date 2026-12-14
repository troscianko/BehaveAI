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

CROP = 224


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
	ap.add_argument('--ini', required=True, help='path to project BehaveAI_settings.ini')
	ap.add_argument('--out', default=None, help='output dir (default: <project>/crops_224)')
	ap.add_argument('--hot-thresh', type=int, default=30)
	ap.add_argument('--min-area', type=int, default=8)
	ap.add_argument('--limit-frames', type=int, default=0, help='max frames with GT to process (0=all)')
	ap.add_argument('--dry-run', action='store_true', help='print plan, write nothing')
	args = ap.parse_args()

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

	# T2+ plug-in points (proposal.py, matching, crops) run below this line
	print("ERROR: pipeline stages not yet implemented (T2+ in plan)")
	return 1


if __name__ == '__main__':
	sys.exit(main())
