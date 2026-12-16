#!/usr/bin/env python3
"""
Window-level QC contact sheets for the crop dataset (bg batch first priority).

Renders what the model actually eats: images/<split> + labels/<split>, plus a
FOREIGN-GT overlay mapped from the source 4K labels (any GT visible inside the
window but NOT labelled in its txt is drawn orange with "?"). On bg sheets an
orange box is by definition a purity-gate bug (structural assertion); on target
sheets it flags partially-visible unlabelled objects.

Sheets: review/qc_{split}_bg_p{NN}.jpg first, then per-class target sheets,
cells in (video, frame) order so temporal runs sit together. Caption = window
file name (remappable to 4K through manifest.csv). Judgement belongs to the user.

Usage: python3 qc_crops.py --data projects/drone/detect_crops_640 [--only bg] [--grid 4x3]
"""
import argparse
import csv
import os
import sys
import time
from collections import defaultdict

import cv2
import numpy as np

import crop_dataset as cd

MARGIN = 6
CAPTION_H = 22
OK = (0, 200, 0)      # labelled boxes (green)
BAD = (0, 140, 255)   # GT visible but unlabelled (orange)
PAGE_FLAG = (0, 220, 220)


def load_names(dataset_yaml):
	names = {}
	for line in open(dataset_yaml):
		p = line.strip()
		if p and p[0].isdigit() and ':' in p:
			i, n = p.split(':', 1)
			names[int(i)] = n.strip()
	return names


def cell(img_path, boxes, foreign, scale):
	im = cv2.imread(img_path)
	if im is None:
		return None
	for g in boxes:  # labelled: (cls_name, x1,y1,x2,y2)
		cv2.rectangle(im, (int(g[1]), int(g[2])), (int(g[3]), int(g[4])), OK, 2)
		cv2.putText(im, g[0], (int(g[1]), max(12, int(g[2]) - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, OK, 1, cv2.LINE_AA)
	for g in foreign:
		cv2.rectangle(im, (int(g[1]), int(g[2])), (int(g[3]), int(g[4])), BAD, 2)
		cv2.putText(im, '?' + g[0], (int(g[1]), max(12, int(g[2]) - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, BAD, 1, cv2.LINE_AA)
	if scale != 1.0:
		d = cv2.resize(im, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
	else:
		d = im
	cell_w = d.shape[1]
	out = np.full((d.shape[0] + CAPTION_H, cell_w, 3), 24, np.uint8)
	out[:d.shape[0]] = d
	cv2.putText(out, os.path.basename(img_path)[:44], (3, d.shape[0] + 16),
	            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1, cv2.LINE_AA)
	return out


def page(cells, cols, scale):
	cw = max(c.shape[1] for c in cells)
	rows = []
	for i in range(0, len(cells), cols):
		rs = cells[i:i + cols]
		while len(rs) < cols:
			rs.append(np.full_like(cells[0], 24))
		rows.append(np.hstack([np.pad(r, ((0, 0), (MARGIN, MARGIN), (0, 0)), constant_values=120) for r in rs]))
	return np.vstack(rows)


def main():
	ap = argparse.ArgumentParser()
	ap.add_argument('--data', default='projects/drone/detect_crops_640')
	ap.add_argument('--ini', default='projects/drone/BehaveAI_settings.ini')
	ap.add_argument('--only', default='all', choices=['bg', 'target', 'all'])
	ap.add_argument('--grid', default='4x3')
	ap.add_argument('--split', default='all')
	ap.add_argument('--sample', type=int, default=0, help='cap windows per class (quick look)')
	args = ap.parse_args()
	cols, rows = (int(v) for v in args.grid.lower().split('x'))
	per_page = cols * rows
	cfg = cd.load_config(args.ini)
	names = load_names(os.path.join(args.data, 'dataset.yaml'))

	man = list(csv.DictReader(open(os.path.join(args.data, 'manifest.csv'))))
	wins = {}  # (split,file) -> {'x0','y0','base','label','gt':[]}
	for r in man:
		if not r['file'] or (args.split != 'all' and r['split'] != args.split):
			continue
		key = (r['split'], r['file'])
		w = wins.setdefault(key, {'x0': int(r['win_x0']), 'y0': int(r['win_y0']),
		                         'video': r['video'], 'frame': r['frame'], 'boxes': [], 'status': r['status']})
		if r['status'] == 'kept':
			w['boxes'].append((r['label'], float(r['x1']), float(r['y1']), float(r['x2']), float(r['y2'])))

	frame_cache = {}
	def frame_gts(base):
		if base not in frame_cache:
			lp = None
			for sp in ('train', 'val'):
				p = os.path.join(cfg['project_dir'], 'annot_motion', 'labels', sp, base + '.txt')
				if os.path.exists(p):
					lp = p
			frame_cache[base] = cd.load_frame_gt(lp, list(names.values()), 3840, 2160) if lp else []
		return frame_cache[base]

	out_dir = os.path.join(args.data, 'review')
	os.makedirs(out_dir, exist_ok=True)
	# 每次先清旧页：移入 review/_prev/<ts>/，防查看器翻页时新旧页混看（p29 实锤）
	old = [f for f in os.listdir(out_dir) if f.startswith('qc_') and f.endswith('.jpg')]
	if old:
		prev = os.path.join(out_dir, '_prev', time.strftime('%Y%m%d-%H%M%S'))
		os.makedirs(prev, exist_ok=True)
		for f in old:
			os.replace(os.path.join(out_dir, f), os.path.join(prev, f))
		print(f"旧页清出 {len(old)} 张 -> {prev}")
	groups = defaultdict(list)
	for (sp, fn), w in sorted(wins.items(), key=lambda kv: (kv[1]['video'], int(kv[1]['frame']))):
		g = 'bg' if w['status'] == 'bg' else 'target:' + w['boxes'][0][0] if w['boxes'] else 'bg'
		groups[(sp, g)].append((fn, w))

	scale = 1.0  # full-res cells: 30-60px targets must stay visible
	written, flag_log = [], []
	orange_rows = []  # 判读单：每扇含橙框的窗一行, verdict 列由用户填
	for (sp, g), items in sorted(groups.items()):
		if args.only == 'bg' and g != 'bg':
			continue
		if args.only == 'target' and g == 'bg':
			continue
		if args.sample:
			items = items[:args.sample]
		cells = []
		for fn, w in items:
			ip = os.path.join(args.data, 'images', sp, fn)
			base = f"{w['video']}_{w['frame']}"
			foreign = []
			for gt in frame_gts(base):
				gb = (gt['x1'] - w['x0'], gt['y1'] - w['y0'], gt['x2'] - w['x0'], gt['y2'] - w['y0'])
				ix1, iy1 = max(gb[0], 0), max(gb[1], 0)
				ix2, iy2 = min(gb[2], 640), min(gb[3], 640)
				if ix2 <= ix1 or iy2 <= iy1:  # 分维判,双负乘积为正是坑
					continue
				labelled = any(b[0] == gt['cls_name'] and
				               all(abs(p - q) < 3 for p, q in zip((ix1, iy1, ix2, iy2), b[1:5]))
				               for b in w['boxes'])
				if not labelled:
					foreign.append((gt['cls_name'], round(ix1, 1), round(iy1, 1), round(ix2, 1), round(iy2, 1)))
			if g == 'bg' and foreign:
				flag_log.append(f"{sp}/{fn}: purity leak {foreign}")
			for fx in foreign:
				orange_rows.append([sp, g, fn, fx[0], int(fx[1]), int(fx[2]), int(fx[3]), int(fx[4]), ''])
			c = cell(ip, w['boxes'], foreign, scale)
			if c is not None:
				cells.append(c)
		for pi in range(0, len(cells), per_page):
			img = page(cells[pi:pi + per_page], cols, scale)
			tag = f"qc_{sp}_{g.replace(':', '_')}_p{pi // per_page:02d}.jpg"
			cv2.imwrite(os.path.join(out_dir, tag), img)
			written.append(tag)
	print(f"sheets -> {out_dir}: {len(written)} pages")
	with open(os.path.join(out_dir, 'orange_cells.csv'), 'w', newline='') as fh:
		wr = csv.writer(fh)
		wr.writerow(['split', '组', '窗文件', '橙框类', 'x1', 'y1', 'x2', 'y2', '判读(删/改类/该标/保留)'])
		wr.writerows(orange_rows)
	print(f"判读单 -> {os.path.join(out_dir, 'orange_cells.csv')}: {len(orange_rows)} 行")
	for f in flag_log:
		print("LEAK!", f)
	print("判读归用户；框色义: 绿=窗内已标注, 橙=4K GT 可见但未标 (?类名)")
	return 0


if __name__ == '__main__':
	sys.exit(main())
