#!/usr/bin/env python3
"""
GT mislabel suspect scan (annot_motion, 4K layer).

Pure-CPU prefilter producing a SHORTLIST for user review — judgement stays with
the user (this tool never edits GT). Suspect categories:

  aspect   宽高比>=8 的极端条框（4~8 属滑翔常态带,不刷判读面;jinan_203_845 鬼影 6.5 靠 twin 档抓）
  twin     邻帧同类中心位移<3px 的重合框串（目标不会跨帧钉死）
  tiny     最长边 <12px（低于可靠标注尺度）
  huge     最长边 > 同类 p95 * 1.5（相对本类分布的离群大框）
  static   同视频同类连续>=3帧中心位移<3px 的静止框串（飞行的 drone/bird 不该钉死不动）
  teleport 与前/后各3帧内同类最近邻中心距 >800px 的孤立跳变框

输出：
  projects/drone/gt_fixlog/YYYY-MM-DD/suspects.csv      清单（帧/类/框/原因）
  projects/drone/gt_fixlog/YYYY-MM-DD/sheet_pNN.jpg     复核拼图（640窗居中框,1.6x,红框）
  终端给分类计数与页索引。判读归用户。

Usage: python3 qc_gt_suspects.py --ini projects/drone/BehaveAI_settings.ini
"""
import argparse
import configparser
import csv
import os
import sys
import time
from collections import defaultdict

import cv2
import numpy as np

W_DEF, H_DEF = 3840, 2160


def load_frames(labels_dir, images_dir, names):
	frames = {}
	for fn in sorted(os.listdir(labels_dir)):
		if not fn.endswith('.txt'):
			continue
		base = fn[:-4]
		boxes = []
		for line in open(os.path.join(labels_dir, fn)):
			q = line.split()
			if len(q) < 5:
				continue
			c = int(float(q[0]))
			xc, yc, bw, bh = map(float, q[1:5])
			cls_name = names[c] if c < len(names) else str(c)
			boxes.append({'cls': c, 'cls_name': cls_name, 'x1': (xc - bw / 2) * W_DEF,
			              'y1': (yc - bh / 2) * H_DEF, 'x2': (xc + bw / 2) * W_DEF,
			              'y2': (yc + bh / 2) * H_DEF})
		if boxes:
			frames[base] = boxes
	for sub in ('train', 'val'):
		pass  # merged by caller
	return frames


def main():
	ap = argparse.ArgumentParser()
	ap.add_argument('--ini', default='projects/drone/BehaveAI_settings.ini')
	ap.add_argument('--aspect', type=float, default=8.0)
	ap.add_argument('--tiny', type=float, default=12.0)
	ap.add_argument('--static-run', type=int, default=3)
	ap.add_argument('--teleport', type=float, default=800.0)
	args = ap.parse_args()
	cp = configparser.ConfigParser()
	cp.read(args.ini)
	sec = cp['DEFAULT']
	project = sec.get('project_dir') or os.path.dirname(os.path.abspath(args.ini))
	names = [s.strip() for s in sec.get('primary_motion_classes', 'drone,bird').split(',') if s.strip()]
	ann = os.path.join(project, 'annot_motion')
	frames = {}
	for sub in ('train', 'val'):
		frames.update(load_frames(os.path.join(ann, 'labels', sub), os.path.join(ann, 'images', sub), names))
	total = sum(len(v) for v in frames.values())
	print(f"GT 帧数={len(frames)} 框数={total} (classes={names})")

	suspects = defaultdict(list)  # cat -> rows

	# aspect / tiny / huge
	p95 = defaultdict(list)
	for base, boxes in frames.items():
		for g in boxes:
			p95[g['cls_name']].append(max(g['x2'] - g['x1'], g['y2'] - g['y1']))
	huge_thr = {c: float(np.percentile(v, 95)) * 1.5 for c, v in p95.items() if v}
	for base, boxes in frames.items():
		for g in boxes:
			w_, h_ = g['x2'] - g['x1'], g['y2'] - g['y1']
			long_, short_ = max(w_, h_), min(w_, h_)
			row = (base, g['cls_name'], round(g['x1']), round(g['y1']), round(g['x2']), round(g['y2']))
			if short_ > 0 and (w_ / h_ >= args.aspect or h_ / w_ >= args.aspect):
				suspects['aspect'].append(row + (f"ar={max(w_/h_,h_/w_):.1f}",))
			elif long_ < args.tiny:
				suspects['tiny'].append(row + (f"long={long_:.0f}",))
			elif long_ > huge_thr.get(g['cls_name'], 1e9):
				suspects['huge'].append(row + (f"long={long_:.0f}>thr={huge_thr[g['cls_name']]:.0f}",))

	# temporal: group by (video, cls) — base = <video>_<frame>
	series = defaultdict(list)
	for base in frames:
		vid, _, frn = base.rpartition('_')
		if frn.isdigit():
			for g in frames[base]:
				series[(vid, g['cls_name'])].append((int(frn), base, g))
	for (vid, cls), seq in series.items():
		seq.sort(key=lambda t: t[0])  # 同帧同类多框时元组比较会踩 dict
		# twin: 邻帧同类中心位移<3px（jinn an_203_845 鬼影框即此类, 静止目标不会跨帧钉死）
		for (f1, b1, g1), (f2, b2, g2) in zip(seq, seq[1:]):
			if f2 - f1 == 1 and math_dist((g1['x1']+g1['x2'])/2, (g1['y1']+g1['y2'])/2,
			                              (g2['x1']+g2['x2'])/2, (g2['y1']+g2['y2'])/2) < 3:
				suspects['twin'].append((b1, cls, round(g1['x1']), round(g1['y1']),
				                         round(g1['x2']), round(g1['y2']), f"与{f2}帧重合"))
		for i in range(len(seq) - args.static_run + 1):
			run = seq[i:i + args.static_run]
			cs = [((g['x1'] + g['x2']) / 2, (g['y1'] + g['y2']) / 2) for _f, _b, g in run]
			if all(abs(cs[j][0] - cs[0][0]) < 3 and abs(cs[j][1] - cs[0][1]) < 3 for j in range(1, len(cs))):
				f = run[0][2]
				suspects['static'].append((run[0][1], cls, round(f['x1']), round(f['y1']),
				                           round(f['x2']), round(f['y2']), f"钉死{args.static_run}帧+ {vid}"))
		for j, (frn, base, g) in enumerate(seq):
			cx, cy = (g['x1'] + g['x2']) / 2, (g['y1'] + g['y2']) / 2
			neigh = [math_dist(cx, cy, (o['x1'] + o['x2']) / 2, (o['y1'] + o['y2']) / 2)
			         for f2, _b, o in seq if 0 < abs(f2 - frn) <= 3]
			if neigh and min(neigh) > args.teleport:
				suspects['teleport'].append((base, cls, round(g['x1']), round(g['y1']),
				                             round(g['x2']), round(g['y2']), f"最近邻{min(neigh):.0f}px"))

	out = os.path.join(project, 'gt_fixlog', time.strftime('%Y-%m-%d'))
	os.makedirs(out, exist_ok=True)
	with open(os.path.join(out, 'suspects.csv'), 'w', newline='') as fh:
		wr = csv.writer(fh)
		wr.writerow(['cat', 'frame_base', 'cls', 'x1', 'y1', 'x2', 'y2', 'why'])
		n = 0
		for cat, rows in sorted(suspects.items()):
			for r in sorted(set(rows)):
				wr.writerow([cat] + list(r))
				n += 1
			print(f"{cat:9s} {len(set(rows)):4d}")
	# 复核拼图：每嫌疑框裁 640 窗居中、1.6x、红框
	cells = []
	seen = set()
	for cat, rows in sorted(suspects.items()):
		for r in sorted(set(rows)):
			base = r[0]
			key = (base, r[2], r[3], r[4])
			if key in seen:
				continue
			seen.add(key)
			img = None
			for sub in ('train', 'val'):
				p = os.path.join(ann, 'images', sub, base + '.jpg')
				if os.path.exists(p):
					img = cv2.imread(p)
					break
			if img is None:
				continue
			x1, y1, x2, y2 = map(float, r[2:6])  # r=(base,cls,x1,y1,x2,y2,why)
			cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
			hx = hy = 320
			x0, y0 = int(max(0, min(cx - hx, img.shape[1] - 640))), int(max(0, min(cy - hy, img.shape[0] - 640)))
			crop = img[y0:y0 + 640, x0:x0 + 640].copy()
			cv2.rectangle(crop, (int(x1 - x0), int(y1 - y0)), (int(x2 - x0), int(y2 - y0)), (0, 0, 255), 2)
			crop = cv2.resize(crop, None, fx=1.6, fy=1.6, interpolation=cv2.INTER_NEAREST)
			cv2.putText(crop, f"{cat} {base} {r[1]} {r[6]}", (8, 30),
			            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2, cv2.LINE_AA)
			cells.append(crop)
	per = 9
	for pi in range(0, len(cells), per):
		rows = [cells[i:i + per] for i in range(pi, min(pi + per, len(cells)), per)]
		grid = []
		for rw in rows:
			while len(rw) < per:
				rw = rw + [np.zeros_like(rw[0])]
			rw = [np.pad(c, ((4, 4), (4, 4), (0, 0)), constant_values=90) for c in rw]
			h0 = min(c.shape[0] for c in rw)
			grid.append(np.hstack([c[:h0] for c in rw]))
		cv2.imwrite(os.path.join(out, f'sheet_p{pi // per:02d}.jpg'), np.vstack(grid))
	print(f"嫌疑 {len(seen)} 框 / 拼图 {(len(cells) + per - 1) // per} 页 -> {out}  [判读归用户]")
	return 0


def math_dist(x1, y1, x2, y2):
	return ((x1 - x2) ** 2 + (y1 - y2) ** 2) ** 0.5


if __name__ == '__main__':
	sys.exit(main())
