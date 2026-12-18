#!/usr/bin/env python3
"""
Crop-domain DETECT dataset builder (plan docs/plans/2026-12-15-anno-crop-detect-plan.md T1).

Windows: 640x640 crops from the 4K pseudo-colour motion images, centred on GT
box centers (native resolution, clamp inside frame -- never scale/pad). Boxes are
remapped to window coordinates; a box losing > edge_cut of its area to the window
border is DROPPED (recorded, reconcilable). Background windows come from BE hot
proposals that match no GT (the false-positive sources the detector must learn to
reject), capped at bg_factor x target-window count.

Output layout (ultralytics detect protocol):
	<out>/images/{train,val}/*.jpg  <out>/labels/{train,val}/*.txt  <out>/dataset.yaml
	<out>/manifest.csv  (one row per GT-window assignment AND per background window)

Usage:
	python3 build_detect_crops.py --selftest
	python3 build_detect_crops.py --ini projects/drone/BehaveAI_settings.ini [--dry-run]
	                              [--win 640] [--bg-factor 1.0] [--edge-cut 0.2] [--merge-dist 320]
"""
import argparse
import csv
import os
import random
import sys

import cv2

import crop_dataset as cd
from proposal import hot_proposals, HOT_THRESH, MIN_AREA


def windows_for_frame(gts, props, W, H, win=640, merge_dist=320.0, edge_cut=0.2, bg_factor=1.0):
	"""Pure core. Returns (windows, dropped, stats).
	windows: [{x0,y0,gts:[{cls,cls_name,x1,y1,x2,y2 (window px, kept only)]}]
	dropped: [{gt_idx, cls_name, out_frac}]  (kept=0 accounting)
	Reconciliation: len(gts) == kept_total + len(dropped)."""
	merged = []  # list of window dicts, centers greedy-clustered by merge_dist
	for gi, g in enumerate(gts):
		cx, cy = (g['x1'] + g['x2']) / 2.0, (g['y1'] + g['y2']) / 2.0
		host = None
		for wd in merged:
			if (wd['cx'] - cx) ** 2 + (wd['cy'] - cy) ** 2 < merge_dist ** 2:
				host = wd
				break
		if host is None:
			host = {'cx': cx, 'cy': cy, 'gts': [gi]}
			merged.append(host)
		else:
			host['gts'].append(gi)

	def _fit(gi, x0, y0):
		"""框映射进窗后的 kept 记录；装不下 (1-edge_cut) 返回 None。"""
		g = gts[gi]
		bx1, by1 = g['x1'] - x0, g['y1'] - y0
		bx2, by2 = g['x2'] - x0, g['y2'] - y0
		ix1, iy1 = max(bx1, 0), max(by1, 0)
		ix2, iy2 = min(bx2, win), min(by2, win)
		area = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
		in_area = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
		if area <= 0 or in_area / area < (1.0 - edge_cut):
			return None
		return {'cls': g['cls'], 'cls_name': g['cls_name'],
		        'x1': ix1, 'y1': iy1, 'x2': ix2, 'y2': iy2, 'gt_idx': gi}

	windows = []
	for wd in merged:
		x0, y0 = cd.crop_topleft(wd['cx'], wd['cy'], W, H, size=win)
		kept = [k for k in (_fit(gi, x0, y0) for gi in wd['gts']) if k]
		if kept:
			windows.append({'x0': x0, 'y0': y0, 'gts': kept})

	# 第二遍：窗几何由宿主聚类定死，但 640 窗的实际覆盖远大于 merge_dist 的中心距判据。
	# 凡装得下的框都必须标进该窗，否则邻窗把真目标当背景教（与复核器 _append_box 同规则）。
	for w in windows:
		have = {k['gt_idx'] for k in w['gts']}
		for gi in range(len(gts)):
			if gi not in have:
				k = _fit(gi, w['x0'], w['y0'])
				if k:
					w['gts'].append(k)
		w['gts'].sort(key=lambda k: k['gt_idx'])

	# dropped 只认"所有窗都装不下"；宿主贴边被裁但邻窗装得下的框不算丢。
	labeled = {k['gt_idx'] for w in windows for k in w['gts']}
	dropped = []
	for gi, g in enumerate(gts):
		if gi in labeled:
			continue
		area = max(0.0, g['x2'] - g['x1']) * max(0.0, g['y2'] - g['y1'])
		best = 0.0
		for w in windows:   # 只看已生成的窗：未生成的原点装得下也没用
			ix = max(0.0, min(w['x0'] + win, g['x2']) - max(w['x0'], g['x1']))
			iy = max(0.0, min(w['y0'] + win, g['y2']) - max(w['y0'], g['y1']))
			if area > 0:
				best = max(best, ix * iy / area)
		dropped.append({'gt_idx': gi, 'cls_name': g['cls_name'], 'out_frac': 1.0 - best})

	# background windows: unmatched proposals; purity gate (P=0: any GT pixel in
	# the window disqualifies) + same-origin dedup, THEN deterministic subsample
	bg_props = [p for i, p in enumerate(props)
	            if not any((g['x1'] - cd.MATCH_PAD) <= p['cx'] <= (g['x2'] + cd.MATCH_PAD)
	                       and (g['y1'] - cd.MATCH_PAD) <= p['cy'] <= (g['y2'] + cd.MATCH_PAD)
	                       for g in gts)]
	clean, seen_origins, bg_tainted, bg_dup = [], set(), 0, 0
	for p in bg_props:
		x0, y0 = cd.crop_topleft(p['cx'], p['cy'], W, H, size=win)
		if any(max(0, min(x0 + win, g['x2']) - max(x0, g['x1']))
		       * max(0, min(y0 + win, g['y2']) - max(y0, g['y1'])) > 0 for g in gts):
			bg_tainted += 1
			continue
		if (x0, y0) in seen_origins:
			bg_dup += 1
			continue
		seen_origins.add((x0, y0))
		clean.append((p, x0, y0))
	cap = max(0, int(round(bg_factor * len(windows))))
	if len(clean) > cap:
		clean = sorted(random.Random(42).sample(clean, cap), key=lambda t: -t[0]['area'])
	for p, x0, y0 in clean:
		windows.append({'x0': x0, 'y0': y0, 'gts': []})
	stats = {'gt_total': len(gts), 'kept': sum(len(w['gts']) for w in windows),
	         'kept_unique': len({k['gt_idx'] for w in windows for k in w['gts']}),
	         'dropped': len(dropped), 'target_windows': len([w for w in windows if w['gts']]),
	         'bg_windows': len([w for w in windows if not w['gts']]),
	         'bg_tainted': bg_tainted, 'bg_dup': bg_dup}
	return windows, dropped, stats


def _selftest():
	W = H = 1000
	gts = [
		{'cls': 0, 'cls_name': 'drone', 'x1': 200, 'y1': 200, 'x2': 240, 'y2': 230},   # G0 kept
		{'cls': 0, 'cls_name': 'drone', 'x1': 300, 'y1': 210, 'x2': 330, 'y2': 240},   # G1 merges into G0's window
		{'cls': 1, 'cls_name': 'bird',  'x1': 970, 'y1': 500, 'x2': 1050, 'y2': 560},  # G2 clipped by frame+window -> dropped
		{'cls': 1, 'cls_name': 'bird',  'x1': 600, 'y1': 700, 'x2': 640, 'y2': 730},   # G3 own window kept
	]
	props = [
		{'cx': 220, 'cy': 215, 'area': 100, 'x': 210, 'y': 205, 'w': 20, 'h': 15},  # matches G0
		{'cx': 500, 'cy': 500, 'area': 90, 'x': 490, 'y': 490, 'w': 20, 'h': 20},   # bg candidate
		{'cx': 800, 'cy': 100, 'area': 80, 'x': 790, 'y': 90, 'w': 20, 'h': 20},    # bg candidate
		{'cx': 620, 'cy': 715, 'area': 70, 'x': 610, 'y': 705, 'w': 20, 'h': 20},   # matches G3
	]
	wins, dropped, st = windows_for_frame(gts, props, W, H, win=640, merge_dist=320.0,
	                                      edge_cut=0.2, bg_factor=1.0)
	# 手工推导的期望（预言不许自报）：
	# G0 中心(220,215) G1 中心(315,225) 距离 95<320 -> 共窗; G2 中心(1010,530) 距 G1 中心 >320 独立窗;
	# G2 框在 4K 已被 clamp 的窗里: 窗原点 x0=min(2160? no: min(1010-320, 1000-640)=360) y0=min(210,360)=210
	#   -> mapped x1=970-360=610,x2=1050-360=690 -> 窗内面积 (640-610)*60=1800 / 总面积 80*60=4800 = 37.5% <80% -> dropped
	# G3 中心(620,715) 独立窗 x0=min(300,360)=300 y0=min(395,360)=360 -> mapped (300,340)-(340,370) 全内 kept
	assert st['gt_total'] == 4 and st['dropped'] == 1 and dropped[0]['cls_name'] == 'bird', (st, dropped)
	assert st['kept'] == 3, st  # G0,G1,G3
	target_wins = [w for w in wins if w['gts']]
	assert len(target_wins) == 2, wins  # {G0,G1} 与 {G3}
	w01 = [w for w in target_wins if len(w['gts']) == 2][0]
	assert w01['x0'] == 0 and w01['y0'] == 0, w01  # crop_topleft(clamp 0)
	g0 = [g for g in w01['gts'] if g['gt_idx'] == 0][0]
	assert (g0['x1'], g0['y1'], g0['x2'], g0['y2']) == (200, 200, 240, 230), g0
	# 背景：提议#1(500,500) 窗(180,180,820,820) 罩住 G0；#2(800,100) 窗(360,0,1000,640) 罩住 G2 ——
	# 纯度门（P=0）下双双除名（2026-12-16 语义变更，旧期望 bg=2 作废）。
	bg_wins = [w for w in wins if not w['gts']]
	assert st['bg_windows'] == 0 and st['bg_tainted'] == 2, (st, bg_wins)
	# 对账恒等式
	# 多窗标注后 kept 总行数可 > GT 行数，恒等式按 (帧,gt_idx) 去重后才成立
	assert st['gt_total'] == st['kept_unique'] + st['dropped'], st
	assert st['kept'] >= st['kept_unique'], st
	# bg_factor=0.5：无净余 bg 供给，仍为 0
	wins2, _d, st2 = windows_for_frame(gts, props, W, H, win=640, merge_dist=320.0,
	                                   edge_cut=0.2, bg_factor=0.5)
	assert st2['bg_windows'] == 0, st2
	_selftest_multiwin()
	_selftest_purity()
	_selftest_stale()
	print("ok")


def _selftest_multiwin():
	"""T-A 复刻必现帧 bird_0105_291：3 框全部 100% 落在两扇窗内，每窗都该标满 3 个。
	旧实现按中心距贪心聚类，每框只归一个宿主窗 ⇒ 邻窗里的真目标未标注，
	那扇窗在教模型"这里是背景"；复核器补的框也会在下一次重建后从该窗消失。"""
	W = H = 2000
	gts = [
		{'cls': 1, 'cls_name': 'bird',  'x1': 960, 'y1': 880, 'x2': 1040, 'y2': 920},   # 中心(1000,900) 宿主A
		{'cls': 1, 'cls_name': 'bird',  'x1': 790, 'y1': 1130, 'x2': 870, 'y2': 1170},  # 中心(830,1150) 距A 302<320 并入
		{'cls': 0, 'cls_name': 'drone', 'x1': 760, 'y1': 1160, 'x2': 840, 'y2': 1200},  # 中心(800,1180) 距A 344>320 宿主B
	]
	wins, dropped, st = windows_for_frame(gts, [], W, H, win=640, merge_dist=320.0,
	                                      edge_cut=0.2, bg_factor=1.0)
	tw = [w for w in wins if w['gts']]
	assert len(tw) == 2, tw
	assert {(w['x0'], w['y0']) for w in tw} == {(680, 580), (480, 860)}, tw
	for w in tw:
		got = sorted(g['gt_idx'] for g in w['gts'])
		assert got == [0, 1, 2], \
			f'窗({w["x0"]},{w["y0"]}) 只标了 {got}，但三框都 100% 落在该窗内'
	assert dropped == [] and st['dropped'] == 0, (dropped, st)
	assert st['kept'] == 6 and st['kept_unique'] == 3, st   # 3 框 × 2 窗

	# T-B 宿主窗把框裁到 <80%，但邻窗装得下 -> 记 kept 不记 dropped。
	# 旧实现只看宿主窗，这类框被误判为丢弃。
	WB = HB = 1200
	gb = [
		{'cls': 0, 'cls_name': 'drone', 'x1': 380, 'y1': 380, 'x2': 420, 'y2': 420},   # 中心(400,400) 宿主A 窗(80,80)
		{'cls': 1, 'cls_name': 'bird',  'x1': 520, 'y1': 520, 'x2': 800, 'y2': 620},   # 中心(660,570) 距A 311<320 并入A
		{'cls': 0, 'cls_name': 'drone', 'x1': 740, 'y1': 580, 'x2': 780, 'y2': 620},   # 中心(760,600) 距A 412>320 宿主C 窗(440,280)
	]
	wb, db, sb = windows_for_frame(gb, [], WB, HB, win=640, merge_dist=320.0,
	                               edge_cut=0.2, bg_factor=1.0)
	# gb[1] 在宿主窗(80,80)-(720,720) 内只占 (720-520)/280 = 71.4% <80%，
	# 但在窗(440,280)-(1080,920) 内 100% -> 必须标进后者，不算 dropped。
	assert db == [] and sb['dropped'] == 0, (db, sb)
	wc = [w for w in wb if (w['x0'], w['y0']) == (440, 280)]
	assert len(wc) == 1, wb
	assert 1 in {k['gt_idx'] for k in wc[0]['gts']}, wc[0]
	assert sb['kept_unique'] == 3 and sb['gt_total'] == sb['kept_unique'] + sb['dropped'], sb

	# T-C 所有窗都装不下 -> 记 dropped，去重恒等式仍成立
	gc = gb + [{'cls': 1, 'cls_name': 'bird', 'x1': 1150, 'y1': 1150, 'x2': 1300, 'y2': 1250}]
	wc2, dc, sc = windows_for_frame(gc, [], WB, HB, win=640, merge_dist=320.0,
	                                edge_cut=0.2, bg_factor=1.0)
	assert [d['gt_idx'] for d in dc] == [3], dc
	assert sc['kept_unique'] == 3 and sc['gt_total'] == sc['kept_unique'] + sc['dropped'], sc
	assert 0.0 < dc[0]['out_frac'] <= 1.0, dc


def _selftest_stale():
	"""陈旧件清扫必须按 (split, 窗名) 判活：新增帧会让 assign_runs 翻转部分帧的 split，
	只按窗名判活会把旧 split 的同名副本留下 -> 同一窗同时进 train 和 val（实测 51 窗 / 54 行）。"""
	import tempfile
	out = tempfile.mkdtemp()
	for sp in ('train', 'val'):
		for sub in ('images', 'labels'):
			os.makedirs(os.path.join(out, sub, sp), exist_ok=True)
	# flip: 本轮属 val，但 train 下留着上一轮的同名副本
	for sp in ('train', 'val'):
		open(os.path.join(out, 'labels', sp, 'flip.txt'), 'w').write('0 0.5 0.5 0.1 0.1\n' * 2)
		open(os.path.join(out, 'images', sp, 'flip.jpg'), 'w').write('x')
	# dead: 本轮 manifest 里根本没有
	open(os.path.join(out, 'labels', 'val', 'dead.txt'), 'w').write('1 0.5 0.5 0.1 0.1\n')
	open(os.path.join(out, 'images', 'val', 'dead.jpg'), 'w').write('x')
	# stay: 本轮仍在 train
	open(os.path.join(out, 'labels', 'train', 'stay.txt'), 'w').write('0 0.5 0.5 0.1 0.1\n')
	open(os.path.join(out, 'images', 'train', 'stay.jpg'), 'w').write('x')
	rows = [['v', '1', 'val', '0', '0', '0', 'drone', '', '', '', '', 'kept', 'flip.jpg'],
	        ['v', '2', 'train', '0', '0', '0', 'drone', '', '', '', '', 'kept', 'stay.jpg'],
	        ['v', '3', 'val', '', '', '0', 'bird', '', '', '', '', 'dropped_edge', '']]
	stale = os.path.join(out, '_stale', 't')
	n = sweep_stale(out, rows, stale)
	assert n == 4, n                                   # flip 的 train 副本 2 + dead 的 val 副本 2
	assert os.path.exists(os.path.join(out, 'labels/val/flip.txt'))
	assert os.path.exists(os.path.join(out, 'images/val/flip.jpg'))
	assert not os.path.exists(os.path.join(out, 'labels/train/flip.txt')), '旧 split 副本必须移走'
	assert not os.path.exists(os.path.join(out, 'images/train/flip.jpg'))
	assert not os.path.exists(os.path.join(out, 'labels/val/dead.txt'))
	assert os.path.exists(os.path.join(out, 'labels/train/stay.txt'))
	assert os.path.exists(os.path.join(stale, 'labels/train/flip.txt'))
	lines = sum(sum(1 for _ in open(os.path.join(out, 'labels', sp, f)))
	            for sp in ('train', 'val') for f in os.listdir(os.path.join(out, 'labels', sp)))
	assert lines == 3, lines                           # flip 2 + stay 1，与 kept 行数同口径


def _selftest_purity():
	# bg 窗纯度门（A 方案 P=0）：窗与任意 GT 交集 >0 像素即除名；同原点重复提议去重。
	W = H = 1000
	gts = [{'cls': 1, 'cls_name': 'bird', 'x1': 100, 'y1': 100, 'x2': 140, 'y2': 140}]
	props = [
		{'cx': 120, 'cy': 120, 'area': 400, 'x': 110, 'y': 110, 'w': 20, 'h': 20},   # hit gA -> target
		{'cx': 600, 'cy': 600, 'area': 400, 'x': 590, 'y': 590, 'w': 20, 'h': 20},   # bg origin(500,500) clean
		{'cx': 300, 'cy': 150, 'area': 400, 'x': 290, 'y': 140, 'w': 20, 'h': 20},   # bg origin(200,50) clean
		{'cx': 200, 'cy': 200, 'area': 400, 'x': 190, 'y': 190, 'w': 20, 'h': 20},   # bg origin(100,100) 完整罩住 gA -> 除名
		{'cx': 950, 'cy': 950, 'area': 400, 'x': 940, 'y': 940, 'w': 20, 'h': 20},   # bg origin(800,800) clamp 后 clean
		{'cx': 960, 'cy': 960, 'area': 400, 'x': 950, 'y': 950, 'w': 20, 'h': 20},   # 同原点(800,800) -> 去重
	]
	wins, _dr, st = windows_for_frame(gts, props, W, H, win=200, merge_dist=320.0,
	                                  edge_cut=0.2, bg_factor=2.0)
	bgs = [w for w in wins if not w['gts']]
	assert st.get('bg_tainted') == 1, st
	assert st.get('bg_dup') == 1, st
	assert all((w['x0'], w['y0']) != (100, 100) for w in bgs), bgs  # 罩住 GT 的窗绝不以 bg 身份出现
	for w in bgs:  # 程序化纯度断言：任意 bg 窗与 gA 交集为 0
		ix = max(0, min(w['x0'] + 200, 140) - max(w['x0'], 100))
		iy = max(0, min(w['y0'] + 200, 140) - max(w['y0'], 100))
		assert ix * iy == 0, w
	assert st['bg_windows'] == len(bgs) <= 3, st


def sweep_stale(out, rows, stale_dir):
	"""本轮 manifest 之外的 (jpg,txt) 移入 stale_dir。
	判活键必须是 (split, 窗名)：新增帧会让 assign_runs 翻转部分帧的 split，
	只按窗名判活会留下旧 split 的同名副本，同一扇窗同时进 train 和 val。"""
	live = {(r[2], r[12][:-4]) for r in rows if r[12]}
	n = 0
	for sp in ('train', 'val'):
		for sub in ('images', 'labels'):
			d = os.path.join(out, sub, sp)
			if not os.path.isdir(d):
				continue
			for fn in sorted(os.listdir(d)):
				if (sp, os.path.splitext(fn)[0]) not in live:
					os.makedirs(os.path.join(stale_dir, sub, sp), exist_ok=True)
					os.replace(os.path.join(d, fn), os.path.join(stale_dir, sub, sp, fn))
					n += 1
	return n


def to_yolo_line(g, win):
	xc = (g['x1'] + g['x2']) / 2.0 / win
	yc = (g['y1'] + g['y2']) / 2.0 / win
	w_ = (g['x2'] - g['x1']) / win
	h_ = (g['y2'] - g['y1']) / win
	return f"{g['cls']} {xc:.6f} {yc:.6f} {w_:.6f} {h_:.6f}"


def main():
	ap = argparse.ArgumentParser()
	ap.add_argument('--ini', default=None)
	ap.add_argument('--out', default=None, help='default <project>/detect_crops_640')
	ap.add_argument('--win', type=int, default=640)
	ap.add_argument('--bg-factor', type=float, default=1.0)
	ap.add_argument('--edge-cut', type=float, default=0.2)
	ap.add_argument('--merge-dist', type=float, default=320.0)
	ap.add_argument('--dry-run', action='store_true')
	ap.add_argument('--selftest', action='store_true')
	args = ap.parse_args()
	if args.selftest:
		return _selftest()
	if not args.ini:
		ap.error('--ini is required for build mode')

	cfg = cd.load_config(args.ini)
	out = args.out or os.path.join(cfg['project_dir'], 'detect_crops_640')
	frames = cd.enumerate_frames(cfg['project_dir'])
	assigned = cd.assign_runs(frames)  # 全部帧（含空标帧作额外背景来源候选）
	cls_names = cfg['motion_classes']

	rows, totals = [], {'frames': 0, 'gt_total': 0, 'kept': 0, 'kept_unique': 0, 'dropped': 0,
	                    'target_windows': 0, 'bg_windows': 0, 'bg_tainted': 0, 'bg_dup': 0}
	plan = []  # (frame, windows, dropped) 先算后写，dry-run 只看账
	for f in assigned:
		mj = os.path.join(cfg['project_dir'], 'annot_motion', 'images', 'train', f['base'] + '.jpg')
		if not os.path.exists(mj):
			mj = mj.replace('/train/', '/val/')
		img = cv2.imread(mj)
		if img is None:
			continue
		W, H = img.shape[1], img.shape[0]
		gts = cd.load_frame_gt(f['label_path'], cls_names, W, H) if f['n_gt'] else []
		props = hot_proposals(img, HOT_THRESH, MIN_AREA)
		wins, dropped, st = windows_for_frame(gts, props, W, H, args.win,
		                                      args.merge_dist, args.edge_cut, args.bg_factor)
		plan.append((f, img, wins, dropped, st))
		totals['frames'] += 1
		for k in ('gt_total', 'kept', 'kept_unique', 'dropped', 'target_windows', 'bg_windows', 'bg_tainted', 'bg_dup'):
			totals[k] += st[k]

	print(f"project: {cfg['project_dir']}  win={args.win} bg_factor={args.bg_factor} "
	      f"edge_cut={args.edge_cut} merge_dist={args.merge_dist}")
	for f, img, wins, dropped, st in plan:
		for w in wins:
			x0, y0 = w['x0'], w['y0']
			name = f"{f['base']}_{x0}_{y0}.jpg"
			for g in w['gts']:
				rows.append([f['video'], f['frame'], f['split'], x0, y0, g['gt_idx'],
				             g['cls_name'], round(g['x1'], 1), round(g['y1'], 1),
				             round(g['x2'], 1), round(g['y2'], 1), 'kept', name])
			if not w['gts']:
				rows.append([f['video'], f['frame'], f['split'], x0, y0, -1, 'background',
				             '', '', '', '', 'bg', name])
		for d in dropped:
			rows.append([f['video'], f['frame'], f['split'], '', '', d['gt_idx'], d['cls_name'],
			             '', '', '', '', 'dropped_edge', ''])
	if args.dry_run:
		print(f"dry-run: {len(plan)} frames, windows={totals['target_windows']}+bg{totals['bg_windows']}, "
		      f"GT {totals['gt_total']} = 去重 kept {totals['kept_unique']} + dropped {totals['dropped']}"
		      f"  (kept 总行数 {totals['kept']}，多窗引用 {totals['kept'] - totals['kept_unique']})")
		return 0

	for sub in ('images/train', 'images/val', 'labels/train', 'labels/val'):
		os.makedirs(os.path.join(out, sub), exist_ok=True)
	n_img = 0
	for f, img, wins, dropped, st in plan:
		for w in wins:
			x0, y0 = w['x0'], w['y0']
			name = f"{f['base']}_{x0}_{y0}.jpg"
			cv2.imwrite(os.path.join(out, 'images', f['split'], name), img[y0:y0 + args.win, x0:x0 + args.win])
			lf = os.path.join(out, 'labels', f['split'], name[:-4] + '.txt')
			with open(lf, 'w') as fh:
				for g in w['gts']:
					fh.write(to_yolo_line(g, args.win) + '\n')
			n_img += 1
	with open(os.path.join(out, 'dataset.yaml'), 'w') as fh:
		fh.write(f"path: {os.path.abspath(out)}\ntrain: images/train\nval: images/val\nnames:\n")
		for i, c in enumerate(cls_names):
			fh.write(f"  {i}: {c}\n")
	with open(os.path.join(out, 'manifest.csv'), 'w', newline='') as fh:
		wr = csv.writer(fh)
		wr.writerow(['video', 'frame', 'split', 'win_x0', 'win_y0', 'gt_idx', 'label',
		             'x1', 'y1', 'x2', 'y2', 'status', 'file'])
		wr.writerows(rows)

	# 陈旧件清扫：本轮 manifest 之外的 (jpg,txt) 对移入 _stale/<ts>/（防纯度除名后孤儿窗继续进训练）
	import time as _t
	stale_dir = os.path.join(out, '_stale', _t.strftime('%Y%m%d-%H%M%S'))
	n_stale = sweep_stale(out, rows, stale_dir)

	# 对账
	kept_rows = sum(1 for r in rows if r[11] == 'kept')
	drop_rows = sum(1 for r in rows if r[11] == 'dropped_edge')
	assert kept_rows == totals['kept'] and drop_rows == totals['dropped'], "manifest 对账失败"
	uniq = len({(r[0], r[1], r[5]) for r in rows if r[11] == 'kept'})
	assert uniq == totals['kept_unique'], "去重 kept 对账失败"
	assert totals['gt_total'] == uniq + drop_rows, "GT 恒等式失败（须按 (帧,gt_idx) 去重）"
	label_lines = 0
	for sp in ('train', 'val'):
		d = os.path.join(out, 'labels', sp)
		for fn in os.listdir(d):
			label_lines += sum(1 for _ in open(os.path.join(d, fn)))
	assert label_lines == kept_rows, f"labels 行数 {label_lines} != kept {kept_rows}"
	bad = 0
	for sp in ('train', 'val'):
		for fn in os.listdir(os.path.join(out, 'images', sp)):
			im = cv2.imread(os.path.join(out, 'images', sp, fn))
			if im is None or im.shape[0] != args.win or im.shape[1] != args.win:
				bad += 1
	print(f"frames={totals['frames']} images={n_img} (target {totals['target_windows']} + bg {totals['bg_windows']}) "
	      f"| bg 纯度除名 {totals['bg_tainted']} / 同原点去重 {totals['bg_dup']}")
	print(f"GT 对账: {totals['gt_total']} = 去重 kept {uniq} + dropped {drop_rows}"
	      f"  | kept 总行数 {kept_rows}（多窗引用 {kept_rows - uniq}）| labels 行数吻合 | 尺寸异常 {bad}")
	print(f"-> {out}")
	return 0


if __name__ == '__main__':
	sys.exit(main())
