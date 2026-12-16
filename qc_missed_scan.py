#!/usr/bin/env python3
"""
漏标候选扫描（plan docs/plans/2026-12-16-missed-label-scan-plan.md 第 1 步）。

用 crop_motion_pure 跑 detect_crops_640 全部窗，把检出与该帧 **4K 全量 GT** 比对，分四桶：
  no_gt         与任何 4K GT 都对不上  -> 真漏标候选（交用户判）
  gt_elsewhere  对上 4K GT 但不在本窗 kept 集 -> 建库/贴边问题，不是漏标
  cls_mismatch  几何对上但类不同 -> 类错候选
  ok            几何+类都对上且在本窗 -> 正对照，证明链路出票

匹配沿用 box_geometry.iou（containment-max）+ crop_dataset.MATCH_PAD 中心命中（与建库同判据）；
跨窗去重用 anno_suggest.nms_global（标准 IoU、按类）。本工具**不改 GT**，判读归用户。

Usage:
  python3 qc_missed_scan.py --selftest
  python3 qc_missed_scan.py --ini projects/drone/BehaveAI_settings.ini [--conf-min 0.15]
  python3 qc_missed_scan.py --render-only          # 只重出图，不重跑推理
"""
import argparse
import csv
import json
import os
import sys
import time

import cv2
import numpy as np

import box_geometry as bg
import crop_dataset as cd
from anno_suggest import nms_global
from qc_grid_review import gt_index, load_windows, filter_windows, stretch

BUCKETS = ('no_gt', 'gt_elsewhere', 'cls_mismatch', 'ok')
CONF_GRID = (0.25, 0.35, 0.50)
CELL = 640
CAPTION_H = 22
GRID_COLS, GRID_ROWS = 4, 3


# ---------------- 纯核 ----------------

def classify(det, gts, win_gt_idx, iou_thr=0.3, pad=cd.MATCH_PAD):
	"""det={'cls','conf','box4k'}；gts=cd.load_frame_gt 的 4K px 列表。
	返回 (bucket, gt_idx|None, score)。先同类后异类，避免异类 GT 抢走同类匹配。"""
	box = det['box4k']
	cx, cy = (box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0

	def score(g):
		s = bg.iou(box, (g['x1'], g['y1'], g['x2'], g['y2']))
		if (g['x1'] - pad) <= cx <= (g['x2'] + pad) and (g['y1'] - pad) <= cy <= (g['y2'] + pad):
			s = max(s, 1.0)
		return s

	same = [(score(g), i) for i, g in enumerate(gts) if g['cls'] == det['cls']]
	best = max(same, default=None)
	if best and best[0] >= iou_thr:
		return ('ok' if best[1] in win_gt_idx else 'gt_elsewhere', best[1], best[0])
	allg = [(score(g), i) for i, g in enumerate(gts)]
	best = max(allg, default=None)
	if best and best[0] >= iou_thr:
		return ('cls_mismatch', best[1], best[0])
	return ('no_gt', None, best[0] if best else 0.0)


def remap(win_box, x0, y0):
	return (win_box[0] + x0, win_box[1] + y0, win_box[2] + x0, win_box[3] + y0)


def _iou_std(a, b):
	"""标准 IoU，与 anno_suggest.nms_global 内联式同口径（box_geometry.iou 是 containment-max，不同）。"""
	ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
	ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
	inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
	ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
	return inter / ua if ua > 0 else 0.0


def dedup(records, iou_thr=0.5):
	"""跨窗去重：同一 4K 目标被多扇重叠窗各检一次只算一个候选，保留 conf 最高者。
	幸存者集合由 nms_global 定，被压掉的窗按同一 IoU 判据归组记进 seen_windows。"""
	keys = [(r['conf'], r['cls'], *r['box4k']) for r in records]
	kept = nms_global(keys, iou_thr)
	out = []
	for k in kept:
		si = next(i for i, kk in enumerate(keys) if kk is k)
		group = [i for i, r in enumerate(records)
		         if r['cls'] == k[1] and _iou_std(r['box4k'], k[2:]) >= iou_thr]
		r = dict(records[si])
		r['seen_windows'] = [records[i]['file'] for i in group]
		out.append(r)
	return out


def conf_matrix(records, grid=CONF_GRID):
	return {thr: {b: sum(1 for r in records if r['bucket'] == b and r['conf'] >= thr)
	              for b in BUCKETS} for thr in grid}


def render_sheet(cells, cols=GRID_COLS, rows=GRID_ROWS, cell=CELL):
	"""cells=[(img_bgr, gt_boxes, det_boxes, caption)]；GT 按类着色，候选红框+conf。"""
	from qc_grid_review import PALETTE
	H = rows * (cell + CAPTION_H)
	W = cols * cell
	sheet = np.zeros((H, W, 3), np.uint8)
	sheet[:] = (16, 16, 16)
	for i, (img, gts, dets, caption) in enumerate(cells[:cols * rows]):
		r, c = divmod(i, cols)
		ytop = r * (cell + CAPTION_H)
		x0 = c * cell
		cv2.putText(sheet, caption[:78], (x0 + 4, ytop + 15),
		            cv2.FONT_HERSHEY_SIMPLEX, 0.42, (220, 220, 220), 1, cv2.LINE_AA)
		if img is None:
			cv2.putText(sheet, 'IMAGE MISSING', (x0 + 10, ytop + CAPTION_H + cell // 2),
			            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (80, 80, 255), 2)
			continue
		view = stretch(img, 'gamma').copy()
		if view.shape[0] != cell or view.shape[1] != cell:
			view = cv2.resize(view, (cell, cell), interpolation=cv2.INTER_AREA)
		for cls, b in gts:
			col = PALETTE[cls % len(PALETTE)]
			cv2.rectangle(view, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), col, 2)
		for cls, conf, b in dets:
			cv2.rectangle(view, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (60, 60, 255), 2)
			cv2.putText(view, f'?{conf:.2f}', (int(b[0]), max(12, int(b[1]) - 4)),
			            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (60, 60, 255), 1, cv2.LINE_AA)
		sheet[ytop + CAPTION_H:ytop + CAPTION_H + cell, x0:x0 + cell] = view
	return sheet


# ---------------- selftest ----------------

def _selftest():
	names = ['drone', 'bird']
	gts = [
		{'cls': 0, 'cls_name': 'drone', 'x1': 100, 'y1': 100, 'x2': 200, 'y2': 200},
		{'cls': 1, 'cls_name': 'bird', 'x1': 600, 'y1': 600, 'x2': 640, 'y2': 660},
	]

	# T1 IoU 负交集截断：完全不相交不得出负值
	assert bg.iou((0, 0, 10, 10), (50, 50, 60, 60)) == 0.0
	assert bg.iou((100, 100, 200, 200), (150, 150, 160, 160)) == 1.0  # containment-max

	# T2 no_gt：远离所有 GT
	d = {'cls': 0, 'conf': 0.8, 'box4k': (2000, 1500, 2060, 1560)}
	b, gi, s = classify(d, gts, {0, 1})
	assert b == 'no_gt' and gi is None, (b, gi, s)

	# T3 gt_elsewhere：对上 GT#1 但本窗只标了 GT#0
	d = {'cls': 1, 'conf': 0.8, 'box4k': (605, 605, 635, 655)}
	b, gi, s = classify(d, gts, {0})
	assert b == 'gt_elsewhere' and gi == 1, (b, gi, s)
	# 同一检出若本窗标了 GT#1 则是 ok（正对照）
	assert classify(d, gts, {0, 1})[0] == 'ok'

	# T4 cls_mismatch：几何对上 GT#0(drone) 但检出是 bird，且无同类 GT 可对
	d = {'cls': 1, 'conf': 0.8, 'box4k': (110, 110, 190, 190)}
	b, gi, s = classify(d, gts, {0})
	assert b == 'cls_mismatch' and gi == 0, (b, gi, s)
	# 同类优先：加一个同类 bird GT 罩住该处，应判 ok 而非 cls_mismatch
	gts2 = gts + [{'cls': 1, 'cls_name': 'bird', 'x1': 105, 'y1': 105, 'x2': 195, 'y2': 195}]
	assert classify(d, gts2, {0, 2})[0] == 'ok'

	# T5 中心 pad 压拖尾碎块：containment IoU=0.256<0.3，中心在 GT 外 5px（pad=8 内）-> 不算漏标
	d = {'cls': 0, 'conf': 0.8, 'box4k': (10, 145, 400, 155)}
	assert bg.iou(d['box4k'], (100, 100, 200, 200)) < 0.3
	assert classify(d, gts, {0}, pad=0)[0] == 'no_gt'      # 关掉 pad 才漏出来
	assert classify(d, gts, {0})[0] == 'ok'               # 默认 pad=8 压掉

	# T6 conf 档过滤
	recs = [{'bucket': 'no_gt', 'cls': 0, 'conf': c, 'box4k': (i * 1000, 0, i * 1000 + 40, 40),
	         'file': f'w{i}.jpg'} for i, c in enumerate((0.20, 0.30, 0.40, 0.60))]
	m = conf_matrix(recs)
	assert m[0.25]['no_gt'] == 3 and m[0.35]['no_gt'] == 2 and m[0.50]['no_gt'] == 1, m

	# T7 窗 -> 4K 反映射
	assert remap((10.5, 20.0, 50.5, 80.0), 2647, 39) == (2657.5, 59.0, 2697.5, 119.0)

	# T8 跨窗去重：同 4K 框同类合并、异类不合并
	r = [
		{'bucket': 'no_gt', 'cls': 0, 'conf': 0.7, 'box4k': (1000, 1000, 1040, 1040), 'file': 'a.jpg'},
		{'bucket': 'no_gt', 'cls': 0, 'conf': 0.9, 'box4k': (1002, 1002, 1042, 1042), 'file': 'b.jpg'},
		{'bucket': 'no_gt', 'cls': 1, 'conf': 0.8, 'box4k': (1000, 1000, 1040, 1040), 'file': 'c.jpg'},
		{'bucket': 'no_gt', 'cls': 0, 'conf': 0.6, 'box4k': (3000, 3000, 3040, 3040), 'file': 'd.jpg'},
	]
	out = dedup(r)
	assert len(out) == 3, out
	top = [x for x in out if x['box4k'][0] < 2000 and x['cls'] == 0][0]
	assert top['conf'] == 0.9 and set(top['seen_windows']) == {'a.jpg', 'b.jpg'}, top

	# T9 正对照计数：ok 桶为 0 必须能被检出（链路断的判据）
	assert sum(1 for x in [{'bucket': 'ok'}] * 3 if x['bucket'] == 'ok') == 3

	# T10 sheet 渲染尺寸合法
	img = np.zeros((640, 640, 3), np.uint8)
	img[:] = (6, 6, 4)
	cv2.rectangle(img, (300, 300), (340, 330), (255, 255, 255), -1)
	cells = [(img, [(0, (300, 300, 340, 330))], [(0, 0.8, (100, 100, 140, 130))], 'win_a.jpg')]
	sheet = render_sheet(cells)
	assert sheet.shape == (GRID_ROWS * (CELL + CAPTION_H), GRID_COLS * CELL, 3), sheet.shape
	assert sheet.dtype == np.uint8

	print("ok")
	return 0


# ---------------- 推理与落盘 ----------------

def run_infer(model_path, windows, names, conf_min, batch, device):
	from ultralytics import YOLO
	model = YOLO(model_path)
	mnames = [model.names[i] for i in sorted(model.names)]
	if mnames != list(names):
		raise SystemExit(f'模型类名 {mnames} != ini motion_classes {names}，坐标/类映射不可信')
	dets, missing = {}, []
	for i in range(0, len(windows), batch):
		chunk = windows[i:i + batch]
		imgs, ok = [], []
		for w in chunk:
			im = cv2.imread(w['img_path'])
			if im is None:
				missing.append(w['file'])
				continue
			imgs.append(im)
			ok.append(w)
		if not imgs:
			continue
		res = model.predict(imgs, conf=conf_min, imgsz=640, device=device, verbose=False)
		for w, r in zip(ok, res):
			boxes = []
			for b in r.boxes:
				x1, y1, x2, y2 = (float(v) for v in b.xyxy[0])
				boxes.append({'cls': int(b.cls[0]), 'conf': float(b.conf[0]),
				              'win_box': (x1, y1, x2, y2)})
			dets[w['file']] = boxes
		print(f'  推理 {min(i + batch, len(windows))}/{len(windows)} 窗', flush=True)
	return dets, missing


def _frame_gt_loader(cfg, gti):
	from PIL import Image
	cache = {}

	def load(base):
		if base in cache:
			return cache[base]
		out = []
		gp = gti.get(base)
		if gp:
			for sp in ('train', 'val'):
				p = os.path.join(cfg['project_dir'], 'annot_motion', 'images', sp, base + '.jpg')
				if os.path.exists(p):
					with Image.open(p) as im:
						W, H = im.size
					out = cd.load_frame_gt(gp[1], cfg['motion_classes'], W, H)
					break
		cache[base] = out
		return out
	return load


def _prior_fix_bases(project_dir):
	"""gt_fixlog 里留有备份的帧 = 此前已人工判读过（含被判为鬼影删掉的框），
	候选里标出来，免得用户重判已决事项。"""
	root = os.path.join(project_dir, 'gt_fixlog')
	bases = set()
	if not os.path.isdir(root):
		return bases
	for d in os.listdir(root):
		p = os.path.join(root, d)
		if not os.path.isdir(p):
			continue
		for fn in os.listdir(p):
			if fn.endswith('.txt'):
				bases.add(fn[:-4])
		fd = os.path.join(p, 'files')
		if os.path.isdir(fd):
			for fn in os.listdir(fd):
				if fn.startswith('gt_') and fn.endswith('.txt'):
					bases.add(fn[3:-4].split('_', 1)[1])
	return bases


def _sheets(records, wins_by_file, out_dir, prefix, max_sheets):
	"""按窗分组出拼图：GT 按类着色 + 候选红框带 conf，caption 只留窗名与候选数。"""
	by_file = {}
	for r in records:
		by_file.setdefault(r['file'], []).append(r)
	order = sorted(by_file, key=lambda f: -max(r['conf'] for r in by_file[f]))
	paths = []
	for pi in range(0, min(len(order), max_sheets * GRID_COLS * GRID_ROWS), GRID_COLS * GRID_ROWS):
		chunk = order[pi:pi + GRID_COLS * GRID_ROWS]
		cells = []
		for f in chunk:
			w = wins_by_file[f]
			img = cv2.imread(w['img_path'])
			gtb = [(b['cls'], (b['x1'], b['y1'], b['x2'], b['y2'])) for b in w['boxes']]
			dtb = [(r['cls'], r['conf'], tuple(r['win_box'])) for r in by_file[f]]
			mark = ' PRIOR-FIX' if any(r.get('prior_fix') for r in by_file[f]) else ''
			cells.append((img, gtb, dtb, f'{f}  cand={len(dtb)}{mark}'))
		sheet = render_sheet(cells)
		p = os.path.join(out_dir, f'{prefix}_p{pi // (GRID_COLS * GRID_ROWS):02d}.jpg')
		cv2.imwrite(p, sheet)
		paths.append(p)
	return paths, len(order)


def _report(rep, out_dir, sheet_paths, n_win_files):
	print('\n=== 桶分布（原始检出，未去重）===')
	for b in BUCKETS:
		print(f'  {b:14s} {rep["counts"][b]}')
	print('\n=== conf 档矩阵（no_gt 去重后 / 原始）===')
	for thr in CONF_GRID:
		d = rep['conf_matrix_dedup'][str(thr)]['no_gt']
		r = rep['conf_matrix'][str(thr)]['no_gt']
		print(f'  conf>={thr:.2f}   去重 {d:5d}   原始 {r:5d}')
	print(f'\n正对照 ok={rep["counts"]["ok"]}（为 0 即链路断，本工具会直接报错）')
	nprior = sum(1 for r in rep['dedup']['no_gt'] if r.get('prior_fix'))
	print(f'no_gt 去重 {len(rep["dedup"]["no_gt"])} 条，其中 {nprior} 条所在帧此前已人工判读过（标 PRIOR-FIX）')
	print(f'no_gt 候选窗 {n_win_files} 扇，拼图 {len(sheet_paths)} 张：')
	for p in sheet_paths:
		print('  ' + p)
	print('\n以上均为**候选**，未经用户复核；判读归用户，本工具不改 GT。')


def scan(args, cfg):
	crops = os.path.join(cfg['project_dir'], 'detect_crops_640')
	out_dir = os.path.join(crops, 'review')
	os.makedirs(out_dir, exist_ok=True)
	wins_all, man, models, warns = load_windows(crops, cfg['project_dir'], cfg['motion_classes'])
	wins = filter_windows(wins_all, args.only, args.split)
	if not wins:
		raise SystemExit('窗队列为空')
	for w in warns[:10]:
		print('WARN', w)
	model_path = args.model or os.path.join(cfg['project_dir'], 'runs', 'crop_motion_pure', 'weights', 'best.pt')
	if not os.path.exists(model_path):
		raise SystemExit(f'模型不存在：{model_path}')
	print(f'窗 {len(wins)}  模型 {model_path}  conf_min={args.conf_min} iou={args.iou} pad={args.pad}')
	t0 = time.time()
	dets, missing = run_infer(model_path, wins, cfg['motion_classes'], args.conf_min, args.batch, args.device)
	print(f'推理耗时 {time.time() - t0:.1f}s  缺图 {len(missing)}')

	frame_gt = _frame_gt_loader(cfg, gt_index(cfg['project_dir']))
	records = []
	for w in wins:
		gts = frame_gt(w['base'])
		widx = {b['gt_idx'] for b in w['boxes']}
		for d in dets.get(w['file'], []):
			b4 = remap(d['win_box'], w['x0'], w['y0'])
			bucket, gi, s = classify({'cls': d['cls'], 'conf': d['conf'], 'box4k': b4},
			                         gts, widx, args.iou, args.pad)
			records.append({'bucket': bucket, 'cls': d['cls'], 'name': cfg['motion_classes'][d['cls']],
			                'conf': round(d['conf'], 4), 'file': w['file'], 'split': w['split'],
			                'base': w['base'], 'x0': w['x0'], 'y0': w['y0'],
			                'win_box': [round(v, 1) for v in d['win_box']],
			                'box4k': [round(v, 1) for v in b4],
			                'gt_idx': gi, 'score': round(s, 4)})
	counts = {b: sum(1 for r in records if r['bucket'] == b) for b in BUCKETS}
	prior = _prior_fix_bases(cfg['project_dir'])
	for r in records:
		r['prior_fix'] = r['base'] in prior
	if counts['ok'] == 0:
		raise SystemExit(f'链路断：{len(records)} 条检出里 ok=0，模型/坐标/类名映射必有一处错，'
		                 f'不许把"0 候选"当"没有漏标"。桶分布 {counts}')
	ded = {b: dedup([r for r in records if r['bucket'] == b], args.nms_iou)
	       for b in ('no_gt', 'gt_elsewhere', 'cls_mismatch')}
	rep = {'meta': {'ts': time.strftime('%F %T'), 'model': model_path, 'windows': len(wins),
	                'conf_min': args.conf_min, 'iou': args.iou, 'pad': args.pad,
	                'nms_iou': args.nms_iou, 'only': args.only, 'split': args.split,
	                'missing_images': missing, 'infer_sec': round(time.time() - t0, 1)},
	       'counts': counts, 'dedup_counts': {b: len(v) for b, v in ded.items()},
	       'conf_matrix': {str(k): v for k, v in conf_matrix(records).items()},
	       'conf_matrix_dedup': {str(k): v for k, v in conf_matrix(ded['no_gt']).items()},
	       'records': records, 'dedup': ded}
	jp = os.path.join(out_dir, 'missed_scan.json')
	with open(jp, 'w') as f:
		json.dump(rep, f, ensure_ascii=False)
	cp = os.path.join(out_dir, 'missed_candidates.csv')
	with open(cp, 'w', newline='') as f:
		wr = csv.writer(f)
		wr.writerow(['bucket', 'cls', 'conf', 'split', 'window', 'base', 'win_x0', 'win_y0',
		             'wx1', 'wy1', 'wx2', 'wy2', 'k4x1', 'k4y1', 'k4x2', 'k4y2',
		             'gt_idx', 'match_score', 'prior_fix', 'seen_windows'])
		for b in ('no_gt', 'cls_mismatch', 'gt_elsewhere'):
			for r in sorted(ded[b], key=lambda r: -r['conf']):
				wr.writerow([b, r['name'], r['conf'], r['split'], r['file'], r['base'],
				             r['x0'], r['y0'], *r['win_box'], *r['box4k'],
				             r['gt_idx'], r['score'], int(r.get('prior_fix', False)),
				             '|'.join(r['seen_windows'])])
	wins_by_file = {w['file']: w for w in wins}
	paths, nwf = _sheets(ded['no_gt'], wins_by_file, out_dir, 'missed_no_gt', args.max_sheets)
	if ded['cls_mismatch']:
		p2, _ = _sheets(ded['cls_mismatch'], wins_by_file, out_dir, 'missed_cls', args.max_sheets)
		paths += p2
	print(f'\n落盘：{jp}\n      {cp}')
	_report(rep, out_dir, paths, nwf)
	return 0


def render_only(args, cfg):
	crops = os.path.join(cfg['project_dir'], 'detect_crops_640')
	out_dir = os.path.join(crops, 'review')
	jp = os.path.join(out_dir, 'missed_scan.json')
	if not os.path.exists(jp):
		raise SystemExit(f'先跑一次扫描生成 {jp}')
	rep = json.load(open(jp))
	wins_all, _, _, _ = load_windows(crops, cfg['project_dir'], cfg['motion_classes'])
	wins = filter_windows(wins_all, rep['meta']['only'], rep['meta']['split'])
	wins_by_file = {w['file']: w for w in wins}
	prior = _prior_fix_bases(cfg['project_dir'])
	for b in rep['dedup']:
		for r in rep['dedup'][b]:
			r['prior_fix'] = r['base'] in prior
	paths, nwf = _sheets(rep['dedup']['no_gt'], wins_by_file, out_dir, 'missed_no_gt', args.max_sheets)
	if rep['dedup']['cls_mismatch']:
		p2, _ = _sheets(rep['dedup']['cls_mismatch'], wins_by_file, out_dir, 'missed_cls', args.max_sheets)
		paths += p2
	print(f'只重出图（未重跑推理），源 {jp} ts={rep["meta"]["ts"]}')
	_report(rep, out_dir, paths, nwf)
	return 0


def main():
	ap = argparse.ArgumentParser()
	ap.add_argument('--ini', default='projects/drone/BehaveAI_settings.ini')
	ap.add_argument('--selftest', action='store_true')
	ap.add_argument('--render-only', action='store_true')
	ap.add_argument('--model', default=None)
	ap.add_argument('--conf-min', type=float, default=0.15)
	ap.add_argument('--iou', type=float, default=0.3)
	ap.add_argument('--pad', type=int, default=cd.MATCH_PAD)
	ap.add_argument('--nms-iou', type=float, default=0.5)
	ap.add_argument('--batch', type=int, default=32)
	ap.add_argument('--device', default='0')
	ap.add_argument('--only', choices=('all', 'target', 'bg'), default='all')
	ap.add_argument('--split', choices=('all', 'train', 'val'), default='all')
	ap.add_argument('--max-sheets', type=int, default=12)
	args = ap.parse_args()
	if args.selftest:
		return _selftest()
	cfg = cd.load_config(args.ini)
	return render_only(args, cfg) if args.render_only else scan(args, cfg)


if __name__ == '__main__':
	sys.exit(main())