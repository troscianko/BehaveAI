#!/usr/bin/env python3
"""
窗库快速复核器：5×3 原生 640 多宫格 + 悬停改框 + 双写 GT。

队列 = projects/drone/detect_crops_640 的窗（manifest.csv 分组），每格一扇 640×640 窗，
框与类名画在图上；鼠标移到框上即选中，可删除 / 改类 / 撤回。无操作即默认正确。

写回（用户拍板"GT + 窗库双写"）：
  1) annot_motion/labels/{train,val}/<base>.txt   —— 真相源，按帧名跨 split 查找
  2) detect_crops_640/labels/{split}/<窗>.txt      —— 派生窗库，同步删/改对应行
  3) detect_crops_640/manifest.csv                —— 对账账本，同步删行/改 label；末框删除转 bg 形式
首次改动前原文备份到 gt_fixlog/<date>/files/，每笔追加 verdicts.tsv，撤销按动作整体还原。

Usage:
  python3 qc_grid_review.py --selftest
  python3 qc_grid_review.py --ini projects/drone/BehaveAI_settings.ini
  python3 qc_grid_review.py --smoke /tmp/grid.png [--page 3] [--only bg]
  python3 qc_grid_review.py --audit
"""
import argparse
import copy
import csv
import json
import os
import re
import sys
import time

import cv2
import numpy as np

import box_geometry as bg
import video_alias as va

CONTRAST_MODES = ('gamma', 'strong', 'raw')
MAN_HEADER = ['video', 'frame', 'split', 'win_x0', 'win_y0', 'gt_idx', 'label',
              'x1', 'y1', 'x2', 'y2', 'status', 'file']
PALETTE = [(0, 255, 0), (0, 165, 255), (255, 0, 255), (0, 255, 255)]
ORPHAN_COLOR = (160, 160, 160)
SEL_COLOR = (0, 255, 255)


# ---------------- 索引与回映射 ----------------

def _stamp(path):
	try:
		st = os.stat(path)
		return (st.st_mtime_ns, st.st_size)
	except OSError:
		return None


def _read_raw(path):
	with open(path, 'r', newline='') as f:
		return f.read()


def _write_raw(path, text):
	with open(path, 'w', newline='') as f:
		f.write(text)


def _split_lines(text):
	return re.findall(r'.*\n|.+', text)


def _row_cls(raw, nc=None):
	p = raw.split()
	if len(p) < 5:
		return None
	try:
		c = int(float(p[0]))
	except ValueError:
		return None
	return c if (nc is None or c < nc) else None


def gt_index(project_dir):
	"""{base: (split, path)}；必须跨 train/val —— assign_runs 重排划分后 338/1031 行
	manifest.split 与 GT 所在目录不一致。"""
	idx = {}
	for sp in ('train', 'val'):
		d = os.path.join(project_dir, 'annot_motion', 'labels', sp)
		if not os.path.isdir(d):
			continue
		for fn in sorted(os.listdir(d)):
			if fn.endswith('.txt'):
				idx[fn[:-4]] = (sp, os.path.join(d, fn))
	return idx


def uncovered_gt(gt_idx, man_rows, nc):
	"""GT 有目标、窗库里却没有任何窗的帧 -> [(base, 活行数)]，按 base 排序。
	audit 的三恒等式只查窗库->GT 方向，查不出这类缺口：新标注不重建就既不显示、也不报警。
	空标帧无窗属正常（建库不给空帧建窗），不计入。"""
	lib = {f'{r[0]}_{r[1]}' for r in man_rows}
	out = []
	for base in sorted(gt_idx):
		if base in lib:
			continue
		n = len(load_gt_model(gt_idx[base][1], nc)['valid'])
		if n:
			out.append((base, n))
	return out


def load_gt_model(path, nc):
	"""文件全部行（含无效行，逐字保留）+ 有效行 uid 表。gt_idx 是 load_frame_gt 过滤后的下标，
	不是文件行号：len(parts)<5 或 cls>=nc 的行被跳过。"""
	lines = _split_lines(_read_raw(path)) if os.path.exists(path) else []
	rows, valid = [], []
	for ln, raw in enumerate(lines):
		c = _row_cls(raw, nc)
		uid = len(rows)
		rows.append({'uid': uid, 'ln': ln, 'raw': raw, 'cls': c, 'alive': True})
		if c is not None:
			valid.append({'uid': uid, 'ln': ln, 'cls': c})
	return {'path': path, 'rows': rows, 'valid': valid, 'stamp': _stamp(path)}


def load_crop_model(path):
	lines = _split_lines(_read_raw(path)) if os.path.exists(path) else []
	rows = [{'uid': i, 'ln': i, 'raw': raw, 'cls': _row_cls(raw), 'alive': True}
	        for i, raw in enumerate(lines)]
	return {'path': path, 'rows': rows, 'stamp': _stamp(path)}


def model_text(model):
	return ''.join(r['raw'] for r in model['rows'] if r['alive'])


def _find_man_row(man, file, gt_idx):
	for i, r in enumerate(man):
		if r[12] == file and r[11] == 'kept' and r[5] == str(gt_idx):
			return i
	return None


def load_windows(crops_dir, project_dir, names):
	"""返回 (windows 全量, manifest_rows, models, warns)。窗内第 i 个 kept 框 ↔ 窗 txt 第 i 行
	（建库同一 w['gts'] 顺序写出，且断言 labels 行数 == kept）。过滤见 filter_windows。"""
	with open(os.path.join(crops_dir, 'manifest.csv'), newline='') as f:
		rd = csv.reader(f)
		next(rd)
		man = [list(r) for r in rd]
	gti = gt_index(project_dir)
	build_mtime = os.path.getmtime(os.path.join(crops_dir, 'manifest.csv'))
	dims_cache = {}

	def frame_dims(base):
		"""只读图头取 4K 尺寸；仅对"GT 比建库新"的帧调用，避免 850 帧全读（实测 3.8s）。"""
		if base not in dims_cache:
			dims_cache[base] = None
			for sp in ('train', 'val'):
				p = os.path.join(project_dir, 'annot_motion', 'images', sp, base + '.jpg')
				if os.path.exists(p):
					from PIL import Image
					with Image.open(p) as im:
						dims_cache[base] = im.size
					break
		return dims_cache[base]

	models, groups, order = {}, {}, []
	for i, r in enumerate(man):
		if not r[12]:
			continue
		key = (r[2], r[12])
		if key not in groups:
			groups[key] = {'kept': [], 'bg': None}
			order.append(key)
		if r[11] == 'kept':
			groups[key]['kept'].append(i)
		elif r[11] == 'bg':
			groups[key]['bg'] = i

	windows, warns = [], []
	for key in order:
		sp, fn = key
		g = groups[key]
		r0 = man[g['kept'][0]] if g['kept'] else man[g['bg']]
		base = f'{r0[0]}_{r0[1]}'
		label_path = os.path.join(crops_dir, 'labels', sp, fn[:-4] + '.txt')
		models[label_path] = load_crop_model(label_path)
		cm = models[label_path]
		gt = gti.get(base)
		gt_path = gt[1] if gt else None
		if gt_path and gt_path not in models:
			models[gt_path] = load_gt_model(gt_path, len(names))
		gm = models.get(gt_path)
		if gt_path is None:
			warns.append(f'{fn}: 帧 {base} 在 annot_motion 两个 split 都找不到 GT')
		if len(cm['rows']) != len(g['kept']):
			warns.append(f'{fn}: 窗 txt {len(cm["rows"])} 行 != manifest kept {len(g["kept"])} 行，位置映射失效')
		boxes = []
		x0, y0 = int(r0[3]), int(r0[4])
		dims = frame_dims(base) if (gt_path and os.path.getmtime(gt_path) > build_mtime) else None
		for k, ri in enumerate(g['kept']):
			r = man[ri]
			if r[6] not in names:
				warns.append(f'{fn}: manifest 类名 {r[6]!r} 不在 {names}')
				continue
			gi = int(r[5])
			uid = gm['valid'][gi]['uid'] if gm and gi < len(gm['valid']) else None
			stale = False
			if dims and uid is not None:
				W, H = dims
				p = gm['rows'][uid]['raw'].split()
				xc, yc, bw, bh = map(float, p[1:5])
				exp = (max(0.0, (xc - bw / 2) * W - x0), max(0.0, (yc - bh / 2) * H - y0),
				       min(640.0, (xc + bw / 2) * W - x0), min(640.0, (yc + bh / 2) * H - y0))
				got = (float(r[7]), float(r[8]), float(r[9]), float(r[10]))
				if max(abs(a - b) for a, b in zip(exp, got)) > 0.6:
					stale = True
					warns.append(f'{fn}: gt_idx={gi} 几何错位 窗{tuple(round(v) for v in got)} '
					             f'!= GT 反映射 {tuple(round(v) for v in exp)}（GT 在建库后被改，先重建）')
			boxes.append({'cls': names.index(r[6]), 'name': r[6],
			              'x1': float(r[7]), 'y1': float(r[8]),
			              'x2': float(r[9]), 'y2': float(r[10]),
			              'gt_idx': gi, 'gt_uid': uid, 'stale': stale,
			              'crop_uid': cm['rows'][k]['uid'] if k < len(cm['rows']) else None})
		windows.append({'file': fn, 'split': sp, 'video': r0[0], 'frame': int(r0[1]),
		                'base': base, 'x0': int(r0[3]), 'y0': int(r0[4]),
		                'img_path': os.path.join(crops_dir, 'images', sp, fn),
		                'label_path': label_path, 'gt_path': gt_path,
		                'gt_split': gt[0] if gt else None,
		                'boxes': boxes, 'kind': 'target' if boxes else 'bg'})

	windows.sort(key=lambda w: (w['video'], w['frame'], w['x0'], w['y0']))
	return windows, man, models, warns


def filter_windows(windows, only='all', split='all', video=None):
	"""显示队列过滤。Editor 必须拿全量窗（补框要同步同帧所有窗），故过滤只在显示层做。
	返回的是同一批 dict 对象的子集，身份共享。"""
	out = windows
	if only != 'all':
		out = [w for w in out if w['kind'] == only]
	if split != 'all':
		out = [w for w in out if w['split'] == split]
	if video:
		out = [w for w in out if video in w['video']]
	return out


def box_orphan(win, box, models):
	gm = models.get(win['gt_path'])
	if gm is None or box['gt_uid'] is None:
		return True
	return not gm['rows'][box['gt_uid']]['alive']


# ---------------- 双写编辑 ----------------

class Editor:
	def __init__(self, crops_dir, fix_dir, windows, man_rows, models, names):
		self.crops_dir = crops_dir
		self.fix_dir = fix_dir
		self.windows = windows
		self.man = man_rows
		self.models = models
		self.names = names
		self.man_path = os.path.join(crops_dir, 'manifest.csv')
		self.files_dir = os.path.join(fix_dir, 'files')
		self.ledger = os.path.join(fix_dir, 'verdicts.tsv')
		self.undo_stack = []
		self.backed = set()
		self.edits = 0
		self.last_add = None
		self.man_stamp = _stamp(self.man_path)

	def _check_fresh(self, paths):
		"""标注工具可能在并行写 GT（实测 BehaveAI_annotation.py 实时落盘）。
		内存模型一旦陈旧就拒写，否则会把用户刚标的框覆盖掉。"""
		for p in paths:
			want = self.man_stamp if p == self.man_path else self.models.get(p, {}).get('stamp')
			if want is not None and _stamp(p) != want:
				return f'{os.path.basename(p)} 已被外部修改（标注工具在跑？），按 r 重新加载后再改'
		return None

	def _restamp(self, paths):
		for p in paths:
			if p == self.man_path:
				self.man_stamp = _stamp(p)
			elif p in self.models:
				self.models[p]['stamp'] = _stamp(p)

	def _backup(self, path):
		if path in self.backed or not os.path.exists(path):
			return
		os.makedirs(self.files_dir, exist_ok=True)
		name = os.path.basename(path)
		if path != self.man_path:
			sp = os.path.basename(os.path.dirname(path))
			kind = 'gt' if 'annot_motion' in path else 'crop'
			name = f'{kind}_{sp}_{name}'
		dst = os.path.join(self.files_dir, name)
		# 写一次即定：重启进程后再改同一文件，不能把"首次改动前的原文"覆盖成中间态
		if not os.path.exists(dst):
			_write_raw(dst, _read_raw(path))
		self.backed.add(path)

	def _snapshot(self, paths, wins):
		self.undo_stack.append({
			'files': [(p, _read_raw(p)) for p in paths if os.path.exists(p)],
			'models': [(p, copy.deepcopy(self.models[p])) for p in paths if p in self.models],
			'man': list(self.man),
			'wins': [(w['file'], copy.deepcopy(w['boxes']), w['kind']) for w in wins]})

	def _write_manifest(self):
		with open(self.man_path, 'w', newline='') as f:
			wr = csv.writer(f)
			wr.writerow(MAN_HEADER)
			wr.writerows(self.man)

	def _log(self, win, action, detail):
		os.makedirs(self.fix_dir, exist_ok=True)
		with open(self.ledger, 'a') as f:
			f.write(f'{time.strftime("%F %T")}\t{win["base"]}\t{win["file"]}\t{action}\t{detail}\n')

	def delete(self, win, bi):
		"""删一个 GT 目标 = 从**所有**引用它的窗一并移除。
		gt_idx/crop_uid 是文件位置序，只删当前窗会让同帧别窗在重载后指到错行（实测坐实）。"""
		if not (0 <= bi < len(win['boxes'])):
			return '无选中框'
		box = win['boxes'][bi]
		if box['crop_uid'] is None:
			return f'{win["file"]}: 窗 txt 行位置映射失效，拒绝删除'
		if box.get('stale'):
			return f'{win["file"]}: 窗库与 GT 几何已错位，先跑 build_detect_crops.py 重建'
		gm = self.models.get(win['gt_path'])
		gt_row = gm['rows'][box['gt_uid']] if gm and box['gt_uid'] is not None else None
		killed = gt_row is not None and gt_row['alive']
		same_frame = [w for w in self.windows if w['base'] == win['base']]
		refs = {}
		for w in same_frame:
			for j, b in enumerate(w['boxes']):
				if b is box or (killed and b['gt_uid'] == box['gt_uid']):
					refs.setdefault(w['file'], (w, []))[1].append(j)
		man_idx = {}
		for file, (w, js) in refs.items():
			for j in js:
				ri = _find_man_row(self.man, file, w['boxes'][j]['gt_idx'])
				if ri is None:
					return f'manifest 找不到 {file} gt_idx={w["boxes"][j]["gt_idx"]} 的 kept 行'
				man_idx[(file, j)] = ri
		paths = [self.man_path] + [w['label_path'] for w, _ in refs.values()]
		if killed:
			paths.append(win['gt_path'])
		err = self._check_fresh(paths)
		if err:
			return err
		self._snapshot(paths, [w for w, _ in refs.values()])
		for p in paths:
			self._backup(p)
		deleted_idx = box['gt_idx']
		if killed:
			gt_row['alive'] = False
			_write_raw(win['gt_path'], model_text(gm))
		for file, (w, js) in refs.items():
			cm = self.models[w['label_path']]
			last = len(w['boxes']) == len(js)
			for n, j in enumerate(sorted(js, reverse=True)):
				b = w['boxes'][j]
				if b['crop_uid'] is not None:
					cm['rows'][b['crop_uid']]['alive'] = False
				ri = man_idx[(file, j)]
				if last and n == len(js) - 1:
					r = list(self.man[ri])
					r[5], r[6], r[11] = '-1', 'background', 'bg'
					r[7:11] = ['', '', '', '']
					self.man[ri] = r
				else:
					del self.man[ri]
					for k in list(man_idx):
						if man_idx[k] > ri:
							man_idx[k] -= 1
				w['boxes'].pop(j)
			_write_raw(w['label_path'], model_text(cm))
			w['kind'] = 'target' if w['boxes'] else 'bg'
		# gt_idx 是 GT 文件序：删一行后同帧所有窗与 manifest 的后续序号必须 -1
		if killed:
			for w in same_frame:
				for b in w['boxes']:
					if b['gt_idx'] > deleted_idx:
						b['gt_idx'] -= 1
			for i, r in enumerate(self.man):
				if r[11] == 'kept' and f'{r[0]}_{r[1]}' == win['base'] and int(r[5]) > deleted_idx:
					nr = list(r)
					nr[5] = str(int(r[5]) - 1)
					self.man[i] = nr
		self._write_manifest()
		self._restamp(paths)
		self._log(win, 'delete', f'gt_idx={deleted_idx} cls={box["name"]} '
		                         f'win_box=({box["x1"]:.0f},{box["y1"]:.0f},{box["x2"]:.0f},{box["y2"]:.0f}) '
		                         f'windows={len(refs)}' + ('' if killed else ' orphan'))
		self.edits += 1
		return None

	def relabel(self, win, bi, new_cls):
		if not (0 <= bi < len(win['boxes'])):
			return '无选中框'
		box = win['boxes'][bi]
		if box['cls'] == new_cls:
			return '类已相同'
		gm = self.models.get(win['gt_path'])
		gt_row = gm['rows'][box['gt_uid']] if gm and box['gt_uid'] is not None else None
		if gt_row is None or not gt_row['alive']:
			return '孤儿框：GT 行已不存在，无法改类'
		if box['crop_uid'] is None:
			return f'{win["file"]}: 窗 txt 行位置映射失效，拒绝改类'
		if box.get('stale'):
			return f'{win["file"]}: 窗库与 GT 几何已错位，先跑 build_detect_crops.py 重建'
		# 该 GT 行被哪些窗引用：改类必须全部同步，否则别窗留旧类
		# （实测复核一轮后留下 2 处"GT cls != 窗 cls"，根因就是只改了操作窗）
		refs = [(w, b) for w in self.windows if w['base'] == win['base']
		        for b in w['boxes'] if b['gt_uid'] == gt_row['uid']]
		for w, b in refs:
			if b['crop_uid'] is None:
				return f'{w["file"]}: 窗 txt 行位置映射失效，拒绝改类'
			if _find_man_row(self.man, w['file'], b['gt_idx']) is None:
				return f'manifest 找不到 {w["file"]} gt_idx={b["gt_idx"]} 的 kept 行'
		paths = [win['gt_path'], self.man_path] + list({w['label_path'] for w, _ in refs})
		err = self._check_fresh(paths)
		if err:
			return err
		self._snapshot(paths, list({w['file']: w for w, _ in refs}.values()))
		for p in paths:
			self._backup(p)
		old = self.names[gt_row['cls']]
		gt_row['raw'] = re.sub(r'^\s*\S+', str(new_cls), gt_row['raw'], count=1)
		gt_row['cls'] = new_cls
		_write_raw(win['gt_path'], model_text(gm))
		for w, b in refs:
			cm = self.models[w['label_path']]
			cr = cm['rows'][b['crop_uid']]
			cr['raw'] = re.sub(r'^\s*\S+', str(new_cls), cr['raw'], count=1)
			cr['cls'] = new_cls
			_write_raw(w['label_path'], model_text(cm))
			b['cls'], b['name'] = new_cls, self.names[new_cls]
			ri = _find_man_row(self.man, w['file'], b['gt_idx'])
			r = list(self.man[ri])
			r[6] = self.names[new_cls]
			self.man[ri] = r
		self._write_manifest()
		self._restamp(paths)
		self._log(win, f'relabel->{self.names[new_cls]}',
		          f'gt_idx={box["gt_idx"]} {old}->{self.names[new_cls]} windows={len(refs)}')
		self.edits += 1
		return None

	def add(self, win, cls, box4k, W, H, edge_cut=0.2, dup_iou=0.5, min_side=4):
		"""补框：写 GT + 该帧所有窗内面积 >=(1-edge_cut) 的窗 + manifest。
		只补当前窗会让同帧别窗继续把该目标当背景教，故必须多窗同步。
		拒绝时不写任何一处；成功后 self.last_add 记 gt_idx 与命中窗。"""
		if not (0 <= cls < len(self.names)):
			return f'类别 {cls} 越界'
		gm = self.models.get(win['gt_path'])
		if gm is None:
			return f'帧 {win["base"]} 在 annot_motion 无 GT 文件，拒绝新建'
		x1, y1, x2, y2 = box4k
		if x2 < x1:
			x1, x2 = x2, x1
		if y2 < y1:
			y1, y2 = y2, y1
		raw_area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
		bx1, by1 = max(0.0, min(x1, W)), max(0.0, min(y1, H))
		bx2, by2 = max(0.0, min(x2, W)), max(0.0, min(y2, H))
		if bx2 - bx1 < min_side or by2 - by1 < min_side:
			return f'框太小（{bx2 - bx1:.0f}x{by2 - by1:.0f}px，最小边 {min_side}）'
		if raw_area > 0 and (bx2 - bx1) * (by2 - by1) / raw_area < 1.0 - edge_cut:
			return '框大部分在 4K 画面外，拒绝贴边硬画'
		box = (bx1, by1, bx2, by2)
		best = None
		for r in gm['rows']:
			if not r['alive'] or r['cls'] is None:
				continue
			p = r['raw'].split()
			xc, yc, bw, bh = map(float, p[1:5])
			g = ((xc - bw / 2) * W, (yc - bh / 2) * H, (xc + bw / 2) * W, (yc + bh / 2) * H)
			s = bg.iou(box, g)
			if s >= dup_iou and (best is None or s > best[0]):
				best = (s, r, g)
		if best is not None:
			s, r, g = best
			if any(b['gt_uid'] == r['uid'] for b in win['boxes']):
				return f'本窗已显示该 GT 框（containment IoU {s:.2f}），重复'
			# 该目标已标在 GT 里、只是没落进本窗（建库共窗聚类分到别窗）。
			# 拒绝会让本窗继续把它当背景教，故改为把已有 GT 框链接进窗，不新建 GT。
			return self._link(win, r, g, edge_cut)
		targets = self._targets_for(win['base'], box, edge_cut)
		paths = [win['gt_path'], self.man_path] + [w['label_path'] for w, _ in targets]
		err = self._check_fresh(paths)
		if err:
			return err
		self._snapshot(paths, [w for w, _ in targets])
		for p in paths:
			self._backup(p)
		new_uid = len(gm['rows'])
		new_idx = sum(1 for r in gm['rows'] if r['alive'] and r['cls'] is not None)
		xc, yc = (box[0] + box[2]) / 2 / W, (box[1] + box[3]) / 2 / H
		bw, bh = (box[2] - box[0]) / W, (box[3] - box[1]) / H
		gm['rows'].append({'uid': new_uid, 'ln': new_uid, 'cls': cls, 'alive': True,
		                   'raw': f'{cls} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}\n'})
		_write_raw(win['gt_path'], model_text(gm))
		for w, wb in targets:
			self._append_box(w, wb, cls, new_idx, new_uid)
		self._write_manifest()
		self._restamp(paths)
		self.last_add = {'mode': 'new', 'gt_idx': new_idx,
		                 'windows': [w['file'] for w, _ in targets], 'box4k': box}
		self._log(win, 'add', f'cls={self.names[cls]} 4K=({box[0]:.0f},{box[1]:.0f},{box[2]:.0f},{box[3]:.0f}) '
		                      f'gt_idx={new_idx} windows={len(targets)}')
		self.edits += 1
		return None

	def _targets_for(self, base, box, edge_cut, skip_uid=None):
		"""该帧所有窗内面积 >=(1-edge_cut) 的窗；skip_uid 用于跳过已含该 GT 行的窗。"""
		out = []
		for w in self.windows:
			if w['base'] != base:
				continue
			if skip_uid is not None and any(b['gt_uid'] == skip_uid for b in w['boxes']):
				continue
			mx1, my1 = box[0] - w['x0'], box[1] - w['y0']
			mx2, my2 = box[2] - w['x0'], box[3] - w['y0']
			ix1, iy1 = max(mx1, 0.0), max(my1, 0.0)
			ix2, iy2 = min(mx2, 640.0), min(my2, 640.0)
			area = (mx2 - mx1) * (my2 - my1)
			in_area = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
			if area > 0 and in_area / area >= 1.0 - edge_cut:
				out.append((w, (ix1, iy1, ix2, iy2)))
		return out

	def _append_box(self, w, wb, cls, gt_idx, gt_uid):
		cm = self.models[w['label_path']]
		cuid = len(cm['rows'])
		wxc, wyc = (wb[0] + wb[2]) / 2 / 640.0, (wb[1] + wb[3]) / 2 / 640.0
		ww, wh = (wb[2] - wb[0]) / 640.0, (wb[3] - wb[1]) / 640.0
		cm['rows'].append({'uid': cuid, 'ln': cuid, 'cls': cls, 'alive': True,
		                   'raw': f'{cls} {wxc:.6f} {wyc:.6f} {ww:.6f} {wh:.6f}\n'})
		_write_raw(w['label_path'], model_text(cm))
		w['boxes'].append({'cls': cls, 'name': self.names[cls],
		                   'x1': wb[0], 'y1': wb[1], 'x2': wb[2], 'y2': wb[3],
		                   'gt_idx': gt_idx, 'gt_uid': gt_uid, 'crop_uid': cuid, 'stale': False})
		w['kind'] = 'target'
		# 该窗此前可能是背景空窗：bg 行留着就等于仍把这窗当负样本，与 kept 冲突
		self.man[:] = [r for r in self.man if not (r[12] == w['file'] and r[11] == 'bg')]
		self.man.append([w['video'], str(w['frame']), w['split'], str(w['x0']), str(w['y0']),
		                 str(gt_idx), self.names[cls], f'{wb[0]:.1f}', f'{wb[1]:.1f}',
		                 f'{wb[2]:.1f}', f'{wb[3]:.1f}', 'kept', w['file']])

	def _link(self, win, gt_row, g4k, edge_cut):
		"""把已有 GT 框补进窗（几何以 GT 为准，不用手画的粗略框），不新建 GT 行。"""
		gm = self.models[win['gt_path']]
		targets = self._targets_for(win['base'], g4k, edge_cut, skip_uid=gt_row['uid'])
		if not any(w is win for w, _ in targets):
			return f'该 GT 框在本窗内不足 {100 * (1 - edge_cut):.0f}%（贴边），不补'
		gi = sum(1 for r in gm['rows'][:gt_row['uid']] if r['alive'] and r['cls'] is not None)
		paths = [self.man_path] + [w['label_path'] for w, _ in targets]
		err = self._check_fresh(paths)
		if err:
			return err
		self._snapshot(paths, [w for w, _ in targets])
		for p in paths:
			self._backup(p)
		for w, wb in targets:
			self._append_box(w, wb, gt_row['cls'], gi, gt_row['uid'])
		self._write_manifest()
		self._restamp(paths)
		self.last_add = {'mode': 'link', 'gt_idx': gi,
		                 'windows': [w['file'] for w, _ in targets], 'box4k': g4k}
		self._log(win, 'link', f'cls={self.names[gt_row["cls"]]} gt_idx={gi} '
		                       f'4K=({g4k[0]:.0f},{g4k[1]:.0f},{g4k[2]:.0f},{g4k[3]:.0f}) windows={len(targets)}')
		self.edits += 1
		return None

	def repair(self, apply=False):
		"""对账修复，只写派生侧（窗 txt + manifest），**从不动 GT**：
		1. 窗框类与 GT 类不符 → 以 GT 为准（旧版 relabel 未多窗同步留下的残迹）；
		2. 同一窗 bg 行与 kept 行共存 / 多条 bg → 删多余 bg 行。
		默认只报方案，apply=True 才落盘（一次快照，可 u 撤回）。"""
		files = {w['file'] for w in self.windows}
		by_file = {w['file']: w for w in self.windows}
		fix_cls = []
		for w in self.windows:
			gm = self.models.get(w['gt_path'])
			for b in w['boxes']:
				row = gm['rows'][b['gt_uid']] if gm and b['gt_uid'] is not None else None
				if row is None or not row['alive'] or row['cls'] == b['cls'] or b['crop_uid'] is None:
					continue
				fix_cls.append((w, b, row['cls']))
		sts = {}
		for i, r in enumerate(self.man):
			if r[12] in files:
				sts.setdefault(r[12], []).append((i, r[11]))
		drop_bg = []
		for f, items in sts.items():
			bgs = [i for i, s in items if s == 'bg']
			if not bgs:
				continue
			nk = sum(1 for _, s in items if s == 'kept')
			drop_bg.extend((f, i) for i in (bgs if nk else bgs[1:]))
		plan = {'cls': [f'{w["file"]}: gt_idx={b["gt_idx"]} 窗 {b["cls"]} -> GT {c}'
		                for w, b, c in fix_cls],
		        'bg_drop': [f'{f}: 删多余 bg 行' for f, _ in drop_bg]}
		if not apply or not (fix_cls or drop_bg):
			return plan
		paths = [self.man_path] + list({w['label_path'] for w, _, _ in fix_cls})
		err = self._check_fresh(paths)
		if err:
			return {'error': err}
		self._snapshot(paths, list({w['file']: w for w, _, _ in fix_cls}.values()))
		for p in paths:
			self._backup(p)
		for w, b, c in fix_cls:
			old = b['name']
			cm = self.models[w['label_path']]
			cr = cm['rows'][b['crop_uid']]
			cr['raw'] = re.sub(r'^\s*\S+', str(c), cr['raw'], count=1)
			cr['cls'] = c
			b['cls'], b['name'] = c, self.names[c]
			ri = _find_man_row(self.man, w['file'], b['gt_idx'])
			if ri is not None:
				r = list(self.man[ri])
				r[6] = self.names[c]
				self.man[ri] = r
			self._log(w, 'repair-cls', f'gt_idx={b["gt_idx"]} {old}->{self.names[c]} 以 GT 为准')
		for p in paths:
			if p != self.man_path:
				_write_raw(p, model_text(self.models[p]))
		for f, i in sorted(drop_bg, key=lambda t: -t[1]):
			del self.man[i]
			self._log(by_file[f], 'repair-bg', '删多余 bg 行')
		self._write_manifest()
		self._restamp(paths)
		self.edits += 1
		plan['applied'] = True
		return plan

	def undo(self):
		if not self.undo_stack:
			return False
		e = self.undo_stack.pop()
		for p, txt in e['files']:
			_write_raw(p, txt)
		for p, m in e['models']:
			self.models[p] = m
		self.man[:] = e['man']
		self._restamp([p for p, _ in e['files']] + [self.man_path])
		for file, boxes, kind in e['wins']:
			for w in self.windows:
				if w['file'] == file:
					w['boxes'], w['kind'] = boxes, kind
					break
		self.edits = max(0, self.edits - 1)
		self._log({'base': '-', 'file': file}, 'UNDO', 'restore')
		return True


def audit(windows, man_rows, models, names, gt_idx=None):
	"""三恒等式：kept 行数 == 窗 txt 总行数；每 kept 行命中活 GT 行且类名一致；每窗 txt 行数 == 该窗 kept 数。
	GT 行已死/缺失记为 orphan（已知合法状态：GT 先改、窗库未重建），不算恒等式失败。
	一个 GT 框可标进多扇窗，故 kept 是 (窗,框) 对数；kept_unique 按 (帧,gt_idx) 去重才是 GT 框数。
	传入 gt_idx 时另查反方向覆盖（GT 有目标却无窗），同样是合法状态、不改 ok；
	不传则该项为 None，表示未测量——不能用 0 冒充"无缺口"。"""
	files = {w['file'] for w in windows}
	kept = [r for r in man_rows if r[11] == 'kept' and r[12] in files]
	by_key = {(w['file'], b['gt_idx']): (w, b) for w in windows for b in w['boxes']}
	problems, orphans, lines, stale = [], 0, 0, 0
	for w in windows:
		cm = models.get(w['label_path'])
		n = sum(1 for r in cm['rows'] if r['alive']) if cm else 0
		lines += n
		nk = sum(1 for r in kept if r[12] == w['file'])
		if n != len(w['boxes']) or n != nk:
			problems.append(f'{w["file"]}: txt {n} 行 / 内存 {len(w["boxes"])} 框 / manifest kept {nk} 行')
	for r in kept:
		if r[6] not in names:
			problems.append(f'{r[12]}: manifest 类名 {r[6]!r} 非法')
			continue
		wb = by_key.get((r[12], int(r[5])))
		if wb is None:
			problems.append(f'{r[12]}: kept 行 gt_idx={r[5]} 无对应窗框')
			continue
		w, b = wb
		if b.get('stale'):
			stale += 1
		if names.index(r[6]) != b['cls']:
			problems.append(f'{r[12]}: manifest 类 {r[6]} != 窗框类 {b["name"]}')
		gm = models.get(w['gt_path'])
		row = gm['rows'][b['gt_uid']] if gm and b['gt_uid'] is not None else None
		if row is None or not row['alive']:
			orphans += 1
		elif row['cls'] != b['cls']:
			problems.append(f'{r[12]}: GT cls {row["cls"]} != 窗 cls {b["cls"]}')
	by_file = {}
	for r in man_rows:
		if r[12] in files:
			by_file.setdefault(r[12], []).append(r[11])
	for f, sts in by_file.items():
		nb = sts.count('bg')
		if nb and 'kept' in sts:
			problems.append(f'{f}: bg 行与 kept 行共存（{nb} bg + {sts.count("kept")} kept）')
		elif nb > 1:
			problems.append(f'{f}: {nb} 条 bg 行重复')
	if len(kept) != lines:
		problems.append(f'kept {len(kept)} != 窗 txt 总行数 {lines}')
	unc = uncovered_gt(gt_idx, man_rows, len(names)) if gt_idx is not None else None
	uniq = len({(r[0], r[1], r[5]) for r in kept})
	return {'ok': not problems, 'kept': len(kept), 'crop_lines': lines,
	        'kept_unique': uniq, 'multi_refs': len(kept) - uniq,
	        'orphans': orphans, 'stale': stale, 'windows': len(windows),
	        'uncovered_frames': len(unc) if unc is not None else None,
	        'uncovered_rows': sum(n for _, n in unc) if unc is not None else None,
	        'uncovered': unc[:20] if unc is not None else None,
	        'problems': problems}


def _uncovered_warn(rep):
	n = rep.get('uncovered_frames')
	if not n:
		return None
	return (f'窗库落后于 GT：{n} 帧 / {rep["uncovered_rows"]} 行有目标却无窗，'
	        f'这些新标注在复核器里看不到；重跑 build_detect_crops.py 后再复核')


# ---------------- 渲染纯核心 ----------------

def stretch(img, mode):
	"""假彩色运动图极暗（实测 crop 均值 0.31 / p99=6 / max=255），raw 肉眼近乎全黑。
	gamma 抬暗部；strong 先按 p99.9 线性归一再同 gamma，故逐点 >= gamma。"""
	if mode == 'raw':
		return img
	f = img.astype(np.float32) / 255.0
	if mode == 'strong':
		p = max(1.0, float(np.percentile(img.max(axis=2), 99.9)))
		f = np.clip(f * (255.0 / p), 0.0, 1.0)
	return np.clip(np.power(f, 0.5) * 255.0, 0, 255).astype(np.uint8)


def magnifier_region(box, win_size=640, region=256):
	cx = (box['x1'] + box['x2']) / 2.0
	cy = (box['y1'] + box['y2']) / 2.0
	x0 = max(0, min(win_size - region, int(round(cx - region / 2))))
	y0 = max(0, min(win_size - region, int(round(cy - region / 2))))
	return x0, y0, x0 + region, y0 + region


def hit_test(boxes, x, y):
	best, best_area = None, None
	for i, b in enumerate(boxes):
		if b['x1'] <= x <= b['x2'] and b['y1'] <= y <= b['y2']:
			a = (b['x2'] - b['x1']) * (b['y2'] - b['y1'])
			if best_area is None or a < best_area:
				best, best_area = i, a
	return best


def _draw_boxes(out, boxes, sel, ox, oy, k, orphans=()):
	for i, b in enumerate(boxes):
		orphan = orphans[i] if i < len(orphans) else False
		col = ORPHAN_COLOR if orphan else PALETTE[b['cls'] % len(PALETTE)]
		tag = ' (orphan)' if orphan else ''
		if b.get('stale'):
			col, tag = (60, 60, 255), ' (stale)'
		if i == sel:
			col = SEL_COLOR
		x1, y1 = int(round((b['x1'] - ox) * k)), int(round((b['y1'] - oy) * k))
		x2, y2 = int(round((b['x2'] - ox) * k)), int(round((b['y2'] - oy) * k))
		cv2.rectangle(out, (x1, y1), (x2, y2), col, 3 if i == sel else 2)
		txt = b['name'] + tag
		cv2.putText(out, txt, (x1, max(13, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1, cv2.LINE_AA)
		if (x2 - x1) < 28 or (y2 - y1) < 28:
			cv2.drawMarker(out, ((x1 + x2) // 2, (y1 + y2) // 2), col, cv2.MARKER_CROSS, 22, 1)


def _cell_meta(w, rev):
	"""OSD 显示实际视频名 + 帧号 @窗原点。
	manifest 的 video 列是 video_label_aliases 映射后的 GT 前缀，用户认不出原视频名。"""
	name = rev.get(w['video'], w['video'])
	return f'{name} {w["frame"]}@{w["x0"]},{w["y0"]}'


def render_cell(img, boxes, sel, mode, meta='', cell=640, hovered=False, orphans=(), base=None, preview=None):
	out = (base if base is not None else stretch(img, mode)).copy()
	H, W = out.shape[:2]
	_draw_boxes(out, boxes, sel, 0, 0, 1.0, orphans)
	if preview:
		cv2.rectangle(out, (int(preview[0]), int(preview[1])), (int(preview[2]), int(preview[3])),
		              SEL_COLOR, 1)
	if not boxes:
		cv2.putText(out, 'bg', (W - 40, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (120, 120, 120), 1, cv2.LINE_AA)
	if meta:
		tw = cv2.getTextSize(meta, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)[0][0]
		cv2.rectangle(out, (0, 0), (min(tw + 10, W - 1), 20), (0, 0, 0), -1)
		cv2.putText(out, meta, (5, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 220, 255), 1, cv2.LINE_AA)
	cv2.rectangle(out, (0, 0), (W - 1, H - 1), SEL_COLOR if hovered else (70, 70, 70), 1)
	if cell != W:
		out = cv2.resize(out, (cell, cell), interpolation=cv2.INTER_AREA)
	return out


def mag_region_for(box, win_size=640):
	"""小目标给更高倍率：bird 框常仅 10x25px，固定 256 区域只有 2.4x 仍判不动。"""
	span = max(box['x2'] - box['x1'], box['y2'] - box['y1'])
	return magnifier_region(box, win_size, int(min(320, max(96, span * 6))))


def render_magnifier(img, boxes, sel, mode, size=620):
	base = stretch(img, mode)
	if sel is not None and 0 <= sel < len(boxes):
		x0, y0, x1, y1 = mag_region_for(boxes[sel])
	else:
		x0, y0, x1, y1 = 0, 0, base.shape[1], base.shape[0]
	k = size / float(x1 - x0)
	out = cv2.resize(base[y0:y1, x0:x1], (size, size), interpolation=cv2.INTER_NEAREST)
	_draw_boxes(out, boxes, sel, x0, y0, k)
	cv2.rectangle(out, (0, 0), (size - 1, size - 1), (90, 90, 90), 1)
	cv2.putText(out, f'{k:.1f}x', (6, size - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 220, 255), 1, cv2.LINE_AA)
	return out


def paginate(windows, per_page):
	return [windows[i:i + per_page] for i in range(0, len(windows), per_page)]


# ---------------- selftest ----------------

def _fixture(tmp):
	"""造一个覆盖已坐实事实的最小项目树（4K 层用 1000x1000，几何与 manifest 自洽）。"""
	P = os.path.join(tmp, 'proj')
	C = os.path.join(P, 'detect_crops_640')
	for d in ('annot_motion/labels/train', 'annot_motion/labels/val',
	          'annot_motion/images/train', 'annot_motion/images/val',
	          'detect_crops_640/images/train', 'detect_crops_640/images/val',
	          'detect_crops_640/labels/train', 'detect_crops_640/labels/val'):
		os.makedirs(os.path.join(P, d), exist_ok=True)

	def w(p, s):
		with open(os.path.join(P, p), 'w') as f:
			f.write(s)

	# GT 全在 train；vidA_10 的窗却落在 val（跨 split 事实）
	# vidA_10 首行是无效行(cls 9 >= nc)，故 gt_idx 0 -> 文件行 1（行号≠下标事实）
	# row0 drone 4K(400,100)-(440,130)：原点 0 与 320 的两窗都能装下 -> 共享同一 GT 行
	# row1 bird  4K(300,300)-(320,340)：只落在原点 0 的窗
	w('annot_motion/labels/train/vidA_10.txt',
	  '9 0.500000 0.500000 0.100000 0.100000\n'
	  '0 0.420000 0.115000 0.040000 0.030000\n'
	  '1 0.310000 0.320000 0.020000 0.040000\n')
	w('annot_motion/labels/train/vidA_11.txt', '0 0.220000 0.215000 0.040000 0.030000\n')
	w('annot_motion/labels/train/vidA_13.txt', '0 0.500000 0.500000 0.020000 0.020000\n')
	w('annot_motion/labels/train/vidA_12.txt', '')
	for base in ('vidA_10', 'vidA_11', 'vidA_12', 'vidA_13'):
		im = np.zeros((1000, 1000, 3), np.uint8)
		im[:, :] = (4, 6, 5)
		cv2.imwrite(os.path.join(P, 'annot_motion/images/train', base + '.jpg'), im)

	crop_lines = {
		'val/vidA_10_0_0': '0 0.656250 0.179688 0.062500 0.046875\n'
		                   '1 0.484375 0.500000 0.031250 0.062500\n',
		'val/vidA_10_320_0': '0 0.156250 0.179688 0.062500 0.046875\n',
		'train/vidA_11_0_0': '0 0.343750 0.335938 0.062500 0.046875\n',
		'train/vidA_12_320_320': '',
		'train/vidA_13_0_0': '0 0.031250 0.031250 0.031250 0.031250\n',
	}
	for k, v in crop_lines.items():
		w('detect_crops_640/labels/' + k + '.txt', v)
		sp, stem = k.split('/')
		im = np.zeros((640, 640, 3), np.uint8)
		im[:, :] = (4, 6, 5)
		cv2.rectangle(im, (400, 100), (440, 130), (255, 255, 255), -1)
		cv2.imwrite(os.path.join(C, 'images', sp, stem + '.jpg'), im)

	rows = [
		['vidA', '10', 'val', '0', '0', '0', 'drone', '400.0', '100.0', '440.0', '130.0', 'kept', 'vidA_10_0_0.jpg'],
		['vidA', '10', 'val', '0', '0', '1', 'bird', '300.0', '300.0', '320.0', '340.0', 'kept', 'vidA_10_0_0.jpg'],
		['vidA', '10', 'val', '320', '0', '0', 'drone', '80.0', '100.0', '120.0', '130.0', 'kept', 'vidA_10_320_0.jpg'],
		['vidA', '11', 'train', '0', '0', '0', 'drone', '200.0', '200.0', '240.0', '230.0', 'kept', 'vidA_11_0_0.jpg'],
		['vidA', '12', 'train', '320', '320', '-1', 'background', '', '', '', '', 'bg', 'vidA_12_320_320.jpg'],
		['vidA', '13', 'train', '0', '0', '5', 'drone', '10.0', '10.0', '30.0', '30.0', 'kept', 'vidA_13_0_0.jpg'],
	]
	with open(os.path.join(C, 'manifest.csv'), 'w', newline='') as f:
		cw = csv.writer(f)
		cw.writerow(MAN_HEADER)
		cw.writerows(rows)
	return P, C


def _load(P, C, **kw):
	w, m, mod, warns = load_windows(C, P, ['drone', 'bird'])
	return filter_windows(w, **kw), m, mod, warns


def _selftest():
	import tempfile
	tmp = tempfile.mkdtemp()
	P, C = _fixture(tmp)
	names = ['drone', 'bird']
	wins, man, models, warns = _load(P, C)
	by = {w['file']: w for w in wins}
	fix = os.path.join(tmp, 'fix')

	# T1 跨 split 回映射：窗在 val，GT 在 train
	w10 = by['vidA_10_0_0.jpg']
	assert w10['split'] == 'val' and w10['gt_split'] == 'train', w10

	# T40 OSD 用实际视频名 + 帧号 @窗原点；未配别名时回落到 GT 前缀
	rev = va.reverse_aliases(va.parse_aliases('new_v_0103:vidA, new_w_0104:vidB'))
	assert _cell_meta({'base': 'vidA_10', 'frame': 10, 'x0': 0, 'y0': 0, 'video': 'vidA'}, rev) == \
		'new_v_0103 10@0,0'
	assert _cell_meta({'base': 'vidC_11', 'frame': 11, 'x0': 1, 'y0': 2, 'video': 'vidC'}, {}) == \
		'vidC 11@1,2'
	assert w10['gt_path'].endswith('annot_motion/labels/train/vidA_10.txt'), w10['gt_path']

	# T2 gt_idx -> 文件行号（首行无效，故 0->1, 1->2）
	gm = models[w10['gt_path']]
	assert [r['ln'] for r in gm['valid']] == [1, 2], gm['valid']
	assert gm['rows'][1]['cls'] == 0 and gm['rows'][2]['cls'] == 1
	assert w10['boxes'][0]['gt_uid'] == gm['valid'][0]['uid']
	assert w10['boxes'][1]['gt_uid'] == gm['valid'][1]['uid']

	# T3 窗 txt 位置映射：同帧两窗各自独立行号
	assert [b['crop_uid'] for b in w10['boxes']] == [0, 1], w10['boxes']
	w10b = by['vidA_10_320_0.jpg']
	assert [b['crop_uid'] for b in w10b['boxes']] == [0], w10b['boxes']
	assert w10b['gt_path'] == w10['gt_path']  # 共享同一 GT 文件

	ed = Editor(C, fix, wins, man, models, names)
	gt_orig = open(w10['gt_path']).read()
	crop_orig = open(w10['label_path']).read()
	man_orig = open(os.path.join(C, 'manifest.csv')).read()

	# T4 删除双写 + 备份 + 同帧其它窗转孤儿
	assert ed.delete(w10, 0) is None
	assert open(w10['gt_path']).read() == (
		'9 0.500000 0.500000 0.100000 0.100000\n1 0.310000 0.320000 0.020000 0.040000\n')
	assert open(w10['label_path']).read() == '1 0.484375 0.500000 0.031250 0.062500\n'
	assert len(w10['boxes']) == 1 and w10['boxes'][0]['name'] == 'bird'
	assert sum(1 for r in man if r[11] == 'kept') == 3
	# 同一 GT 目标从所有引用窗一并移除（不是只删当前窗）
	assert not w10b['boxes'] and w10b['kind'] == 'bg', w10b['boxes']
	bk = os.path.join(fix, 'files')
	assert open(os.path.join(bk, 'gt_train_vidA_10.txt')).read() == gt_orig
	assert open(os.path.join(bk, 'crop_val_vidA_10_0_0.txt')).read() == crop_orig
	assert open(os.path.join(bk, 'manifest.csv')).read() == man_orig
	assert os.path.exists(os.path.join(fix, 'verdicts.tsv'))

	# T7 撤销：三处逐字节还原
	assert ed.undo() is True
	assert open(w10['gt_path']).read() == gt_orig
	assert open(w10['label_path']).read() == crop_orig
	assert open(os.path.join(C, 'manifest.csv')).read() == man_orig
	assert len(w10['boxes']) == 2 and box_orphan(w10b, w10b['boxes'][0], models) is False

	# T5 改类双写：只动首 token，其余字节不变
	w11 = by['vidA_11_0_0.jpg']
	gt11 = open(w11['gt_path']).read()
	crop11 = open(w11['label_path']).read()
	assert ed.relabel(w11, 0, 1) is None
	assert open(w11['gt_path']).read() == '1' + gt11[1:]
	assert open(w11['label_path']).read() == '1' + crop11[1:]
	assert [r for r in man if r[12] == 'vidA_11_0_0.jpg'][0][6] == 'bird'
	assert w11['boxes'][0]['name'] == 'bird'
	ed.undo()

	# T6 末框删除 -> 窗 txt 空、manifest 行转 bg 形式、恒等式仍成立
	assert ed.delete(w11, 0) is None
	assert open(w11['label_path']).read() == ''
	r11 = [r for r in man if r[12] == 'vidA_11_0_0.jpg']
	assert len(r11) == 1 and r11[0][11] == 'bg' and r11[0][6] == 'background' and r11[0][5] == '-1', r11
	assert r11[0][7:11] == ['', '', '', ''], r11
	assert w11['kind'] == 'bg' and not w11['boxes']
	assert audit(wins, man, models, names)['ok'] is True
	ed.undo()

	# T8 孤儿窗：改类拒绝、删除只清窗库侧
	w13 = by['vidA_13_0_0.jpg']
	assert box_orphan(w13, w13['boxes'][0], models) is True
	gt13 = open(w13['gt_path']).read()
	assert ed.relabel(w13, 0, 1) is not None
	assert ed.delete(w13, 0) is None
	assert open(w13['gt_path']).read() == gt13  # GT 未被碰
	assert open(w13['label_path']).read() == ''
	assert audit(wins, man, models, names)['ok'] is True
	ed.undo()

	# T9 对比度拉伸：暗部抬升、饱和点不变、值域合法
	im = cv2.imread(os.path.join(C, 'images/val/vidA_10_0_0.jpg'))
	assert np.array_equal(stretch(im, 'raw'), im)
	g = stretch(im, 'gamma')
	assert g.dtype == np.uint8 and g.shape == im.shape
	assert int(g[0, 0].max()) > int(im[0, 0].max())      # 暗背景被抬亮
	assert int(g[110, 410].max()) == 255                  # 目标仍饱和
	assert int(stretch(im, 'strong')[0, 0].max()) >= int(g[0, 0].max())

	# T10 放大镜区域 clamp
	x0, y0, x1, y1 = magnifier_region({'x1': 0, 'y1': 0, 'x2': 10, 'y2': 10})
	assert (x0, y0) == (0, 0) and x1 - x0 == 256 and y1 - y0 == 256, (x0, y0, x1, y1)
	x0, y0, x1, y1 = magnifier_region({'x1': 630, 'y1': 630, 'x2': 640, 'y2': 640})
	assert (x1, y1) == (640, 640) and x0 == 384, (x0, y0, x1, y1)
	x0, y0, x1, y1 = magnifier_region({'x1': 300, 'y1': 300, 'x2': 340, 'y2': 330})
	assert (x0, y0) == (192, 187), (x0, y0)

	# T15 自适应倍率：小目标区域更小（倍率更高），大目标封顶 320
	r_small = mag_region_for({'x1': 300, 'y1': 300, 'x2': 310, 'y2': 325})
	r_mid = mag_region_for({'x1': 300, 'y1': 300, 'x2': 342, 'y2': 329})
	r_big = mag_region_for({'x1': 100, 'y1': 100, 'x2': 400, 'y2': 400})
	assert r_small[2] - r_small[0] == 150, r_small
	assert r_mid[2] - r_mid[0] == 252, r_mid
	assert r_big[2] - r_big[0] == 320, r_big
	assert 620 / 150 > 620 / 252 > 620 / 320

	# T11 分页与过滤
	assert len(paginate(wins, 2)) == 3 and len(paginate(wins, 15)) == 1
	bg_only, _, _, _ = _load(P, C, only='bg')
	tg_only, _, _, _ = _load(P, C, only='target')
	assert {w['file'] for w in bg_only} == {'vidA_12_320_320.jpg'}, bg_only
	assert len(tg_only) == 4 and all(w['kind'] == 'target' for w in tg_only)
	assert [w['file'] for w in wins] == sorted([w['file'] for w in wins],
		key=lambda f: (f.split('_')[0], int(f.split('_')[1]))), 'order'
	val_only, _, _, _ = _load(P, C, split='val')
	assert {w['split'] for w in val_only} == {'val'}

	# T12 命中测试：框内 / 框外 / 重叠取最小
	boxes = [{'x1': 100, 'y1': 100, 'x2': 200, 'y2': 200},
	         {'x1': 120, 'y1': 120, 'x2': 140, 'y2': 140}]
	assert hit_test(boxes, 130, 130) == 1
	assert hit_test(boxes, 180, 180) == 0
	assert hit_test(boxes, 50, 50) is None
	assert hit_test([], 10, 10) is None

	# T13 audit 能抓出被破坏的账本
	man_bad = [list(r) for r in man]
	man_bad[0][6] = 'bird'
	assert audit(wins, man_bad, models, names)['ok'] is False

	# T14 渲染纯函数出图合法（Tk 与 --smoke 共用同一通路）
	cell = render_cell(im, w10['boxes'], 0, 'gamma', meta='vidA_10', orphans=(False, False))
	assert cell.shape == (640, 640, 3) and cell.dtype == np.uint8
	mag = render_magnifier(im, w10['boxes'], 0, 'gamma', size=620)
	assert mag.shape == (620, 620, 3)
	assert not np.array_equal(render_cell(im, w10['boxes'], None, 'gamma'),
	                          render_cell(im, w10['boxes'], 0, 'gamma'))

	# T16 外部修改闸：标注工具并行写 GT 后拒写，三处文件一字不动
	ed2 = Editor(C, fix, wins, man, models, names)
	gtp = w10['gt_path']
	gt_now = open(gtp).read()
	crop_now = open(w10['label_path']).read()
	man_now = open(ed2.man_path).read()
	with open(gtp, 'a') as f:
		f.write('1 0.900000 0.900000 0.010000 0.010000\n')
	err = ed2.delete(w10, 0)
	assert err and '外部修改' in err, err
	assert open(gtp).read() == gt_now + '1 0.900000 0.900000 0.010000 0.010000\n'
	assert open(w10['label_path']).read() == crop_now
	assert open(ed2.man_path).read() == man_now
	assert ed2.edits == 0 and not ed2.undo_stack
	err = ed2.relabel(w10, 1, 0)
	assert err and '外部修改' in err, err

	# T17 建库后 GT 几何被改 -> 标 stale、拒写、audit 计数；未改的帧不受影响
	P3, C3 = _fixture(tempfile.mkdtemp())
	mp = os.path.join(C3, 'manifest.csv')
	old = time.time() - 86400
	os.utime(mp, (old, old))
	gtp3 = os.path.join(P3, 'annot_motion/labels/train/vidA_11.txt')
	with open(gtp3, 'w') as f:
		f.write('0 0.600000 0.600000 0.040000 0.030000\n')  # 框被挪走
	w3, m3, mod3, warn3 = load_windows(C3, P3, names)
	by3 = {w['file']: w for w in w3}
	assert by3['vidA_11_0_0.jpg']['boxes'][0]['stale'] is True, by3['vidA_11_0_0.jpg']['boxes']
	assert by3['vidA_10_0_0.jpg']['boxes'][0]['stale'] is False  # GT 未比建库新，不查也不误标
	assert any('几何错位' in x for x in warn3), warn3
	ed3 = Editor(C3, tempfile.mkdtemp(), w3, m3, mod3, names)
	e = ed3.delete(by3['vidA_11_0_0.jpg'], 0)
	assert e and '错位' in e, e
	e = ed3.relabel(by3['vidA_11_0_0.jpg'], 0, 1)
	assert e and '错位' in e, e
	assert ed3.edits == 0
	rep3 = audit(w3, m3, mod3, names)
	assert rep3['stale'] == 1 and rep3['ok'] is True, rep3

	# T26 删框后重载：同帧两窗仍指对 GT 行（修前 drone 窗指到 bird 行、幸存框变假孤儿）
	P4, C4 = _fixture(tempfile.mkdtemp())
	w4, m4, mod4, _ = load_windows(C4, P4, names)
	by4 = {w['file']: w for w in w4}
	ed4 = Editor(C4, tempfile.mkdtemp(), w4, m4, mod4, names)
	assert ed4.delete(by4['vidA_10_0_0.jpg'], 0) is None
	wr, mr, modr, _ = load_windows(C4, P4, names)
	byr = {w['file']: w for w in wr}
	surv = byr['vidA_10_0_0.jpg']['boxes']
	assert len(surv) == 1 and surv[0]['name'] == 'bird' and surv[0]['gt_uid'] is not None, surv
	gmr = modr[byr['vidA_10_0_0.jpg']['gt_path']]
	assert gmr['rows'][surv[0]['gt_uid']]['cls'] == 1, '幸存 bird 框指错 GT 行'
	assert not byr['vidA_10_320_0.jpg']['boxes'], '同一 drone 目标应从该窗一并移除'
	assert audit(wr, mr, modr, names)['ok'] is True

	# T27 删首框后幸存框 crop_uid 保持稳定（含死行的 uid，不是活行位置），改类仍写对行
	P5, C5 = _fixture(tempfile.mkdtemp())
	w5, m5, mod5, _ = load_windows(C5, P5, names)
	by5 = {w['file']: w for w in w5}
	ed5 = Editor(C5, tempfile.mkdtemp(), w5, m5, mod5, names)
	w105 = by5['vidA_10_0_0.jpg']
	assert ed5.delete(w105, 0) is None
	assert w105['boxes'][0]['crop_uid'] == 1, w105['boxes']
	crop_before = open(w105['label_path']).read()
	assert ed5.relabel(w105, 0, 0) is None
	assert open(w105['label_path']).read() == '0' + crop_before[1:]
	assert open(w105['gt_path']).read().splitlines()[-1].split()[0] == '0'

	# ---- 补框（第 2 步）----
	W4 = H4 = 1000  # 夹具 4K 层尺寸

	def fresh():
		Pp, Cc = _fixture(tempfile.mkdtemp())
		ww, mm, md, _ = load_windows(Cc, Pp, names)
		return Cc, ww, mm, md, {x['file']: x for x in ww}, Editor(Cc, tempfile.mkdtemp(), ww, mm, md, names)

	# T18 基本补框：GT 追加 + 窗 txt 追加 + manifest kept 行，gt_idx 正确
	C6, w6, m6, md6, by6, ed6 = fresh()
	w11 = by6['vidA_11_0_0.jpg']
	gt0, crop0, man0 = (open(w11['gt_path']).read(), open(w11['label_path']).read(),
	                     open(ed6.man_path).read())
	assert ed6.add(w11, 1, (500, 500, 540, 530), W4, H4) is None
	assert ed6.last_add['gt_idx'] == 1 and ed6.last_add['windows'] == ['vidA_11_0_0.jpg']
	assert len(open(w11['gt_path']).read().splitlines()) == 2
	assert open(w11['gt_path']).read().startswith(gt0)
	assert len(open(w11['label_path']).read().splitlines()) == 2
	assert len(w11['boxes']) == 2 and w11['boxes'][1]['name'] == 'bird'
	assert sum(1 for r in m6 if r[11] == 'kept') == 6
	assert audit(w6, m6, md6, names)['ok'] is True

	# T22 多窗撤销逐字节还原
	assert ed6.undo() is True
	assert open(w11['gt_path']).read() == gt0
	assert open(w11['label_path']).read() == crop0
	assert open(ed6.man_path).read() == man0
	assert len(w11['boxes']) == 1

	# T19 多窗同步：同帧两窗都 >=80% 容纳 -> 都补；只有一窗容纳 -> 只补那扇
	C7, w7, m7, md7, by7, ed7 = fresh()
	wA, wB = by7['vidA_10_0_0.jpg'], by7['vidA_10_320_0.jpg']
	assert ed7.add(wA, 1, (400, 300, 440, 330), W4, H4) is None
	assert set(ed7.last_add['windows']) == {'vidA_10_0_0.jpg', 'vidA_10_320_0.jpg'}
	assert len(wA['boxes']) == 3 and len(wB['boxes']) == 2
	assert audit(w7, m7, md7, names)['ok'] is True
	ed7.undo()
	assert ed7.add(wA, 1, (620, 300, 700, 330), W4, H4) is None
	assert ed7.last_add['windows'] == ['vidA_10_320_0.jpg'], ed7.last_add
	assert len(wA['boxes']) == 2 and len(wB['boxes']) == 2

	# T20 重复拒绝：与现有 GT containment IoU >= 0.5 -> 三处一字不动
	C8, w8, m8, md8, by8, ed8 = fresh()
	wA8 = by8['vidA_10_0_0.jpg']
	snap = (open(wA8['gt_path']).read(), open(wA8['label_path']).read(), open(ed8.man_path).read())
	err = ed8.add(wA8, 0, (405, 105, 435, 125), W4, H4)
	assert err and '重复' in err, err
	assert (open(wA8['gt_path']).read(), open(wA8['label_path']).read(), open(ed8.man_path).read()) == snap
	assert ed8.edits == 0 and not ed8.undo_stack

	# T21 太小拒绝 / 越界缩水拒绝
	err = ed8.add(wA8, 0, (500, 500, 502, 530), W4, H4)
	assert err and '太小' in err, err
	err = ed8.add(wA8, 0, (990, 500, 1100, 530), W4, H4)
	assert err and '画面外' in err, err
	assert ed8.edits == 0

	# T23 外部修改闸对 add 同样生效
	with open(wA8['gt_path'], 'a') as f:
		f.write('1 0.900000 0.900000 0.010000 0.010000\n')
	err = ed8.add(wA8, 1, (500, 500, 540, 530), W4, H4)
	assert err and '外部修改' in err, err
	assert ed8.edits == 0

	# T24 零窗命中：只写 GT，不算失败，提示需重建
	C9, w9, m9, md9, by9, ed9 = fresh()
	w119 = by9['vidA_11_0_0.jpg']
	assert ed9.add(w119, 1, (800, 800, 840, 830), W4, H4) is None
	assert ed9.last_add['windows'] == []
	assert len(open(w119['gt_path']).read().splitlines()) == 2
	assert len(w119['boxes']) == 1                      # 窗内没画
	assert sum(1 for r in m9 if r[11] == 'kept') == 5    # manifest 未增
	assert audit(w9, m9, md9, names)['ok'] is True

	# T25 过滤只在显示层：Editor 拿全量窗，bg 视图下补框仍同步同帧目标窗
	C10, w10f, m10, md10, by10, ed10 = fresh()
	view = filter_windows(w10f, only='bg')
	assert all(x['kind'] == 'bg' for x in view)
	assert len(ed10.windows) == len(w10f)
	wA10 = by10['vidA_10_0_0.jpg']
	assert ed10.add(wA10, 1, (400, 300, 440, 330), W4, H4) is None
	assert set(ed10.last_add['windows']) == {'vidA_10_0_0.jpg', 'vidA_10_320_0.jpg'}

	# T28/T30 链接：GT 已有该框但本窗没标（建库共窗聚类分到别窗）-> 补进本窗，不新建 GT
	C12, w12, m12, md12, by12, _ = fresh()
	wA12, wB12 = by12['vidA_10_0_0.jpg'], by12['vidA_10_320_0.jpg']
	gtp12 = wA12['gt_path']
	with open(gtp12, 'a') as f:
		f.write('1 0.520000 0.415000 0.040000 0.030000\n')   # 4K(500,400)-(540,430) 两窗都装得下
		f.write('1 0.660000 0.315000 0.080000 0.030000\n')   # 4K(620,300)-(700,330) 只有 B 窗 >=80%
	with open(wA12['label_path'], 'a') as f:
		f.write('1 0.812500 0.648438 0.062500 0.046875\n')
	with open(wB12['label_path'], 'a') as f:
		f.write('1 0.468750 0.492188 0.125000 0.046875\n')
	with open(os.path.join(C12, 'manifest.csv'), 'a', newline='') as f:
		cw = csv.writer(f)
		cw.writerow(['vidA', '10', 'val', '0', '0', '2', 'bird', '500.0', '400.0', '540.0', '430.0',
		             'kept', 'vidA_10_0_0.jpg'])
		cw.writerow(['vidA', '10', 'val', '320', '0', '3', 'bird', '300.0', '300.0', '380.0', '330.0',
		             'kept', 'vidA_10_320_0.jpg'])
	w12r, m12r, md12r, _ = load_windows(C12, os.path.dirname(C12), names)
	by12r = {w['file']: w for w in w12r}
	wA12r, wB12r = by12r['vidA_10_0_0.jpg'], by12r['vidA_10_320_0.jpg']
	assert len(wA12r['boxes']) == 3 and len(wB12r['boxes']) == 2
	ed12 = Editor(C12, tempfile.mkdtemp(), w12r, m12r, md12r, names)
	gt12 = open(gtp12).read()
	# 在 B 窗画那个"本窗没显示但 GT 已有"的框 -> 链接，GT 一字不动
	assert ed12.add(wB12r, 1, (500, 400, 540, 430), W4, H4) is None
	assert ed12.last_add['mode'] == 'link', ed12.last_add
	assert ed12.last_add['windows'] == ['vidA_10_320_0.jpg']
	assert open(gtp12).read() == gt12, '链接不该新建 GT 行'
	assert len(wB12r['boxes']) == 3 and len(wA12r['boxes']) == 3
	assert audit(w12r, m12r, md12r, names)['ok'] is True
	ed12.undo()
	assert len(wB12r['boxes']) == 2 and open(gtp12).read() == gt12
	# T29 本窗已显示该框 -> 仍判重复
	err = ed12.add(wA12r, 1, (505, 405, 535, 425), W4, H4)
	assert err and '本窗已显示' in err, err
	# T30 该 GT 框在本窗内不足 80% -> 拒绝（贴边不补）
	err = ed12.add(wA12r, 1, (620, 300, 700, 330), W4, H4)
	assert err and '不足' in err, err
	assert ed12.edits == 0

	# ---- 人工复核一轮后对账抓出的三处缺陷 ----

	# T31 改类必须同步同帧所有引用该 GT 行的窗（修前只改操作窗，别窗留旧类）
	C13, w13, m13, md13, by13, ed13 = fresh()
	wA13, wB13 = by13['vidA_10_0_0.jpg'], by13['vidA_10_320_0.jpg']
	before13 = (open(wA13['gt_path']).read(), open(wA13['label_path']).read(),
	            open(wB13['label_path']).read(), open(ed13.man_path).read())
	assert ed13.relabel(wA13, 0, 1) is None
	assert open(wB13['label_path']).read() == '1' + before13[2][1:], '别窗窗 txt 未同步'
	assert wB13['boxes'][0]['name'] == 'bird'
	assert [r[6] for r in m13 if r[12] == wB13['file']] == ['bird']
	assert audit(w13, m13, md13, names)['ok'] is True
	w13r, m13r, md13r, _ = load_windows(C13, os.path.dirname(C13), names)
	assert audit(w13r, m13r, md13r, names)['ok'] is True, '重载后仍须一致'
	assert ed13.undo() is True
	assert (open(wA13['gt_path']).read(), open(wA13['label_path']).read(),
	        open(wB13['label_path']).read(), open(ed13.man_path).read()) == before13

	# T32 往背景空窗补框：该窗 bg 行必须消失（留着等于仍把这窗当负样本）
	C14, w14, m14, md14, by14, ed14 = fresh()
	wbg14 = by14['vidA_12_320_320.jpg']
	assert wbg14['kind'] == 'bg'
	assert ed14.add(wbg14, 1, (500, 500, 540, 530), W4, H4) is None
	assert [r[11] for r in m14 if r[12] == wbg14['file']] == ['kept']
	assert wbg14['kind'] == 'target'
	assert audit(w14, m14, md14, names)['ok'] is True
	assert ed14.undo() is True
	assert [r[11] for r in m14 if r[12] == wbg14['file']] == ['bg']

	# T33 链接进背景空窗：同样清掉 bg 行，且不新建 GT 行
	C15, w15, m15, md15, by15, _ = fresh()
	wt15 = by15['vidA_11_0_0.jpg']
	with open(wt15['gt_path'], 'a') as f:
		f.write('1 0.420000 0.415000 0.040000 0.030000\n')   # 4K(400,400)-(440,430)
	open(os.path.join(C15, 'labels/train/vidA_11_320_320.txt'), 'w').close()
	with open(os.path.join(C15, 'manifest.csv'), 'a', newline='') as f:
		csv.writer(f).writerow(['vidA', '11', 'train', '320', '320', '-1', 'background',
		                        '', '', '', '', 'bg', 'vidA_11_320_320.jpg'])
	w15r, m15r, md15r, _ = load_windows(C15, os.path.dirname(C15), names)
	by15r = {w['file']: w for w in w15r}
	ed15 = Editor(C15, tempfile.mkdtemp(), w15r, m15r, md15r, names)
	wbg15 = by15r['vidA_11_320_320.jpg']
	gt15 = open(wt15['gt_path']).read()
	assert wbg15['kind'] == 'bg'
	assert ed15.add(wbg15, 1, (400, 400, 440, 430), W4, H4) is None
	assert ed15.last_add['mode'] == 'link', ed15.last_add
	assert open(wt15['gt_path']).read() == gt15
	assert [r[11] for r in m15r if r[12] == wbg15['file']] == ['kept']
	assert audit(w15r, m15r, md15r, names)['ok'] is True

	# T34 repair：类不符以 GT 为准修派生侧 + 清 bg/kept 共存；默认只报方案，GT 一字不动
	C16, w16, m16, md16, by16, _ = fresh()
	wA16, wB16 = by16['vidA_10_0_0.jpg'], by16['vidA_10_320_0.jpg']
	gt16 = open(wA16['gt_path']).read()
	_write_raw(wB16['label_path'], '1' + _read_raw(wB16['label_path'])[1:])
	for r in m16:
		if r[12] == wB16['file']:
			r[6] = 'bird'
	m16.append(['vidA', '10', 'val', '0', '0', '-1', 'background', '', '', '', '', 'bg', wA16['file']])
	with open(os.path.join(C16, 'manifest.csv'), 'w', newline='') as f:
		cw = csv.writer(f)
		cw.writerow(MAN_HEADER)
		cw.writerows(m16)
	w16r, m16r, md16r, _ = load_windows(C16, os.path.dirname(C16), names)
	rep16 = audit(w16r, m16r, md16r, names)
	assert rep16['ok'] is False
	assert any('GT cls' in p for p in rep16['problems']), rep16
	assert any('共存' in p for p in rep16['problems']), rep16
	ed16 = Editor(C16, tempfile.mkdtemp(), w16r, m16r, md16r, names)
	before16 = (_read_raw(wB16['label_path']), _read_raw(ed16.man_path))
	plan16 = ed16.repair()
	assert len(plan16['cls']) == 1 and len(plan16['bg_drop']) == 1, plan16
	assert 'applied' not in plan16 and ed16.edits == 0
	assert (_read_raw(wB16['label_path']), _read_raw(ed16.man_path)) == before16
	assert ed16.repair(apply=True).get('applied') is True
	assert open(wA16['gt_path']).read() == gt16, 'repair 不该动 GT'
	assert audit(w16r, m16r, md16r, names)['ok'] is True
	assert ed16.undo() is True
	assert (_read_raw(wB16['label_path']), _read_raw(ed16.man_path)) == before16

	# T35 备份写一次即定：重启进程后二次改动不得覆盖"首改前原文"
	P17, C17 = _fixture(tempfile.mkdtemp())
	w17, m17, md17, _ = load_windows(C17, P17, names)
	by17 = {w['file']: w for w in w17}
	fix17 = tempfile.mkdtemp()
	ed17 = Editor(C17, fix17, w17, m17, md17, names)
	w17a = by17['vidA_11_0_0.jpg']
	orig17 = _read_raw(w17a['gt_path'])
	assert ed17.relabel(w17a, 0, 1) is None
	ed17b = Editor(C17, fix17, w17, m17, md17, names)      # 模拟重启：backed 集合清空
	assert ed17b.relabel(w17a, 0, 0) is None
	assert _read_raw(os.path.join(fix17, 'files', 'gt_train_vidA_11.txt')) == orig17, '备份被二次改动覆盖'

	# T36 GT->窗库覆盖守卫：有目标却无窗的帧必须报出来；空标帧无窗属正常，不算缺口。
	# 三恒等式全是窗库->GT 方向，查不出这类缺口（新标注既不显示、audit 也照报 ok）。
	P18, C18 = _fixture(tempfile.mkdtemp())
	w18, m18, md18, _ = load_windows(C18, P18, names)
	g18 = gt_index(P18)
	assert uncovered_gt(g18, m18, len(names)) == [], 'fixture 初始不应有缺口'
	with open(os.path.join(P18, 'annot_motion', 'labels', 'train', 'vidA_90.txt'), 'w') as f:
		f.write('0 0.500000 0.500000 0.040000 0.030000\n')   # 建库后新增，有目标
	with open(os.path.join(P18, 'annot_motion', 'labels', 'train', 'vidA_91.txt'), 'w') as f:
		f.write('')                                          # 建库后新增，空标帧
	g18 = gt_index(P18)
	assert uncovered_gt(g18, m18, len(names)) == [('vidA_90', 1)], uncovered_gt(g18, m18, len(names))

	# T37 audit 带 gt_idx 时报缺口计数，但不改 ok——库落后于 GT 是合法状态（同 orphan）
	rep18 = audit(w18, m18, md18, names, gt_idx=g18)
	assert rep18['uncovered_frames'] == 1 and rep18['uncovered_rows'] == 1, rep18
	assert rep18['ok'] is True, rep18
	assert audit(w18, m18, md18, names)['uncovered_frames'] is None, \
		'不传 gt_idx 时未测量，须显式 None，不能用 0 冒充"无缺口"'

	_selftest_multiwin_caliber(names)
	print("ok")
	return 0


def _selftest_multiwin_caliber(names):
	"""T38/T39 多窗标注：一个 GT 框标进所有装得下的窗。
	建库侧曾按中心距只给宿主窗，邻窗里的真目标未标注 ⇒ 那扇窗在教模型"这里是背景"，
	复核器补的框也在下次重建后从该窗消失（必现于 bird_0105_291）。"""
	import tempfile
	import build_detect_crops as bdc

	# T38 audit 报去重对账：kept 总行数可 > GT 行数，去重后才是"标了多少个 GT 框"
	P, C = _fixture(tempfile.mkdtemp())
	wins, man, models, _ = _load(P, C)
	rep = audit(wins, man, models, names)
	assert rep['ok'] is True, rep
	assert rep['kept'] == 5 and rep['kept_unique'] == 4, rep   # vidA_10 的 drone 落两窗
	assert rep['multi_refs'] == rep['kept'] - rep['kept_unique'] == 1, rep

	# T39 口径一致性守卫：同一帧同一组框，建库 windows_for_frame 与复核器 _targets_for
	# 必须产出同一组 (窗原点, gt_idx)。两者规则曾不一致，每次重建都抹平复核器的多窗写回。
	W = H = 2000
	gts = [
		{'cls': 1, 'cls_name': 'bird',  'x1': 960, 'y1': 880, 'x2': 1040, 'y2': 920},
		{'cls': 1, 'cls_name': 'bird',  'x1': 790, 'y1': 1130, 'x2': 870, 'y2': 1170},
		{'cls': 0, 'cls_name': 'drone', 'x1': 760, 'y1': 1160, 'x2': 840, 'y2': 1200},
	]
	bwins, _d, _st = bdc.windows_for_frame(gts, [], W, H, win=640, merge_dist=320.0,
	                                       edge_cut=0.2, bg_factor=1.0)
	bpairs = {((w['x0'], w['y0']), k['gt_idx']) for w in bwins for k in w['gts']}
	stub = type('S', (), {})()
	stub.windows = [{'base': 'f', 'x0': w['x0'], 'y0': w['y0'], 'boxes': []} for w in bwins]
	rpairs = set()
	for gi, g in enumerate(gts):
		box = (g['x1'], g['y1'], g['x2'], g['y2'])
		for w, _wb in Editor._targets_for(stub, 'f', box, 0.2):
			rpairs.add(((w['x0'], w['y0']), gi))
	assert bpairs == rpairs, f'建库 {sorted(bpairs)} != 复核器 {sorted(rpairs)}'
	assert len(bpairs) == 6, bpairs   # 3 框 × 2 窗，全 100% 覆盖


# ---------------- Tk UI ----------------

PANEL_W = 560
HELP = ('鼠标移到框上=选中（移开保持）  右键=直接删框（同 Annotate）\n'
        '左键拖拽=补框（类别见侧栏）  单击=选中\n'
        'd/Delete 删框   1 drone   2 bird   u 撤回\n'
        '无选中时 1/2 = 切换待画类别\n'
        'Space/→/PgDn 下一页   ←/PgUp 上一页\n'
        'Home/End 首末页   c 对比度三档   r 重新加载   q/Esc 退出\n'
        '无操作=默认正确；改动立即双写 GT+窗库+manifest\n'
        '标注工具并行写 GT 时会拒写，按 r 重载后再改')


def _placeholder(cell, text):
	im = np.zeros((cell, cell, 3), np.uint8)
	im[:] = (20, 20, 40)
	cv2.putText(im, 'IMAGE MISSING', (10, cell // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (80, 80, 255), 2)
	cv2.putText(im, text[:44], (10, cell // 2 + 28), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (160, 160, 160), 1)
	return im


def _panel_text(win, box, orphan, ed, page_i, n_pages, wins, mode):
	"""侧栏文本：Tk 与 --smoke 共用，故只用 ASCII（cv2.putText 不渲染中文）。"""
	if win is None:
		return '(no window)'
	lines = [f'frame {win["base"]}   split {win["split"]}',
	         f'win origin ({win["x0"]},{win["y0"]})  640x640',
	         f'GT {win["gt_split"] or "?"}/{win["base"]}.txt']
	if box is None:
		lines += ['sel: none (hover a box)',
		          f'boxes {len(win["boxes"])}' if win['boxes'] else 'background window (bg)']
	else:
		w = box['x2'] - box['x1']
		h = box['y2'] - box['y1']
		lines += [f'sel {box["name"]}  gt_idx={box["gt_idx"]}',
		          f'win ({box["x1"]:.0f},{box["y1"]:.0f})-({box["x2"]:.0f},{box["y2"]:.0f})  {w:.0f}x{h:.0f}px',
		          f'4K  ({box["x1"] + win["x0"]:.0f},{box["y1"] + win["y0"]:.0f})-'
		          f'({box["x2"] + win["x0"]:.0f},{box["y2"] + win["y0"]:.0f})']
		if orphan:
			lines += ['!! ORPHAN: GT row gone (relabel refused, delete cleans crop only)']
		if box.get('stale'):
			lines += ['!! STALE: GT moved after build -> rebuild before editing']
	lines += [f'contrast {mode}   page {page_i + 1}/{n_pages}   edits {ed.edits}',
	          f'windows {len(wins)}   undo stack {len(ed.undo_stack)}']
	return '\n'.join(lines)


def _load_state(args, cfg):
	crops = os.path.join(cfg['project_dir'], 'detect_crops_640')
	wins_all, man, models, warns = load_windows(crops, cfg['project_dir'], cfg['motion_classes'])
	wins = filter_windows(wins_all, args.only, args.split, args.video)
	fix = os.path.join(cfg['project_dir'], 'gt_fixlog', time.strftime('%Y-%m-%d'))
	ed = Editor(crops, fix, wins_all, man, models, cfg['motion_classes'])
	return crops, wins, man, models, warns, fix, ed


def smoke(args, cfg, out):
	"""与 Tk 共用 render_cell/render_magnifier，无窗口出图，供判读性目检。"""
	crops, wins, man, models, warns, fix, ed = _load_state(args, cfg)
	if not wins:
		print('队列为空')
		return 1
	CELL, COLS, ROWS = args.cell, args.cols, args.rows
	rev = va.reverse_aliases(cfg.get('video_aliases') or {})
	pages = paginate(wins, COLS * ROWS)
	pi = max(0, min(args.page, len(pages) - 1))
	page = pages[pi]
	imgs = [cv2.imread(w['img_path']) for w in page]
	sel_cell = next((i for i, w in enumerate(page) if w['boxes']), 0 if page else None)
	grid = np.zeros((ROWS * CELL, COLS * CELL, 3), np.uint8)
	for i, w in enumerate(page):
		sel = 0 if i == sel_cell else None
		orph = tuple(box_orphan(w, b, models) for b in w['boxes'])
		meta = _cell_meta(w, rev)
		c = (_placeholder(CELL, w['file']) if imgs[i] is None else
		     render_cell(imgs[i], w['boxes'], sel, args.contrast, meta=meta, cell=CELL,
		                 hovered=(i == sel_cell), orphans=orph))
		r, col = divmod(i, COLS)
		grid[r * CELL:(r + 1) * CELL, col * CELL:(col + 1) * CELL] = c
	panel = np.zeros((ROWS * CELL, PANEL_W, 3), np.uint8)
	panel[:] = (24, 24, 24)
	if sel_cell is not None:
		w = page[sel_cell]
		bi = 0 if w['boxes'] else None
		mag = (render_magnifier(imgs[sel_cell], w['boxes'], bi, args.contrast, size=PANEL_W)
		       if imgs[sel_cell] is not None else _placeholder(PANEL_W, w['file']))
		panel[:PANEL_W, :PANEL_W] = mag
		box = w['boxes'][bi] if bi is not None else None
		txt = _panel_text(w, box, box_orphan(w, box, models) if box else False,
		                  ed, pi, len(pages), wins, args.contrast)
	else:
		txt = _panel_text(None, None, False, ed, pi, len(pages), wins, args.contrast)
	for k, ln in enumerate(txt.split('\n')):
		cv2.putText(panel, ln, (8, PANEL_W + 26 + k * 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (230, 230, 230), 1, cv2.LINE_AA)
	y = PANEL_W + 26 + len(txt.split('\n')) * 22 + 16
	for label in ('[d] DELETE', '[1] drone', '[2] bird', '[u] UNDO'):
		cv2.rectangle(panel, (8, y), (PANEL_W - 8, y + 34), (70, 70, 70), -1)
		cv2.putText(panel, label, (16, y + 23), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 220, 255), 1, cv2.LINE_AA)
		y += 42
	for k, ln in enumerate(HELP.split('\n')):
		cv2.putText(panel, ln, (8, y + 16 + k * 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (150, 150, 150), 1, cv2.LINE_AA)
	sheet = np.hstack([grid, panel])
	cv2.imwrite(out, sheet)
	rep = audit(wins, man, models, cfg['motion_classes'], gt_idx=gt_index(cfg['project_dir']))
	print(f'页 {pi + 1}/{len(pages)}  窗 {len(wins)}  图 {sheet.shape[1]}x{sheet.shape[0]}  -> {out}')
	print(f'audit ok={rep["ok"]} kept={rep["kept"]} (去重 {rep["kept_unique"]} + 多窗引用 {rep["multi_refs"]}) '
	      f'crop_lines={rep["crop_lines"]} orphans={rep["orphans"]}')
	for w in warns[:10]:
		print('WARN', w)
	return 0


def gui(args, cfg, drive=None):
	import tkinter as tk
	from PIL import Image, ImageTk

	crops, wins, man, models, warns, fix, ed = _load_state(args, cfg)
	if not wins:
		print('队列为空：检查 --only/--split/--video 过滤')
		return 1
	for w in warns[:20]:
		print('WARN', w)
	rep = audit(wins, man, models, cfg['motion_classes'], gt_idx=gt_index(cfg['project_dir']))
	print(f'窗 {len(wins)} 扇  audit ok={rep["ok"]} kept={rep["kept"]} '
	      f'(去重 {rep["kept_unique"]} + 多窗引用 {rep["multi_refs"]}) orphans={rep["orphans"]}')
	uw = _uncovered_warn(rep)
	if uw:
		print('WARN', uw)
	for p in rep['problems'][:10]:
		print('AUDIT', p)

	root = tk.Tk()
	root.title('窗库快速复核 — 悬停改框，双写 GT')
	rev = va.reverse_aliases(cfg.get('video_aliases') or {})
	CELL = args.cell
	COLS, ROWS = args.cols, args.rows
	CELL = max(160, min(CELL, (root.winfo_screenwidth() - PANEL_W - 80) // COLS,
	                  (root.winfo_screenheight() - 96) // ROWS))
	pages = paginate(wins, COLS * ROWS)
	prog_path = os.path.join(fix, 'progress.json')
	start = max(0, min(args.page, len(pages) - 1))
	if not args.page and not args.no_resume and os.path.exists(prog_path):
		try:
			st = json.load(open(prog_path))
			if (st.get('only'), st.get('split'), st.get('video')) == (args.only, args.split, args.video):
				start = max(0, min(st.get('page', 0), len(pages) - 1))
		except Exception:
			pass

	app = {'page': start, 'mode': args.contrast, 'sel': None, 'hover': None,
	       'draw_cls': 0, 'drag': None}
	state = {'imgs': [], 'cache': {}, 'photos': [], 'items': [], 'dims': {}, 'cross': []}

	header = tk.Label(root, anchor='w', font=('Monospace', 12), bg='#181818', fg='#e0e0e0',
	                  text=f'  {len(wins)} 扇窗 / {len(pages)} 页 / 每页 {COLS * ROWS} 格 {CELL}px'
	                       f'   绿=drone 橙=bird 灰=孤儿 黄=选中   改动写回 annot_motion + 窗库 + manifest')
	header.pack(fill='x')
	body = tk.Frame(root, bg='#101010')
	body.pack()
	canvas = tk.Canvas(body, width=COLS * CELL, height=ROWS * CELL, bg='#101010', highlightthickness=0)
	canvas.pack(side='left')
	panel = tk.Frame(body, width=PANEL_W, bg='#181818')
	panel.pack(side='left', fill='y')
	panel.pack_propagate(False)
	mag_lbl = tk.Label(panel, bg='#181818')
	mag_lbl.pack()
	info_lbl = tk.Label(panel, bg='#181818', fg='#e8e8e8', font=('Monospace', 11), justify='left', anchor='w')
	info_lbl.pack(fill='x', padx=8, pady=6)
	draw_lbl = tk.Label(panel, bg='#181818', fg='#80e0ff', font=('Monospace', 11), justify='left', anchor='w')
	draw_lbl.pack(fill='x', padx=8)
	btns = tk.Frame(panel, bg='#181818')
	btns.pack(fill='x', padx=8)
	status = tk.Label(root, anchor='w', font=('Monospace', 11), bg='#181818', fg='#ffd080')
	status.pack(fill='x')

	def say(msg):
		status.config(text='  ' + msg)

	def save_progress():
		os.makedirs(fix, exist_ok=True)
		with open(prog_path, 'w') as f:
			json.dump({'page': app['page'], 'edits': ed.edits, 'only': args.only,
			           'split': args.split, 'video': args.video, 'ts': time.strftime('%F %T')}, f)

	def stretched(i, mode):
		key = (i, mode)
		if key not in state['cache']:
			state['cache'][key] = stretch(state['imgs'][i], mode)
		return state['cache'][key]

	def cell_img(i):
		w = page[i]
		if state['imgs'][i] is None:
			return _placeholder(CELL, w['file'])
		sel = app['sel'][1] if app['sel'] and app['sel'][0] == i else None
		orph = tuple(box_orphan(w, b, models) for b in w['boxes'])
		d = app['drag']
		preview = (d['x0'], d['y0'], d['x1'], d['y1']) if d and d['cell'] == i else None
		return render_cell(state['imgs'][i], w['boxes'], sel, app['mode'],
		                   meta=_cell_meta(w, rev), cell=CELL,
		                   hovered=(app['hover'] == i), orphans=orph,
		                   base=stretched(i, app['mode']), preview=preview)

	def frame_dims(base):
		if base not in state['dims']:
			from PIL import Image
			state['dims'][base] = None
			for sp in ('train', 'val'):
				p = os.path.join(cfg['project_dir'], 'annot_motion', 'images', sp, base + '.jpg')
				if os.path.exists(p):
					with Image.open(p) as im:
						state['dims'][base] = im.size
					break
		return state['dims'][base]

	def refresh_draw_lbl():
		n = cfg['motion_classes'][app['draw_cls']]
		draw_lbl.config(text=f'待画类别: {n}（无选中框时按 1/2 切换）\n左键拖拽=补框  单击=选中已有框')

	def put_cell(i):
		ph = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(cell_img(i), cv2.COLOR_BGR2RGB)))
		state['photos'][i] = ph
		canvas.itemconfig(state['items'][i], image=ph)

	def refresh_panel():
		sel = app['sel']
		if sel:
			ci, bi = sel
			w = page[ci]
			box = w['boxes'][bi] if bi < len(w['boxes']) else None
			img = state['imgs'][ci]
			mag = (render_magnifier(img, w['boxes'], bi if box else None, app['mode'], size=PANEL_W)
			       if img is not None else _placeholder(PANEL_W, w['file']))
			orphan = box_orphan(w, box, models) if box else False
		elif app['hover'] is not None:
			ci = app['hover']
			w = page[ci]
			box, orphan = None, False
			img = state['imgs'][ci]
			mag = (cv2.resize(stretched(ci, app['mode']), (PANEL_W, PANEL_W), interpolation=cv2.INTER_NEAREST)
			       if img is not None else _placeholder(PANEL_W, w['file']))
		else:
			w, box, orphan = None, None, False
			mag = np.zeros((PANEL_W, PANEL_W, 3), np.uint8)
		ph = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(mag, cv2.COLOR_BGR2RGB)))
		mag_lbl.config(image=ph)
		mag_lbl._ph = ph
		info_lbl.config(text=_panel_text(w, box, orphan, ed, app['page'], len(pages), wins, app['mode']))

	def load_page(p):
		nonlocal page
		app['page'] = max(0, min(p, len(pages) - 1))
		page = pages[app['page']]
		state['imgs'] = [cv2.imread(w['img_path']) for w in page]
		state['cache'] = {}
		state['photos'] = [None] * len(page)
		app['sel'] = app['hover'] = None
		canvas.delete('all')
		state['items'] = []
		for i in range(len(page)):
			r, c = divmod(i, COLS)
			ph = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(cell_img(i), cv2.COLOR_BGR2RGB)))
			state['photos'][i] = ph
			state['items'].append(canvas.create_image(c * CELL, r * CELL, anchor='nw', image=ph))
		# 画框辅助线：canvas 叠加层，跟随光标只更新坐标，不重渲染图像
		state['cross'] = [canvas.create_line(0, 0, 0, 0, fill='white', width=1, state='hidden'),
		                  canvas.create_line(0, 0, 0, 0, fill='white', width=1, state='hidden')]
		refresh_panel()
		lo = app['page'] * COLS * ROWS + 1
		hi = lo + len(page) - 1
		say(f'页 {app["page"] + 1}/{len(pages)}  窗 {lo}-{hi}/{len(wins)}  改动 {ed.edits} 笔  账本 {ed.ledger}')
		save_progress()

	def refresh(cells):
		for i in sorted({c for c in cells if c is not None}):
			if 0 <= i < len(page):
				put_cell(i)
		refresh_panel()

	def update_cross(x, y):
		ci = cell_at(x, y)
		if ci is None or not state['cross']:
			for it in state['cross']:
				canvas.itemconfig(it, state='hidden')
			return
		c, r = ci % COLS, ci // COLS
		v, h = state['cross']
		canvas.coords(v, x, r * CELL, x, (r + 1) * CELL)
		canvas.coords(h, c * CELL, y, (c + 1) * CELL, y)
		canvas.itemconfig(v, state='normal')
		canvas.itemconfig(h, state='normal')

	def on_motion(e):
		update_cross(e.x, e.y)
		c, r = e.x // CELL, e.y // CELL
		if not (0 <= c < COLS and 0 <= r < ROWS):
			return
		ci = r * COLS + c
		if ci >= len(page):
			return
		k = 640.0 / CELL
		bi = hit_test(page[ci]['boxes'], (e.x % CELL) * k, (e.y % CELL) * k)
		old_sel, old_hover = app['sel'], app['hover']
		app['hover'] = ci
		if bi is not None:
			app['sel'] = (ci, bi)
		touched = {ci, old_hover}
		if old_sel:
			touched.add(old_sel[0])
		if app['sel']:
			touched.add(app['sel'][0])
		if app['sel'] != old_sel or app['hover'] != old_hover:
			refresh(touched)

	def do_delete(_e=None):
		if not app['sel']:
			return say('先把鼠标移到目标框上再按 d')
		ci, bi = app['sel']
		w = page[ci]
		name = w['boxes'][bi]['name']
		err = ed.delete(w, bi)
		if err:
			return say('拒绝：' + err)
		app['sel'] = None
		refresh(range(len(page)))
		say(f'已删除 {w["file"]} 的 {name} 框 → GT + 所有引用窗 + manifest 已写（u 撤回）')

	def do_relabel(cls):
		if not app['sel']:
			app['draw_cls'] = cls
			refresh_draw_lbl()
			return say(f'待画类别设为 {cfg["motion_classes"][cls]}（左键拖拽补框）')
		ci, bi = app['sel']
		w = page[ci]
		err = ed.relabel(w, bi, cls)
		if err:
			return say('拒绝：' + err)
		refresh([ci])
		say(f'已改类 {w["file"]} → {cfg["motion_classes"][cls]}（三处已写，u 撤回）')

	def cell_at(x, y):
		c, r = x // CELL, y // CELL
		if not (0 <= c < COLS and 0 <= r < ROWS):
			return None
		ci = r * COLS + c
		return ci if ci < len(page) else None

	def on_press(e):
		on_motion(e)
		ci = cell_at(e.x, e.y)
		if ci is None:
			return
		k = 640.0 / CELL
		lx, ly = (e.x % CELL) * k, (e.y % CELL) * k
		app['drag'] = {'cell': ci, 'x0': lx, 'y0': ly, 'x1': lx, 'y1': ly}

	def on_drag(e):
		d = app['drag']
		if not d:
			return
		update_cross(e.x, e.y)
		ci = cell_at(e.x, e.y)
		if ci != d['cell']:
			return
		k = 640.0 / CELL
		d['x1'], d['y1'] = (e.x % CELL) * k, (e.y % CELL) * k
		put_cell(d['cell'])

	def on_release(e):
		d = app['drag']
		app['drag'] = None
		if not d:
			return
		ci = d['cell']
		w = page[ci]
		if abs(d['x1'] - d['x0']) < 4 and abs(d['y1'] - d['y0']) < 4:
			put_cell(ci)
			return
		dims = frame_dims(w['base'])
		if dims is None:
			put_cell(ci)
			return say(f'找不到 {w["base"]} 的 4K 图，无法定标')
		W, H = dims
		box4k = (min(d['x0'], d['x1']) + w['x0'], min(d['y0'], d['y1']) + w['y0'],
		         max(d['x0'], d['x1']) + w['x0'], max(d['y0'], d['y1']) + w['y0'])
		err = ed.add(w, app['draw_cls'], box4k, W, H)
		if err:
			put_cell(ci)
			return say('拒绝补框：' + err)
		app['sel'] = None
		refresh(range(len(page)))
		nw = len(ed.last_add['windows'])
		if ed.last_add.get('mode') == 'link':
			say(f'该目标 GT 里已有（本窗原先没标）→ 已链接进 {nw} 扇窗，未新建 GT（u 撤回）')
		else:
			tail = '' if nw else '（无窗 >=80% 容纳，只写了 GT，需重建才生成窗）'
			say(f'已补 {cfg["motion_classes"][app["draw_cls"]]} 框 → GT + {nw} 扇窗 + manifest{tail}（u 撤回）')

	def do_undo(_e=None):
		if not ed.undo():
			return say('撤销栈空')
		app['sel'] = None
		refresh(range(len(page)))
		say(f'已撤回上一步（三处文件逐字节还原）  剩余改动 {ed.edits} 笔')

	def cycle_contrast(_e=None):
		app['mode'] = CONTRAST_MODES[(CONTRAST_MODES.index(app['mode']) + 1) % len(CONTRAST_MODES)]
		state['cache'] = {}
		refresh(range(len(page)))
		say(f'对比度档位：{app["mode"]}（gamma 抬暗部 / strong 再按 p99.9 归一 / raw 原图）')

	def on_right_click(e):
		ci = cell_at(e.x, e.y)
		if ci is None:
			return
		k = 640.0 / CELL
		bi = hit_test(page[ci]['boxes'], (e.x % CELL) * k, (e.y % CELL) * k)
		if bi is None:
			return say('右键处没有框（右键=直接删框，同 Annotate）')
		app['sel'] = (ci, bi)
		do_delete()

	def reload_all(_e=None):
		nonlocal wins, man, models, pages
		nw_all, nm, nmod, nwarn = load_windows(crops, cfg['project_dir'], cfg['motion_classes'])
		ed.windows[:] = nw_all
		wins[:] = filter_windows(nw_all, args.only, args.split, args.video)
		man[:] = nm
		models.clear()
		models.update(nmod)
		ed.undo_stack.clear()
		ed.man_stamp = _stamp(ed.man_path)
		pages = paginate(wins, COLS * ROWS)
		for w in nwarn[:10]:
			print('WARN', w)
		load_page(min(app['page'], len(pages) - 1))
		say(f'已重新加载 {len(wins)} 扇窗（外部改动已纳入，撤销栈清空）')

	for i, n in enumerate(cfg['motion_classes'][:9]):
		root.bind_all(str(i + 1), lambda e, i=i: do_relabel(i))
	root.bind_all('d', do_delete)
	root.bind_all('<Delete>', do_delete)
	root.bind_all('u', do_undo)
	root.bind_all('<Control-z>', do_undo)
	root.bind_all('c', cycle_contrast)
	root.bind_all('r', reload_all)
	root.bind_all('<space>', lambda e: load_page(app['page'] + 1))
	root.bind_all('<Right>', lambda e: load_page(app['page'] + 1))
	root.bind_all('<Next>', lambda e: load_page(app['page'] + 1))
	root.bind_all('<Left>', lambda e: load_page(app['page'] - 1))
	root.bind_all('<Prior>', lambda e: load_page(app['page'] - 1))
	root.bind_all('<Home>', lambda e: load_page(0))
	root.bind_all('<End>', lambda e: load_page(len(pages) - 1))
	root.bind_all('q', lambda e: root.destroy())
	root.bind_all('<Escape>', lambda e: root.destroy())
	canvas.bind('<Motion>', on_motion)
	canvas.bind('<ButtonPress-1>', on_press)
	canvas.bind('<B1-Motion>', on_drag)
	canvas.bind('<ButtonRelease-1>', on_release)
	canvas.bind('<Leave>', lambda e: update_cross(-1, -1))
	canvas.bind('<Button-3>', on_right_click)
	for txt, cmd in (('删除框 (d)', do_delete), ('撤回 (u)', do_undo)):
		tk.Button(btns, text=txt, command=cmd, width=12).pack(side='left', padx=2, pady=2)
	for i, n in enumerate(cfg['motion_classes'][:4]):
		tk.Button(btns, text=f'→{n} ({i + 1})', command=lambda i=i: do_relabel(i), width=10).pack(side='left', padx=2)
	tk.Label(panel, text=HELP, bg='#181818', fg='#a0a0a0', font=('Monospace', 10),
	         justify='left').pack(fill='x', padx=8, pady=8)
	tk.Label(panel, text=f'备份 {os.path.join(fix, "files")}\n账本 {ed.ledger}',
	         bg='#181818', fg='#808080', font=('Monospace', 9), justify='left').pack(fill='x', padx=8)

	page = pages[app['page']]
	refresh_draw_lbl()
	load_page(app['page'])
	if drive:
		root.after(400, lambda: drive({'root': root, 'canvas': canvas, 'app': app, 'ed': ed,
		                               'page': lambda: page, 'cell': CELL, 'cols': COLS,
		                               'rows': ROWS, 'models': models, 'state': state}))
	root.mainloop()
	save_progress()
	print(f'复核结束：改动 {ed.edits} 笔，账本 {ed.ledger}，进度 {prog_path}')
	return 0


def _drive_script(h):
	"""用 Tk event_generate 驱动真实回调（悬停→删→撤回→改类→翻页），在临时副本上跑。"""
	root, canvas, app, ed = h['root'], h['canvas'], h['app'], h['ed']
	page, CELL, COLS, models = h['page'](), h['cell'], h['cols'], h['models']
	try:
		ci = next(i for i, w in enumerate(page) if w['boxes'])
		w = page[ci]
		b = w['boxes'][0]
		r, c = divmod(ci, COLS)
		k = CELL / 640.0
		x = int(c * CELL + (b['x1'] + b['x2']) / 2 * k)
		y = int(r * CELL + (b['y1'] + b['y2']) / 2 * k)

		def hover():
			canvas.event_generate('<Motion>', x=x, y=y)
			root.update()

		hover()
		assert app['sel'] == (ci, 0), ('悬停未选中', app['sel'])
		# 画框辅助线：悬停显示一横一竖并过光标；离开画布隐藏
		cross = h['state']['cross']
		assert len(cross) == 2 and all(canvas.itemcget(it, 'state') == 'normal' for it in cross), cross
		vx, hy = canvas.coords(cross[0]), canvas.coords(cross[1])
		assert vx[0] == vx[2] == x and hy[1] == hy[3] == y, ('辅助线未过光标', vx, hy, x, y)
		canvas.event_generate('<Leave>')
		root.update()
		assert all(canvas.itemcget(it, 'state') == 'hidden' for it in cross), '离开画布未隐藏辅助线'
		hover()
		# 右键直接删框（同 Annotate）：光标下的框即删，u 撤回三处逐字节
		gtR = open(w['gt_path']).read() if w['gt_path'] else None
		cropR, manR = open(w['label_path']).read(), open(ed.man_path).read()
		nbR = len(w['boxes'])
		canvas.event_generate('<Button-3>', x=x, y=y)
		root.update()
		assert ed.edits == 1 and len(w['boxes']) == nbR - 1, ('右键未删框', ed.edits, w['boxes'])
		assert open(w['label_path']).read() != cropR, '右键删框未写窗 txt'
		root.event_generate('u')
		root.update()
		assert ed.edits == 0 and len(w['boxes']) == nbR, '右键删框撤回失败'
		assert open(w['label_path']).read() == cropR and open(ed.man_path).read() == manR
		if gtR is not None:
			assert open(w['gt_path']).read() == gtR
		hover()
		gt0 = open(w['gt_path']).read() if w['gt_path'] else None
		crop0 = open(w['label_path']).read()
		man0 = open(ed.man_path).read()
		root.event_generate('d')
		root.update()
		assert ed.edits == 1, ('删除未生效', ed.edits)
		assert open(w['label_path']).read() != crop0, '窗 txt 未变'
		assert open(ed.man_path).read() != man0, 'manifest 未变'
		if gt0 is not None:
			assert open(w['gt_path']).read() != gt0, 'GT 未变'
		root.event_generate('u')
		root.update()
		assert open(w['label_path']).read() == crop0, '撤回后窗 txt 不逐字节'
		assert open(ed.man_path).read() == man0, '撤回后 manifest 不逐字节'
		if gt0 is not None:
			assert open(w['gt_path']).read() == gt0, '撤回后 GT 不逐字节'
		assert ed.edits == 0, ed.edits

		hover()
		root.event_generate('2')
		root.update()
		assert open(w['label_path']).read().split()[0] == '1', '改类未写窗 txt'
		if gt0 is not None:
			assert open(w['gt_path']).read().split()[0] == '1', '改类未写 GT'
		assert ed.edits == 1
		root.event_generate('u')
		root.update()
		assert open(w['label_path']).read() == crop0

		# 补框：无选中时按 2 设待画类别，再真拖拽（ButtonPress/B1-Motion/ButtonRelease）
		app['sel'] = None
		root.event_generate('2')
		root.update()
		assert app['draw_cls'] == 1, app['draw_cls']
		gt1 = open(w['gt_path']).read() if w['gt_path'] else None
		crop1 = open(w['label_path']).read()
		man1 = open(ed.man_path).read()
		nb0 = len(w['boxes'])
		rr, cc = divmod(ci, COLS)
		xa, ya = int(cc * CELL + 10 * k), int(rr * CELL + 10 * k)
		xb, yb = int(cc * CELL + 60 * k), int(rr * CELL + 60 * k)
		canvas.event_generate('<ButtonPress-1>', x=xa, y=ya)
		canvas.event_generate('<B1-Motion>', x=xb, y=yb)
		canvas.event_generate('<ButtonRelease-1>', x=xb, y=yb)
		root.update()
		assert ed.edits == 1, ('补框未生效', ed.edits)
		assert len(w['boxes']) == nb0 + 1, w['boxes']
		assert open(w['label_path']).read() != crop1, '窗 txt 未追加'
		assert open(ed.man_path).read() != man1, 'manifest 未追加'
		if gt1 is not None:
			assert len(open(w['gt_path']).read().splitlines()) == len(gt1.splitlines()) + 1
		root.event_generate('u')
		root.update()
		assert open(w['label_path']).read() == crop1, '补框撤回后窗 txt 不逐字节'
		assert open(ed.man_path).read() == man1, '补框撤回后 manifest 不逐字节'
		if gt1 is not None:
			assert open(w['gt_path']).read() == gt1, '补框撤回后 GT 不逐字节'
		assert len(w['boxes']) == nb0

		p0 = app['page']
		n_pages = len(paginate(ed.windows, COLS * h['rows']))
		root.event_generate('<Next>')
		root.update()
		assert app['page'] == min(p0 + 1, n_pages - 1), (p0, app['page'], n_pages)
		print(f'drive ok  悬停/删除/撤回/改类/拖拽补框/翻页 全通过  页 {p0}->{app["page"]}/{n_pages}  改动 {ed.edits}')
	except Exception:
		import traceback
		traceback.print_exc()
		raise SystemExit(1)
	finally:
		root.destroy()


def main():
	ap = argparse.ArgumentParser()
	ap.add_argument('--ini', default='projects/drone/BehaveAI_settings.ini')
	ap.add_argument('--selftest', action='store_true')
	ap.add_argument('--audit', action='store_true')
	ap.add_argument('--repair', action='store_true', help='对账修复方案（只写派生侧，不动 GT）；配 --apply 才落盘')
	ap.add_argument('--apply', action='store_true')
	ap.add_argument('--smoke', metavar='PNG')
	ap.add_argument('--drive', action='store_true', help='Tk event_generate 驱动真实回调（只在临时副本上用）')
	ap.add_argument('--page', type=int, default=0)
	ap.add_argument('--only', choices=('all', 'target', 'bg'), default='all')
	ap.add_argument('--split', choices=('all', 'train', 'val'), default='all')
	ap.add_argument('--video', default=None)
	ap.add_argument('--cols', type=int, default=5)
	ap.add_argument('--rows', type=int, default=3)
	ap.add_argument('--cell', type=int, default=640)
	ap.add_argument('--contrast', choices=CONTRAST_MODES, default='gamma')
	ap.add_argument('--no-resume', action='store_true')
	args = ap.parse_args()
	if args.selftest:
		return _selftest()

	import crop_dataset as cd
	cfg = cd.load_config(args.ini)
	crops = os.path.join(cfg['project_dir'], 'detect_crops_640')
	if args.audit:
		wins_all, man, models, warns = load_windows(crops, cfg['project_dir'], cfg['motion_classes'])
		wins = filter_windows(wins_all, args.only, args.split, args.video)
		rep = audit(wins, man, models, cfg['motion_classes'], gt_idx=gt_index(cfg['project_dir']))
		for w in warns:
			print('WARN', w)
		uw = _uncovered_warn(rep)
		if uw:
			print('WARN', uw)
		print(json.dumps(rep, ensure_ascii=False, indent=2))
		return 0 if rep['ok'] else 1
	if args.repair:
		crops, wins, man, models, warns, fix, ed = _load_state(args, cfg)
		plan = ed.repair(apply=args.apply)
		print(json.dumps(plan, ensure_ascii=False, indent=2))
		if plan.get('applied'):
			rep = audit(wins, man, models, cfg['motion_classes'], gt_idx=gt_index(cfg['project_dir']))
			print(json.dumps(rep, ensure_ascii=False, indent=2))
			return 0 if rep['ok'] else 1
		return 0
	if args.smoke:
		return smoke(args, cfg, args.smoke)
	return gui(args, cfg, drive=_drive_script if args.drive else None)


if __name__ == '__main__':
	sys.exit(main())