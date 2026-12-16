#!/usr/bin/env python3
"""
Interactive GT suspect reviewer (Tk).

队列来源（自动合并去重）：
  1) projects/drone/detect_crops_640/review/orange_cells.csv  —— 窗内 "?类名" 橙框（4K 反映射）
  2) projects/drone/gt_fixlog/<date>/suspects.csv             —— twin/static/teleport/aspect 嫌疑

每条按键盘操作，改动直接写回 annot_motion 的 4K 层标签（真相源），窗级库不动：
  d      删框（GT 错标）        1  改类 drone      2  改类 bird
  k      保留（规则合理）        a  该标（建库规则要调，记判读不改 GT）
  <-/->  上/下一条              f  切换 局部放大/全帧
  u      撤销上一次删/改类      q  退出

每次删/改：原文件先备份 gt_fixlog/<date>/files/，判读追加 verdicts.tsv。
Usage: python3 qc_review_gui.py [--ini ...] [--selftest]
"""
import argparse
import csv
import os
import sys
import time

W_DEF, H_DEF = 3840, 2160


# ---------------- core (selftest-able, no Tk) ----------------

def parse_label_rows(path):
	rows = []
	for ln, line in enumerate(open(path)):
		q = line.split()
		if len(q) < 5:
			continue
		c = int(float(q[0]))
		xc, yc, bw, bh = map(float, q[1:5])
		rows.append({'ln': ln, 'cls': c,
		             'x1': (xc - bw / 2) * W_DEF, 'y1': (yc - bh / 2) * H_DEF,
		             'x2': (xc + bw / 2) * W_DEF, 'y2': (yc + bh / 2) * H_DEF})
	return rows


def find_row(rows, cls_name, box, names, tol=0.97):
	"""Locate the GT row whose 4K box CONTAINS the suspect box (orange cells are the
	window-clipped intersection, so corner-distance fails; containment cov>=0.97 wins)."""
	want_cls = names.index(cls_name) if cls_name in names else None
	best, best_key = None, None
	for r in rows:
		ix = max(0.0, min(box[2], r['x2']) - max(box[0], r['x1']))
		iy = max(0.0, min(box[3], r['y2']) - max(box[1], r['y1']))
		ab = max(1.0, (box[2] - box[0]) * (box[3] - box[1]))
		cov = ix * iy / ab
		if cov < tol:
			continue
		key = (0 if (want_cls is None or r['cls'] == want_cls) else 1, -cov)
		if best_key is None or key < best_key:
			best, best_key = r, key
	return best


def delete_row(path, row_ln, backup_dir, fixlog_tsv, base):
	original = open(path).read()
	os.makedirs(backup_dir, exist_ok=True)
	bk = os.path.join(backup_dir, os.path.basename(path))
	if not os.path.exists(bk):
		open(bk, 'w').write(original)
	lines = original.splitlines(keepends=True)
	del lines[row_ln]
	open(path, 'w').writelines(lines)
	_log(fixlog_tsv, base, 'delete', f"line {row_ln}")


def relabel_row(path, row_ln, new_cls, backup_dir, fixlog_tsv, base):
	original = open(path).read()
	os.makedirs(backup_dir, exist_ok=True)
	bk = os.path.join(backup_dir, os.path.basename(path))
	if not os.path.exists(bk):
		open(bk, 'w').write(original)
	lines = original.splitlines(keepends=True)
	q = lines[row_ln].split()
	q[0] = str(new_cls)
	lines[row_ln] = ' '.join(q) + '\n'
	open(path, 'w').writelines(lines)
	_log(fixlog_tsv, base, 'relabel->' + str(new_cls), f"line {row_ln}")


def _log(tsv, base, action, detail):
	with open(tsv, 'a') as fh:
		fh.write(f"{time.strftime('%F %T')}\t{base}\t{action}\t{detail}\n")


def build_items(project, names):
	"""Merged review queue: [{'base','box4k','cls','src','cat','img'}]."""
	items, seen = [], set()
	frames = {}
	for sub in ('train', 'val'):
		ld = os.path.join(project, 'annot_motion', 'labels', sub)
		if os.path.isdir(ld):
			for fn in os.listdir(ld):
				if fn.endswith('.txt'):
					frames[fn[:-4]] = os.path.join(ld, fn)

	def add(base, box, cls, src, cat):
		key = (base, tuple(int(v) for v in box), cls, src)
		if key in seen or base not in frames:
			return
		seen.add(key)
		items.append({'base': base, 'box': tuple(float(v) for v in box), 'cls': cls,
		            'src': src, 'cat': cat, 'label_path': frames[base], 'rows': parse_label_rows(frames[base])})

	# orange cells (window coords -> 4K via manifest origins)
	man_p = os.path.join(project, 'detect_crops_640', 'manifest.csv')
	if os.path.exists(man_p):
		org = {}
		for r in csv.DictReader(open(man_p)):
			if r['file']:
				org.setdefault((r['split'], r['file']), (int(r['win_x0']), int(r['win_y0'])))
		oc = os.path.join(project, 'detect_crops_640', 'review', 'orange_cells.csv')
		if os.path.exists(oc):
			for r in csv.DictReader(open(oc)):
				origin = org.get((r['split'], r['窗文件']))
				if not origin:
					continue
				stem = r['窗文件'][:-4]
				p = stem.split('_')
				base = '_'.join(p[:-3] + [p[-3]]) if len(p) > 3 else stem
				x0, y0 = origin
				add(base, (float(r['x1']) + x0, float(r['y1']) + y0,
				           float(r['x2']) + x0, float(r['y2']) + y0), r['橙框类'], 'orange', r['组'])
	# suspects (already 4K)
	for d in sorted(os.listdir(os.path.join(project, 'gt_fixlog'))) if os.path.isdir(os.path.join(project, 'gt_fixlog')) else []:
		sp = os.path.join(project, 'gt_fixlog', d, 'suspects.csv')
		if os.path.exists(sp):
			for r in csv.DictReader(open(sp)):
				add(r['frame_base'], (r['x1'], r['y1'], r['x2'], r['y2']), r['cls'], 'suspect', r['cat'])
	# image paths
	for it in items:
		it['img'] = next((os.path.join(project, 'annot_motion', 'images', s, it['base'] + '.jpg')
		                 for s in ('train', 'val')
		                 if os.path.exists(os.path.join(project, 'annot_motion', 'images', s, it['base'] + '.jpg'))), None)
	order = {'teleport': 0, 'twin': 1, 'bird': 2}
	items.sort(key=lambda t: (0 if t['cls'] == 'bird' else 1, order.get(t['cat'], 9), t['base']))
	return items


def _selftest():
	import tempfile
	tmp = tempfile.mkdtemp()
	lp = os.path.join(tmp, 'vid_1.txt')
	open(lp, 'w').write("0 0.500000 0.300000 0.030000 0.010000\n1 0.100000 0.100000 0.020000 0.040000\n")
	names = ['drone', 'bird']
	rows = parse_label_rows(lp)
	# T1 定位: drone 框按 4K 坐标 + 类找回 row0
	box0 = (rows[0]['x1'], rows[0]['y1'], rows[0]['x2'], rows[0]['y2'])
	r = find_row(rows, 'drone', box0, names)
	assert r is not None and r['ln'] == 0, r
	# T2 类不匹配时按几何回退命中 row0（改类复核的路径）；另一行几何不相含不得抢
	r_nb = find_row(rows, 'bird', box0, names)
	assert r_nb is not None and r_nb['ln'] == 0, r_nb
	# T3 改类写回
	bk = os.path.join(tmp, 'bk'); fl = os.path.join(tmp, 'v.tsv')
	relabel_row(lp, 0, 1, bk, fl, 'vid_1')
	q = open(lp).read().splitlines()[0].split()
	assert q[0] == '1', q
	# T4 删行 + 备份
	delete_row(lp, 0, bk, fl, 'vid_1')
	left = open(lp).read().splitlines()
	assert len(left) == 1 and left[0].split()[0] == '1'
	assert os.path.exists(os.path.join(bk, 'vid_1.txt')) and open(os.path.join(bk, 'vid_1.txt')).read().count('\n') == 2
	print("ok")
	return 0


# ---------------- Tk UI ----------------

def gui(project, names):
	import tkinter as tk
	from tkinter import ttk
	from PIL import Image, ImageTk
	import cv2
	import numpy as np

	items = build_items(project, names)
	if not items:
		print('队列为空：先跑 qc_crops.py / qc_gt_suspects.py')
		return 0
	fix_date = time.strftime('%Y-%m-%d')
	bk_dir = os.path.join(project, 'gt_fixlog', fix_date, 'files')
	flv = os.path.join(project, 'gt_fixlog', fix_date, 'verdicts.tsv')

	root = tk.Tk()
	root.title(f"GT 嫌疑复核 ({len(items)} 条)  d删 1/2改类 k保留 a该标 <-/->翻页 f全帧 u撤销")
	canvas = tk.Canvas(root, width=760, height=760, bg='#101010', highlightthickness=0)
	canvas.pack()
	status = tk.Label(root, anchor='w', font=('Monospace', 11))
	status.pack(fill='x')
	app = {'i': 0, 'full': False, 'undo': [], 'zoom': 1}

	def render():
		it = items[app['i']]
		info = (f"[{app['i'] + 1}/{len(items)}] {it['src']}:{it['cat']} {it['base']} {it['cls']} "
		        f"({it['box'][0]:.0f},{it['box'][1]:.0f})-({it['box'][2]:.0f},{it['box'][3]:.0f})"
		        f"{'  [已处理]' if it.get('done') else ''}")
		img = cv2.imread(it['img']) if it['img'] else None
		if img is None:
			canvas.delete('all')
			canvas.create_text(380, 360, fill='#ff8080', font=('Monospace', 14),
			                   text='图像缺失/读取失败 -> 按 k 跳过或 -> 下一条\n' + info)
			status.config(text=info)
			return
		iH, iW = img.shape[:2]
		x1, y1, x2, y2 = it['box']
		if x2 - x1 < 2:  # 舍入塌边的橙框(如贴窗缝 0 宽)撑到最小可视
			x1, x2 = (x1 + x2) / 2 - 3, (x1 + x2) / 2 + 3
		if y2 - y1 < 2:
			y1, y2 = (y1 + y2) / 2 - 3, (y1 + y2) / 2 + 3
		cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
		h = (1000, 500, 250)[app['zoom']]
		if app['full']:
			s = 760 / iW
			view = cv2.resize(img, (760, max(1, int(iH * s))))
			b = (x1 * s, y1 * s, x2 * s, y2 * s)
			o_x, o_y, k = 0, 0, s
		else:
			oy0 = int(max(0, min(cy - h, iH - 2 * h)))
			ox0 = int(max(0, min(cx - h, iW - 2 * h)))
			view = img[oy0:min(iH, oy0 + 2 * h), ox0:min(iW, ox0 + 2 * h)]
			s = 760 / view.shape[1]
			view = cv2.resize(view, (760, int(view.shape[0] * s)), interpolation=cv2.INTER_NEAREST)
			b = ((x1 - ox0) * s, (y1 - oy0) * s, (x2 - ox0) * s, (y2 - oy0) * s)
			o_x, o_y, k = ox0, oy0, s
		# 自动拉伸对比度: 假彩色拖尾常只有 20~80 灰度, 不拉伸肉眼就是"一片黑"
		gmax = view.max(axis=2)
		if (gmax > 0).any():
			p99 = float(np.percentile(gmax[gmax > 0], 99))
			if 0 < p99 < 190:
				view = np.clip(view.astype(np.float32) * (190.0 / p99), 0, 255).astype(np.uint8)
		view = cv2.cvtColor(view, cv2.COLOR_BGR2RGB)
		# 同帧其它 GT 画白框给画面上下文
		for r in it['rows']:
			if abs(r['x1'] - x1) + abs(r['y1'] - y1) + abs(r['x2'] - x2) + abs(r['y2'] - y2) < 8:
				continue
			rb = ((r['x1'] - o_x) * k, (r['y1'] - o_y) * k, (r['x2'] - o_x) * k, (r['y2'] - o_y) * k)
			if -50 < rb[0] < 810 and -50 < rb[1] < 810:
				cv2.rectangle(view, (int(rb[0]), int(rb[1])), (int(rb[2]), int(rb[3])), (220, 220, 220), 1)
		bx1, by1 = int(max(0, b[0])), int(max(0, b[1]))
		bx2, by2 = int(min(759, b[2])), int(min(view.shape[0] - 1, b[3]))
		cv2.rectangle(view, (bx1, by1), (bx2, by2), (255, 60, 60), 2)
		mcx, mcy = (bx1 + bx2) // 2, (by1 + by2) // 2
		cv2.drawMarker(view, (mcx, mcy), (0, 255, 255), cv2.MARKER_CROSS, 26, 1)
		if bx2 - bx1 < 30 or by2 - by1 < 30:  # 目标太小时外扩黄色导引圈
			cv2.rectangle(view, (mcx - 70, max(0, mcy - 70)), (mcx + 70, min(view.shape[0] - 1, mcy + 70)), (0, 255, 255), 1)
		cv2.putText(view, info[:100], (6, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 0), 1, cv2.LINE_AA)
		cv2.putText(view, "zoom:z  full:f", (6, view.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (160, 160, 160), 1, cv2.LINE_AA)
		ph = ImageTk.PhotoImage(Image.fromarray(view))
		canvas.delete('all')
		canvas.create_image(0, 0, anchor='nw', image=ph)
		canvas._ph = ph
		status.config(text=info)

	def note(it, action):
		it['done'] = action
		_log(flv, it['base'], f"review:{action}", f"{it['cat']} {it['src']} box=({it['box'][0]:.0f},{it['box'][1]:.0f},"
		     f"{it['box'][2]:.0f},{it['box'][3]:.0f}) cls={it['cls']}")

	def advance():
		app['i'] = min(app['i'] + 1, len(items) - 1)
		render()

	def cur_row():
		it = items[app['i']]
		return find_row(it['rows'], it['cls'], it['box'], names)

	def do_delete(_e=None):
		it, r = items[app['i']], cur_row()
		if r is None:
			status.config(text='定位不到 GT 行（可能已被删），跳过')
			return
		app['undo'].append((it['label_path'], open(it['label_path']).read(), it['base']))
		delete_row(it['label_path'], r['ln'], bk_dir, flv, it['base'])
		note(it, 'delete')
		advance()

	def do_relabel(new_cls_name):
		it, r = items[app['i']], cur_row()
		if r is None or r['cls'] == names.index(new_cls_name):
			status.config(text='无可改 / 类已相同')
			return
		app['undo'].append((it['label_path'], open(it['label_path']).read(), it['base']))
		relabel_row(it['label_path'], r['ln'], names.index(new_cls_name), bk_dir, flv, it['base'])
		note(it, 'relabel->' + new_cls_name)
		advance()

	def do_keep(_e=None):
		note(items[app['i']], 'keep'); advance()

	def do_should(_e=None):
		note(items[app['i']], 'should-label'); advance()

	def move(step):
		app['i'] = max(0, min(app['i'] + step, len(items) - 1))
		render()

	def undo(_e=None):
		if not app['undo']:
			return
		path, content, base = app['undo'].pop()
		open(path, 'w').write(content)
		_log(flv, base, 'UNDO', 'restore file')
		render()

	def toggle_full(_e=None):
		app['full'] = not app['full']; render()

	def cycle_zoom(_e=None):
		app['zoom'] = (app['zoom'] + 1) % 3; render()

	root.bind('d', do_delete); root.bind('1', lambda e: do_relabel('drone'))
	root.bind('2', lambda e: do_relabel('bird'))
	root.bind('k', do_keep); root.bind('a', do_should)
	root.bind('f', toggle_full); root.bind('u', undo); root.bind('z', cycle_zoom)
	root.bind('<Left>', lambda e: move(-1)); root.bind('<Right>', lambda e: move(1))
	root.bind('q', lambda e: root.destroy())
	render()
	root.mainloop()
	done = sum(1 for it in items if it.get('done'))
	print(f"复核结束：{done}/{len(items)} 条已判读，判读账 -> {flv}")
	return 0


def main():
	ap = argparse.ArgumentParser()
	ap.add_argument('--ini', default='projects/drone/BehaveAI_settings.ini')
	ap.add_argument('--selftest', action='store_true')
	args = ap.parse_args()
	if args.selftest:
		return _selftest()
	import crop_dataset as cd
	cfg = cd.load_config(args.ini)
	names = [s.strip() for s in cfg['motion_classes'] if s.strip()]
	return gui(cfg['project_dir'], names)


if __name__ == '__main__':
	sys.exit(main())
