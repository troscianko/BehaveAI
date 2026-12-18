#!/usr/bin/env python3
"""
Regenerate motion annotation images for a BehaveAI project.

Usage:
	python regenerate_motion_dataset.py <path/to/BehaveAI_settings.ini>
or:
	python regenerate_motion_dataset.py		# will prompt for INI via file dialog

This script:
 - reads the settings INI (and resolves relative paths relative to the INI's directory)
 - rebuilds motion images (annot_motion/images/{train,val}) using the same processing
   as the annotation tool (sampling a small window of frames, computing diffs, chromatic tail, etc.)
 - applies masks and blocking boxes in the same way as your annotator
"""
import cv2
import os
import numpy as np
import configparser
import csv
import glob
import sys
import time
from collections import deque
import box_geometry as bg
from motion_render import add_tail_bonus
import video_alias

# optional GUI prompt if INI not supplied
try:
	import tkinter as tk
	from tkinter import filedialog, messagebox
	_HAS_TK = True
except Exception:
	_HAS_TK = False

# -----------------------
# Helpers: path resolve / config loader
# -----------------------

def resolve_project_path(project_dir, value, fallback):
	"""Resolve a path specified in the INI: absolute or relative to project_dir."""
	if value is None or str(value).strip() == '':
		value = fallback
	value = str(value)
	if os.path.isabs(value):
		return os.path.normpath(value)
	return os.path.normpath(os.path.join(project_dir, value))


def load_config(config_path):
	"""
	Read configuration from config_path and return (params_dict, clips_dir_resolved).
	params contains numeric / strategy settings used by the image generation pipeline.
	clips_dir_resolved is an absolute (or normalized) path to the clips directory resolved
	relative to the INI's project directory.
	"""
	config = configparser.ConfigParser()
	config.optionxform = str  # preserve case
	config.read(config_path)

	project_dir = os.path.dirname(os.path.abspath(config_path))

	params = {}
	try:
		# Read parameters (same names as your previous implementation)
		params['scale_factor'] = float(config['DEFAULT'].get('scale_factor', '1.0'))
		params['expA'] = float(config['DEFAULT'].get('expA', '0.5'))
		params['expB'] = float(config['DEFAULT'].get('expB', '0.8'))
		params['strategy'] = config['DEFAULT'].get('strategy', 'exponential')
		params['chromatic_tail_only'] = config['DEFAULT'].get('chromatic_tail_only', 'false').lower()
		params['lum_weight'] = float(config['DEFAULT'].get('lum_weight', '0.7'))
		params['rgb_multipliers'] = [float(x) for x in config['DEFAULT'].get('rgb_multipliers', '2,2,2').split(',')]
		params['tail_red_bonus'] = float(config['DEFAULT'].get('tail_red_bonus', '0'))
		params['video_aliases'] = video_alias.parse_aliases(config['DEFAULT'].get('video_label_aliases', ''))
		params['frame_skip'] = int(config['DEFAULT'].get('frame_skip', '0'))
		params['motion_threshold'] = -1 * int(config['DEFAULT'].get('motion_threshold', '0'))
		params['motion_blocks_static'] = config['DEFAULT'].get('motion_blocks_static', 'false').lower()
		params['static_blocks_motion'] = config['DEFAULT'].get('static_blocks_motion', 'false').lower()
		params['save_empty_frames'] = config['DEFAULT'].get('save_empty_frames', 'false').lower()
		params['oriented'] = config['DEFAULT'].get('box_shape', 'boxes').lower() == 'oriented'

		# class name lists, needed only to map a label file's class index back to the primary
		# class name (for locating/regenerating that class's secondary-crop and orientation
		# datasets) - '0' is the sentinel for "this stream is disabled" (see CLAUDE.md conventions)
		static_classes = [c.strip() for c in config['DEFAULT'].get('primary_static_classes', '0').split(',')]
		motion_classes = [c.strip() for c in config['DEFAULT'].get('primary_motion_classes', '0').split(',')]
		params['primary_static_classes'] = [] if (not static_classes or static_classes[0] == '0') else static_classes
		params['primary_motion_classes'] = [] if (not motion_classes or motion_classes[0] == '0') else motion_classes

		# Compute base frame window size (number of sampled frames)
		base_window = 4
		if params['strategy'] == 'exponential':
			if params['expA'] > 0.2 or params['expB'] > 0.2:
				base_window = 5
			if params['expA'] > 0.5 or params['expB'] > 0.5:
				base_window = 10
			if params['expA'] > 0.7 or params['expB'] > 0.7:
				base_window = 15
			if params['expA'] > 0.8 or params['expB'] > 0.8:
				base_window = 20
			if params['expA'] > 0.9 or params['expB'] > 0.9:
				base_window = 45

		params['base_frame_window'] = base_window
		params['frame_window'] = base_window * (params['frame_skip'] + 1)

	except KeyError as e:
		raise KeyError(f"Missing configuration parameter: {e}")

	# Resolve clips_dir relative to project_dir (fallback 'clips')
	clips_dir_ini = config['DEFAULT'].get('clips_dir', 'clips')
	clips_dir = resolve_project_path(project_dir, clips_dir_ini, 'clips')

	return params, clips_dir


# -----------------------
# Image processing helpers (unchanged logic besides small improvements)
# -----------------------

_SEQ = {}  # video_path -> [cap, next_frame_ptr, deque(已解出的原始帧，索引 ptr-len..ptr-1)]
_SEQ_STATS = {'reads': 0}  # 解码帧计数：窗口重叠时若每帧都从 0 重解，此数会随帧号线性涨
_GOP = {'cache': {}, 'disabled': {}}  # GOP 快路径：video_path -> (VideoIndex, GopFrameCache) / 禁用原因


def _gop_fast_collect(video_path, frame_num, params):
	"""GOP 快路径（--gop-fast）。返回 (collected, total_frames)；不可用返回 None。

	坏流的 seek 解码无法复现顺序解码（解码器报 RPS/POC 错误），必须整支禁用并
	回退顺序路径（docs/plans/2026-12-18-gop-decode-cache-plan.md §8.3）。
	"""
	import gop_decode
	if video_path in _GOP['disabled']:
		return None
	ent = _GOP['cache'].get(video_path)
	if ent is None:
		try:
			vi = gop_decode.probe_video(video_path, check_errors=True)
		except Exception as e:
			_GOP['disabled'][video_path] = f'probe: {e}'
			print(f"  GOP 快路径禁用 {os.path.basename(video_path)}: {e}")
			return None
		if vi.suspect or vi.decode_errors:
			_GOP['disabled'][video_path] = 'decoder-errors'
			print(f"  GOP 快路径禁用 {os.path.basename(video_path)}: 解码器报错 "
			      f"{len(vi.decode_errors)} 条，走顺序兜底")
			return None
		ent = (vi, gop_decode.GopFrameCache(vi, params.get('scale_factor', 1.0)))
		_GOP['cache'][video_path] = ent
	vi, cache = ent
	try:
		got = cache.collect_window(frame_num, params)
	except gop_decode.GopDecodeError as e:
		_GOP['disabled'][video_path] = f'gop: {e}'
		cache.release()
		_GOP['cache'].pop(video_path, None)
		print(f"  GOP 快路径禁用 {os.path.basename(video_path)}: {e}")
		return None
	return got, vi.container_frames or vi.n_frames


def _gop_fast_close_all():
	for _, cache in _GOP['cache'].values():
		cache.release()
	_GOP['cache'].clear()


def _seq_cap(video_path):
	"""Persistent decoder advanced by reading, never by seeking to an arbitrary frame.

	cv2.VideoCapture.set(CAP_PROP_POS_FRAMES, n) lands one frame early in the later
	part of these 4K mp4s, so the window's last frame came out N-1 while labels were
	saved as N. Same approach as crop_dataset.write_crops: advance-read forward, and
	restart from 0 only when the target is behind the pointer.
	"""
	ent = _SEQ.get(video_path)
	if ent is None:
		for old in list(_SEQ):
			_SEQ[old][0].release()
			del _SEQ[old]
		cap = cv2.VideoCapture(video_path)
		if not cap.isOpened():
			return None
		ent = [cap, 0, deque()]
		_SEQ[video_path] = ent
	return ent


def _seq_close_all():
	for ent in _SEQ.values():
		ent[0].release()
	_SEQ.clear()


def _collect_window(video_path, frame_num, params):
	"""Return (collected_bgr, total_frames). collected's LAST element must be frame
	frame_num — `--probe-video` is the gate for that claim.

	相邻标注帧的取窗大量重叠（窗口 20、帧间距 1–4），故保留最近 span 个已解出的帧，
	只有目标回跳到缓存之外才 set(0) 重来。旧实现每个目标都从 0 重解，总解码量随
	帧号线性涨（4K 实测 ~20 s/帧，整批要 7 小时以上）。

	params['gop_fast'] 为真时先走 GOP 快路径；任何失败/坏流自动回退下面的顺序解码。
	"""
	if params.get('gop_fast'):
		fast = _gop_fast_collect(video_path, frame_num, params)
		if fast is not None:
			return fast
	ent = _seq_cap(video_path)
	if ent is None:
		print(f"Error opening video: {video_path}")
		return None, 0
	cap, ptr, buf = ent

	total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
	if total_frames <= 0:
		print(f"Video appears empty or unreadable: {video_path}")
		return None, 0

	step = params['frame_skip'] + 1
	base_N = params.get('base_frame_window', 4)
	span = (base_N - 1) * step + 1

	# compute start so last appended index should equal frame_num
	start_frame = max(0, int(frame_num - (base_N - 1) * step))
	if start_frame > total_frames - 1:
		print(f"Start frame {start_frame} beyond video length ({total_frames}) for {video_path}")
		return None, total_frames

	if start_frame < ptr - len(buf):
		cap.set(cv2.CAP_PROP_POS_FRAMES, 0)  # frame 0 is a keyframe: reliable
		ptr = 0
		buf.clear()
	while ptr <= frame_num:
		ret, frame = cap.read()
		if not ret:
			break
		_SEQ_STATS['reads'] += 1
		if params['scale_factor'] != 1.0:
			frame = cv2.resize(frame, None, fx=params['scale_factor'], fy=params['scale_factor'])
		buf.append(frame)
		ptr += 1
		if len(buf) > span:
			buf.popleft()
	ent[1] = ptr

	collected = []
	buf_start = ptr - len(buf)
	for k in range(base_N):
		idx = start_frame + k * step
		if idx > ptr - 1:
			break
		collected.append(buf[idx - buf_start])

	if not collected:
		print(f"Could not collect frames for target {frame_num} (start {start_frame}) in {video_path}")
		return None, total_frames
	return collected, total_frames


def _probe_alignment(video_path, ini_path, n=9):
	"""取窗末帧必须等于顺序解码的第 N 帧。基准不用 seek（seek 正是被测对象）。"""
	import hashlib
	params, _ = load_config(ini_path)
	cap = cv2.VideoCapture(video_path)
	nf = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
	cap.release()
	base_N = params.get('base_frame_window', 4)
	step = params['frame_skip'] + 1
	lo = (base_N - 1) * step
	ns = [int(round(lo + i * (nf - lo - 2) / (n - 1))) for i in range(n)]
	want = set()
	for x in ns:
		want.update([x, x - 1])
	seq = {}
	cap = cv2.VideoCapture(video_path)
	i = 0
	while i <= max(want):
		ok, fr = cap.read()
		if not ok:
			break
		if i in want:
			seq[i] = hashlib.md5(fr.tobytes()).hexdigest()
		i += 1
	cap.release()
	print(f'# {os.path.basename(video_path)}  总帧 {nf}  base_N {base_N}  step {step}')
	print('| 标称帧 | 读到帧数 | 末帧 |')
	print('|---|---|---|')
	bad = []
	for x in ns:
		col, _ = _collect_window(video_path, x, params)
		if not col:
			print(f'| {x} | 0 | 取窗失败 |')
			bad.append(x)
			continue
		h = hashlib.md5(col[-1].tobytes()).hexdigest()
		tag = 'ok' if h == seq.get(x) else ('off-1' if h == seq.get(x - 1) else 'other')
		if tag != 'ok':
			bad.append(x)
		print(f'| {x} | {len(col)} | {tag} |')
	_seq_close_all()
	if bad:
		print(f'FAIL: {len(bad)}/{len(ns)} 采样点错位，最早 {min(bad)}')
		return 1
	print('ok')
	return 0


def generate_base_images(video_path, frame_num, params):
	"""
	Generate static and motion images for a specific video frame.
	frame_num is interpreted as the LAST frame of the motion window to mimic the annotator.
	Returns (static_img_bgr, motion_img_bgr) or (None, None) on failure.
	"""
	collected, total_frames = _collect_window(video_path, frame_num, params)
	if not collected:
		return None, None

	# 只有末帧的 diffs 会进最终配色：中间帧只需推进 EMA 状态，不必算差分/拷贝图像。
	last = len(collected) - 1
	prev_frames = None
	diffs = None
	gray = None

	for i, f in enumerate(collected):
		gray = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)

		if prev_frames is None:
			prev_frames = [gray] * 3
			continue

		if i == last:
			diffs = [cv2.absdiff(prev_frames[j], gray) for j in range(3)]

		if params['strategy'] == 'exponential':
			prev_frames[0] = gray
			prev_frames[1] = cv2.addWeighted(prev_frames[1], params['expA'], gray, 1 - params['expA'], 0)
			prev_frames[2] = cv2.addWeighted(prev_frames[2], params['expB'], gray, 1 - params['expB'], 0)
		elif params['strategy'] == 'sequential':
			prev_frames[2] = prev_frames[1]
			prev_frames[1] = prev_frames[0]
			prev_frames[0] = gray

	static_img = collected[last]

	if diffs is None or gray is None:
		print(f"Insufficient frames to compute diffs for {frame_num} (collected {len(collected)} frames)")
		return None, None

	# Build motion image (chromatic tail or normal)
	if params['chromatic_tail_only'] == 'true':
		tb = cv2.subtract(diffs[0], diffs[1])
		tr = cv2.subtract(diffs[2], diffs[1])
		tg = cv2.subtract(diffs[1], diffs[0])

		blue = cv2.addWeighted(gray, params['lum_weight'], tb, params['rgb_multipliers'][2], params['motion_threshold'])
		green = cv2.addWeighted(gray, params['lum_weight'], tg, params['rgb_multipliers'][1], params['motion_threshold'])
		red = cv2.addWeighted(gray, params['lum_weight'], tr, params['rgb_multipliers'][0], params['motion_threshold'])
	else:
		blue = cv2.addWeighted(gray, params['lum_weight'], diffs[0], params['rgb_multipliers'][2], params['motion_threshold'])
		green = cv2.addWeighted(gray, params['lum_weight'], diffs[1], params['rgb_multipliers'][1], params['motion_threshold'])
		red = cv2.addWeighted(gray, params['lum_weight'], diffs[2], params['rgb_multipliers'][0], params['motion_threshold'])

	if params['tail_red_bonus']:
		red = add_tail_bonus(red, diffs[2], diffs[1], params['tail_red_bonus'])

	motion_img = cv2.merge([blue, green, red]).astype(np.uint8)

	return static_img, motion_img


def read_mask_file(mask_path):
	boxes = []
	if os.path.exists(mask_path):
		with open(mask_path, 'r') as f:
			for line in f:
				parts = line.strip().split()
				if len(parts) == 4:
					try:
						boxes.append(tuple(map(int, parts)))
					except Exception:
						pass
	return boxes


def apply_grey_boxes(image, boxes):
	result = image.copy()
	for (x1, y1, x2, y2) in boxes:
		cv2.rectangle(result, (x1, y1), (x2, y2), (128, 128, 128), -1)
	return result


def apply_blocking_boxes(image, boxes, oriented=False):
	"""Grey-fill regions from the *other* stream's boxes so it doesn't contaminate this
	stream's training image. Oriented boxes are polygon-filled (cuts the corners, consistent
	with the black-masked secondary crops elsewhere); axis-aligned boxes fill their rectangle."""
	result = image.copy()
	if oriented:
		for corners in boxes:
			cv2.fillPoly(result, [np.array(corners, dtype=np.int32)], (128, 128, 128))
	else:
		for (x1, y1, x2, y2) in boxes:
			cv2.rectangle(result, (x1, y1), (x2, y2), (128, 128, 128), -1)
	return result


def get_blocking_boxes(label_path, img_w, img_h, oriented=False):
	"""Return either axis-aligned (x1,y1,x2,y2) tuples or lists of 4 (x,y) pixel corners,
	depending on the project's box_shape."""
	boxes = []
	if not os.path.exists(label_path):
		return boxes
	with open(label_path, 'r') as f:
		for line in f:
			parsed = bg.read_label_line(line, oriented)
			if parsed is None:
				continue
			if oriented:
				boxes.append(bg.denorm_corners(parsed['corners_n'], img_w, img_h))
			else:
				x1, y1, x2, y2 = bg.denorm_axis(parsed['xc'], parsed['yc'], parsed['bw'], parsed['bh'], img_w, img_h)
				boxes.append((x1, y1, x2, y2))
	return boxes


def read_boxes_with_class(label_path, cls_offset, img_w, img_h, oriented):
	"""Read a primary label file back into pixel-space boxes, offsetting motion-stream class
	indices back into the combined primary_classes index space (mirrors how the annotator
	subtracts len(primary_static_classes) when writing motion labels, in reverse)."""
	boxes = []
	if not os.path.exists(label_path):
		return boxes
	with open(label_path, 'r') as f:
		for line in f:
			parsed = bg.read_label_line(line, oriented)
			if parsed is None:
				continue
			box = {'cls': parsed['cls'] + cls_offset}
			if oriented:
				box['corners'] = bg.denorm_corners(parsed['corners_n'], img_w, img_h)
			else:
				box['coords'] = bg.denorm_axis(parsed['xc'], parsed['yc'], parsed['bw'], parsed['bh'], img_w, img_h)
			boxes.append(box)
	return boxes


def find_matching_crop(class_dir, video_label, frame_num, x1, y1, tol=3):
	"""Find an existing secondary-crop file for this box under class_dir/<secondary_class>/,
	matched by its embedded x1,y1 (tolerant of the odd 1px rounding difference that can occur
	reconstructing pixel coords from a label file's normalized floats, vs. the raw ints used at
	annotation-save time). Returns (secondary_class_name, path), or (None, None) if no match -
	which just means this box was never assigned a secondary class (or hierarchical mode was off
	when it was annotated)."""
	pattern = os.path.join(class_dir, '*', f"{video_label}_{frame_num}_*_*.jpg")
	best, best_dist = None, None
	for path in glob.glob(pattern):
		stem = os.path.splitext(os.path.basename(path))[0]
		parts = stem.split('_')
		try:
			fy1, fx1 = int(parts[-1]), int(parts[-2])
		except ValueError:
			continue
		dist = abs(fx1 - x1) + abs(fy1 - y1)
		if dist <= tol and (best_dist is None or dist < best_dist):
			best_dist = dist
			best = (os.path.basename(os.path.dirname(path)), path)
	return best if best else (None, None)


def regenerate_crops_for_frame(video_label, frame_num, img_w, img_h, static_label_path, motion_label_path,
								static_final, motion_final, params):
	"""Regenerate the secondary-classifier crop datasets (annot_static_crop/annot_motion_crop) and,
	for oriented projects, the head/tail orientation datasets (annot_static_ornt/annot_motion_ornt),
	so they stay in lockstep with the regenerated primary images. A box's secondary-class
	assignment isn't stored in the primary label file, so it's recovered by matching the box's
	regenerated pixel position against whichever existing crop file it corresponds to on disk -
	only crops that already exist get overwritten; none are newly created here."""
	oriented = params['oriented']
	static_classes = params['primary_static_classes']
	motion_classes = params['primary_motion_classes']
	primary_classes = static_classes + motion_classes

	boxes = read_boxes_with_class(static_label_path, 0, img_w, img_h, oriented)
	boxes += read_boxes_with_class(motion_label_path, len(static_classes), img_w, img_h, oriented)

	for box in boxes:
		if box['cls'] >= len(primary_classes):
			continue
		primary_class_name = primary_classes[box['cls']]

		if oriented:
			corners = box['corners']
			x1, y1, _, _ = bg.axis_aligned_bounds(corners)
		else:
			x1, y1, x2, y2 = box['coords']

		# --- secondary hierarchical crops ---
		for crop_root, ann_frame in (('annot_static_crop', static_final), ('annot_motion_crop', motion_final)):
			if ann_frame is None:
				continue
			class_dir = os.path.join(crop_root, primary_class_name)
			if not os.path.isdir(class_dir):
				continue
			secondary_class_name, existing_path = find_matching_crop(class_dir, video_label, frame_num, x1, y1)
			if existing_path is None:
				continue
			if oriented:
				crop = bg.crop_black_masked(ann_frame, corners)
			else:
				crop = ann_frame[y1:y2, x1:x2]
			if crop is None or crop.size == 0:
				continue
			cv2.imwrite(existing_path, crop)
			print(f"  Regenerated secondary crop ({crop_root}/{primary_class_name}/{secondary_class_name}): {os.path.basename(existing_path)}")

		# --- orientation ('correct'/'null') crops, oriented projects only ---
		if oriented:
			head, tail, width = bg.head_tail_width_from_corners(corners)
			for ornt_root, ann_frame in (('annot_static_ornt', static_final), ('annot_motion_ornt', motion_final)):
				if ann_frame is None:
					continue
				class_dir = os.path.join(ornt_root, primary_class_name)
				correct_path = os.path.join(class_dir, 'correct', f"{video_label}_{frame_num}.jpg")
				if not os.path.exists(correct_path):
					continue
				upright = bg.crop_rotated_upright(ann_frame, head, tail, width)
				if upright is None or upright.size == 0:
					continue
				cv2.imwrite(correct_path, upright)
				null_dir = os.path.join(class_dir, 'null')
				for i, rotated in enumerate(bg.rotate_90_variants(upright)):
					null_path = os.path.join(null_dir, f"{video_label}_{frame_num}_{i}.jpg")
					if os.path.exists(null_path):
						cv2.imwrite(null_path, rotated)
				print(f"  Regenerated orientation crops ({ornt_root}/{primary_class_name}): {video_label}_{frame_num}")


# -----------------------
# Main regeneration function
# -----------------------

def load_align_audit(path):
	"""读 qc_frame_align.py 的 TSV -> {(GT前缀, 帧号): 判定}。表头不符即拒绝。"""
	out = {}
	with open(path, newline='', encoding='utf-8') as f:
		r = csv.reader(f, delimiter='\t')
		head = next(r, None)
		if head != ['gt_prefix', 'video_stem', 'frame', 'split', 'verdict']:
			raise ValueError(f'{path} 表头不是 qc_frame_align 的格式: {head!r}')
		for row in r:
			out[(row[0], int(row[2]))] = row[4]
	if not out:
		raise ValueError(f'{path} 审计表为空')
	return out


def align_target(gt_prefix, frame_num, audit, other_as_n=None):
	"""既有标签描述的是旧 seek 路径末帧的画面。审计说偏 −1 的帧取 N−1 窗，
	使重渲染的新图与既有标签仍描述同一画面（GT 不动）。

	旧路径 seek 到 N−19 却落在 N−20，读 20 帧 ⇒ 窗 = N−20..N−1。
	新顺序路径取 target=N−1 ⇒ start=N−20 ⇒ 同一个窗，逐帧相同。

	audit 为 None 表示不做对齐修正。缺该帧或判定不明必须响亮失败，
	绝不静默按 N 取——那会让图与标签错配一帧。

	other_as_n：允许把 'other' 按 N 处理的前缀集合。仅用于坏流
	（bird_20260610145113980_0101）：md5 不等来自解码像素差异而非换帧，
	53/53 静态图最佳匹配 N。
	"""
	if audit is None:
		return frame_num
	key = (gt_prefix, frame_num)
	if key not in audit:
		raise KeyError(f'{gt_prefix}_{frame_num} 不在对齐审计里；先跑 qc_frame_align.py 覆盖该帧')
	v = audit[key]
	if v == 'ok':
		return frame_num
	if v == 'off-1':
		return frame_num - 1
	if v == 'other' and other_as_n and gt_prefix in other_as_n:
		return frame_num
	raise ValueError(f'{gt_prefix}_{frame_num} 审计判定 {v!r}，无法确定实际画面帧')


def _selftest_align():
	a = {('v', 10): 'ok', ('v', 20): 'off-1', ('v', 30): 'other', ('v', 40): 'unknown'}
	assert align_target('v', 10, a) == 10
	assert align_target('v', 20, a) == 19
	assert align_target('v', 99, None) == 99
	for n in (30, 40):
		try:
			align_target('v', n, a)
			raise AssertionError(f'判定不明应拒绝: {n}')
		except ValueError:
			pass
	try:
		align_target('v', 50, a)
		raise AssertionError('审计缺该帧应拒绝，不得静默按 N 取')
	except KeyError:
		pass
	assert align_target('v', 30, a, {'v'}) == 30, 'other_as_n 内应把 other 按 N 处理'
	try:
		align_target('v', 30, a, {'w'})
		raise AssertionError('不在 other_as_n 的 other 仍应拒绝')
	except ValueError:
		pass
	print('ok')
	return 0


def _selftest_window():
	"""顺序取窗须与逐帧顺序解码逐位一致；相邻目标重叠窗口不得反复从 0 重解。"""
	import tempfile
	d = tempfile.mkdtemp(prefix='regen_selftest_')
	vp = os.path.join(d, 'seq.avi')
	vw = cv2.VideoWriter(vp, cv2.VideoWriter_fourcc(*'MJPG'), 10, (160, 120))
	for i in range(80):
		fr = np.full((120, 160, 3), (i * 7) % 256, np.uint8)
		fr[0, 0] = (i, (i * 3) % 256, (i * 5) % 256)
		vw.write(fr)
	vw.release()

	cap = cv2.VideoCapture(vp)
	ref = []
	ok, fr = cap.read()
	while ok:
		ref.append(fr)
		ok, fr = cap.read()
	cap.release()
	assert len(ref) == 80

	params = {'frame_skip': 0, 'base_frame_window': 5, 'scale_factor': 1.0}
	_SEQ_STATS['reads'] = 0
	for t in range(30, 46):
		col, _ = _collect_window(vp, t, params)
		assert col is not None and len(col) == 5, f'target {t} 取窗失败'
		for k, f in enumerate(col):
			assert np.array_equal(f, ref[t - 4 + k]), f'target {t} 第 {k} 帧内容不符'
	# 顺序推进时总解码量 ≈ 最大目标帧 + 1；旧实现每帧从 0 重解，这里是 ~616
	assert _SEQ_STATS['reads'] <= 60, f'重复解码 {_SEQ_STATS["reads"]} 帧（应 ~46）'

	# 回跳必须重解且仍逐位一致
	for t in (20, 60):
		col, _ = _collect_window(vp, t, params)
		assert col is not None and len(col) == 5, f'回跳 target {t} 取窗失败'
		for k, f in enumerate(col):
			assert np.array_equal(f, ref[t - 4 + k]), f'回跳 target {t} 第 {k} 帧内容不符'
	_seq_close_all()
	print('ok')
	return 0


def _selftest_render():
	"""优化后的渲染循环必须与原逐帧实现逐位一致（含尾端加亮）。"""
	import tempfile
	d = tempfile.mkdtemp(prefix='regen_render_')
	vp = os.path.join(d, 'r.avi')
	vw = cv2.VideoWriter(vp, cv2.VideoWriter_fourcc(*'MJPG'), 10, (160, 120))
	for i in range(40):
		fr = np.full((120, 160, 3), (i * 5) % 256, np.uint8)
		fr[i % 120, (i * 7) % 160] = (255, 0, 0)
		vw.write(fr)
	vw.release()

	params = {
		'strategy': 'exponential', 'expA': 0.7, 'expB': 0.85,
		'lum_weight': 1.0, 'rgb_multipliers': [8.0, 6.0, 6.0],
		'motion_threshold': -1, 'chromatic_tail_only': 'true',
		'tail_red_bonus': 12.0, 'scale_factor': 1.0,
		'frame_skip': 0, 'base_frame_window': 5,
	}

	def ref(col):
		prev, static, diffs, gray = None, None, None, None
		for f in col:
			gray = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
			if prev is None:
				static = f.copy()
				prev = [gray.copy()] * 3
				continue
			cur = [cv2.absdiff(prev[j], gray) for j in range(3)]
			prev[0] = gray
			prev[1] = cv2.addWeighted(prev[1], params['expA'], gray, 1 - params['expA'], 0)
			prev[2] = cv2.addWeighted(prev[2], params['expB'], gray, 1 - params['expB'], 0)
			static = f.copy()
			diffs = cur
		tb = cv2.subtract(diffs[0], diffs[1])
		tr = cv2.subtract(diffs[2], diffs[1])
		tg = cv2.subtract(diffs[1], diffs[0])
		blue = cv2.addWeighted(gray, params['lum_weight'], tb, params['rgb_multipliers'][2], params['motion_threshold'])
		green = cv2.addWeighted(gray, params['lum_weight'], tg, params['rgb_multipliers'][1], params['motion_threshold'])
		red = cv2.addWeighted(gray, params['lum_weight'], tr, params['rgb_multipliers'][0], params['motion_threshold'])
		red = add_tail_bonus(red, diffs[2], diffs[1], params['tail_red_bonus'])
		return static, cv2.merge([blue, green, red]).astype(np.uint8)

	for t in (20, 27, 39):
		col, _ = _collect_window(vp, t, params)
		rs, rm = ref(col)
		gs, gm = generate_base_images(vp, t, params)
		assert gm is not None, f'target {t} 渲染失败'
		assert np.array_equal(rs, gs), f'target {t} static 不一致'
		assert np.array_equal(rm, gm), f'target {t} motion 不一致'
	_seq_close_all()
	print('ok')
	return 0


def _selftest_gop_fast():
	"""--gop-fast 必须与顺序取窗逐位一致；禁用/失败后自动回退顺序路径。"""
	import tempfile
	d = tempfile.mkdtemp(prefix='regen_gop_')
	vp = os.path.join(d, 'g.avi')
	vw = cv2.VideoWriter(vp, cv2.VideoWriter_fourcc(*'MJPG'), 10, (160, 120))
	for i in range(80):
		fr = np.full((120, 160, 3), (i * 7) % 256, np.uint8)
		fr[0, 0] = (i, (i * 3) % 256, (i * 5) % 256)
		vw.write(fr)
	vw.release()

	cap = cv2.VideoCapture(vp)
	ref = []
	ok, fr = cap.read()
	while ok:
		ref.append(fr)
		ok, fr = cap.read()
	cap.release()
	assert len(ref) == 80

	params = {'frame_skip': 0, 'base_frame_window': 5, 'scale_factor': 1.0, 'gop_fast': True}
	_GOP['cache'].clear()
	_GOP['disabled'].clear()
	for t in (30, 37, 45):
		col, _ = _collect_window(vp, t, params)
		assert col is not None and len(col) == 5, f'target {t} 取窗失败'
		for k, f in enumerate(col):
			assert np.array_equal(f, ref[t - 4 + k]), f'target {t} 第 {k} 帧不符'
	assert vp in _GOP['cache'], 'GOP 快路径未生效'

	# 坏流/失败后必须回退顺序路径且结果不变
	_GOP['cache'][vp][1].release()
	_GOP['cache'].clear()
	_GOP['disabled'][vp] = 'selftest'
	for t in (40, 60):
		col, _ = _collect_window(vp, t, params)
		assert col is not None and len(col) == 5, f'回退 target {t} 取窗失败'
		for k, f in enumerate(col):
			assert np.array_equal(f, ref[t - 4 + k]), f'回退 target {t} 第 {k} 帧不符'

	_GOP['disabled'].clear()
	_gop_fast_close_all()
	_seq_close_all()
	print('ok')
	return 0


def regenerate_annotations(config_path, dry_run=False, align_audit=None, exclude=(), only=None,
                           other_as_n=None, gop_fast=False):
	"""Regenerate motion and static images using parameters & clips_dir from config_path."""
	params, clips_dir = load_config(config_path)
	params['gop_fast'] = bool(gop_fast)

	# Ensure we operate with project_dir as cwd to keep relative paths consistent
	project_dir = os.path.dirname(os.path.abspath(config_path))
	os.chdir(project_dir)

	print(f"Regenerating using INI: {config_path}")
	print(f"Using clips directory: {clips_dir}")

	# collect annotated frames from both motion and static label dirs
	base_dirs = [
		('annot_motion', ['train', 'val']),
		('annot_static', ['train', 'val'])
	]

	# collect unique base names from these directories
	base_names = set()
	for base_dir, splits in base_dirs:
		for split in splits:
			label_dir = os.path.join(base_dir, 'labels', split)
			if not os.path.exists(label_dir):
				continue
			for label_file in glob.glob(os.path.join(label_dir, '*.txt')):
				if label_file.endswith('.mask.txt'):
					continue
				base_name = os.path.splitext(os.path.basename(label_file))[0]
				base_names.add((base_name, split, base_dir))

	print(f"Found {len(base_names)} annotated frames to process (motion + static).")

	# extensions to search for video files
	exts = ['.mp4', '.avi', '.mov', '.mkv', '.MP4', '.AVI', '.MOV', '.MKV']

	# a given (base_name, split) can appear twice in base_names (once via annot_motion/labels,
	# once via annot_static/labels) - crop/orientation regeneration only needs to run once per frame
	processed_crop_frames = set()

	# GT 文件名主键是 <GT前缀>_<帧号>，而视频文件名可能被改过；反查回现文件名再找视频。
	rev = video_alias.reverse_aliases(params['video_aliases'])
	work, unresolved, badname, excluded = [], {}, {}, {}
	for base_name, split, base_dir in base_names:
		parts = base_name.split('_')
		try:
			frame_num = int(parts[-1])
		except ValueError:
			badname.append(base_name)
			continue
		gt_prefix = '_'.join(parts[:-1])
		if only is not None and gt_prefix not in only:
			continue
		if gt_prefix in exclude:
			excluded[gt_prefix] = excluded.get(gt_prefix, 0) + 1
			continue
		stem = rev.get(gt_prefix, gt_prefix)
		video_path = None
		for ext in exts:
			test_path = os.path.join(clips_dir, stem + ext)
			if os.path.exists(test_path):
				video_path = test_path
				break
		if video_path is None:
			unresolved.setdefault(gt_prefix, [stem, 0])[1] += 1
			continue
		work.append((video_path, frame_num, base_name, split, base_dir, gt_prefix))

	# 顺序推进解码要求同一视频内帧号递增。原来的 sorted(base_names) 按字符串排，
	# _100 < _1000 < _20，会让指针反复回退重解码。
	work.sort(key=lambda t: (t[0], t[1], t[3], t[4]))
	print(f"可解析 {len(work)} 帧 / 无法解析 {sum(v[1] for v in unresolved.values())} 帧"
	      f" / 帧号非整数 {len(badname)} 帧")
	if excluded:
		print(f"显式排除（不重渲染，保留旧图）：{excluded}")
		print("  注意：这些前缀的图仍是旧配色，会在新窗库里形成一小块混合域")
	if unresolved:
		print("无法解析的前缀（GT前缀 -> 找过的文件名, 帧数）：")
		for k, (stem, cnt) in sorted(unresolved.items(), key=lambda kv: -kv[1][1]):
			print(f"  {k} -> {stem}.*  {cnt} 帧")
	for b in badname:
		print(f"  帧号非整数: {b}")
	if dry_run:
		_seq_close_all()
		_gop_fast_close_all()
		print("dry-run: 未写任何文件")
		return

	# process each unique frame
	# annot_motion 与 annot_static 的标签集实测完全相同，故同一 (视频,目标帧,split) 会出现两条
	# work 项；generate_base_images 一次就算出 static+motion 两张图，重复跑等于翻倍耗时。
	# 排序键让这两项必然相邻，单槽 memo 即可命中，把 4078 项的墙钟砍掉约一半。
	_memo = {}
	# save_empty_frames 时第一条 work 项已把 static/motion 两张图都写盘，同帧第二条只剩
	# 重复的灰框与写盘，按 (base_name, split) 整项跳过。
	frame_done = set()
	for video_path, frame_num, base_name, split, base_dir, video_name in work:
		if params['save_empty_frames'] == 'true' and (base_name, split) in frame_done:
			continue
		target = align_target(video_name, frame_num, align_audit, other_as_n)
		if target < 0:
			print(f"  跳过 {base_name}: 对齐修正后目标帧 {target} < 0")
			continue
		mk = (video_path, target)
		if mk in _memo:
			static_img, motion_img = _memo[mk]
		else:
			static_img, motion_img = generate_base_images(video_path, target, params)
			_memo.clear()
			_memo[mk] = (static_img, motion_img)
		if static_img is None and motion_img is None:
			print(f"  Could not generate images for {base_name}")
			continue

		# image dims (prefer static_img if available else motion_img)
		ref_img = static_img if static_img is not None else motion_img
		img_h, img_w = ref_img.shape[:2]

		# mask & label paths for both static and motion (may or may not exist)
		static_mask_path = os.path.join('annot_static', 'masks', split, f"{base_name}.mask.txt")
		motion_mask_path = os.path.join('annot_motion', 'masks', split, f"{base_name}.mask.txt")

		static_mask_boxes = read_mask_file(static_mask_path)
		motion_mask_boxes = read_mask_file(motion_mask_path)

		static_label_path = os.path.join('annot_static', 'labels', split, f"{base_name}.txt")
		motion_label_path = os.path.join('annot_motion', 'labels', split, f"{base_name}.txt")

		# Build the grey/blocking-applied "final" images unconditionally (cheap - just copies plus
		# box drawing) so they're available below for crop/orientation regeneration regardless of
		# which label dir (base_dir) triggered this iteration.
		static_final = None
		if static_img is not None:
			static_final = apply_grey_boxes(static_img, static_mask_boxes)
			if params.get('motion_blocks_static', 'false') == 'true':
				static_block_boxes = get_blocking_boxes(motion_label_path, img_w, img_h, oriented=params['oriented'])
				static_final = apply_blocking_boxes(static_final, static_block_boxes, oriented=params['oriented'])

		motion_final = None
		if motion_img is not None:
			motion_final = apply_grey_boxes(motion_img, motion_mask_boxes)
			if params.get('static_blocks_motion', 'false') == 'true':
				static_boxes_for_block = get_blocking_boxes(static_label_path, img_w, img_h, oriented=params['oriented'])
				motion_final = apply_blocking_boxes(motion_final, static_boxes_for_block, oriented=params['oriented'])

		# -----------------------
		# Process static images (save into annot_static/images/<split>/)
		# -----------------------
		# We regenerate static images when:
		#  - the entry came from annot_static (base_dir == 'annot_static'), OR
		#  - save_empty_frames == 'true' (keep parity with motion logic)
		if base_dir == 'annot_static' or params['save_empty_frames'] == 'true':
			if static_final is None:
				print(f"  No static image for {base_name}")
			else:
				static_img_path = os.path.join('annot_static', 'images', split, f"{base_name}.jpg")
				os.makedirs(os.path.dirname(static_img_path), exist_ok=True)
				cv2.imwrite(static_img_path, static_final)
				print(f"Regenerated static: {static_img_path}")

		# -----------------------
		# Process motion images (save into annot_motion/images/<split>/)
		# -----------------------
		# Keep original behaviour: regenerate motion when entry came from annot_motion
		# or when save_empty_frames is enabled.
		if base_dir == 'annot_motion' or params['save_empty_frames'] == 'true':
			if motion_final is None:
				print(f"  No motion image for {base_name}")
			else:
				motion_img_path = os.path.join('annot_motion', 'images', split, f"{base_name}.jpg")
				os.makedirs(os.path.dirname(motion_img_path), exist_ok=True)
				cv2.imwrite(motion_img_path, motion_final)
				print(f"Regenerated motion: {motion_img_path}")

		frame_done.add((base_name, split))

		# -----------------------
		# Process secondary-crop and orientation-crop datasets (once per unique frame)
		# -----------------------
		crop_key = (base_name, split)
		if crop_key not in processed_crop_frames and (static_final is not None or motion_final is not None):
			processed_crop_frames.add(crop_key)
			regenerate_crops_for_frame(video_name, frame_num, img_w, img_h, static_label_path, motion_label_path,
										static_final, motion_final, params)

	_seq_close_all()
	_gop_fast_close_all()
	print("Regeneration loop complete.")



# -----------------------
# CLI & prompt logic
# -----------------------

def choose_ini_path_via_dialog():
	if not _HAS_TK:
		return None
	root = tk.Tk()
	root.withdraw()
	path = filedialog.askopenfilename(title="Select BehaveAI settings INI", filetypes=[("INI files", "*.ini"), ("All files", "*.*")])
	root.destroy()
	return path

if __name__ == "__main__":
	if len(sys.argv) > 1 and sys.argv[1] == '--selftest':
		sys.exit(_selftest_align() or _selftest_window() or _selftest_render() or _selftest_gop_fast())
	if len(sys.argv) > 1 and sys.argv[1] == '--probe-video':
		if len(sys.argv) < 4:
			print("usage: --probe-video VIDEO --ini INI [--n N]")
			sys.exit(2)
		_vp = os.path.abspath(sys.argv[2])
		_ini = os.path.abspath(sys.argv[sys.argv.index('--ini') + 1])
		_n = int(sys.argv[sys.argv.index('--n') + 1]) if '--n' in sys.argv else 9
		sys.exit(_probe_alignment(_vp, _ini, _n))
	# Determine config_path from command-line or prompt
	if len(sys.argv) > 1:
		arg = os.path.abspath(sys.argv[1])
		if os.path.isdir(arg):
			config_path = os.path.join(arg, "BehaveAI_settings.ini")
		else:
			config_path = arg
	else:
		config_path = choose_ini_path_via_dialog()
		if not config_path:
			# no selection: report and exit
			print("No settings INI selected — exiting.")
			sys.exit(0)

	config_path = os.path.abspath(config_path)
	if not os.path.exists(config_path):
		print(f"Config file not found: {config_path}")
		sys.exit(1)

	# Run regeneration
	_audit = None
	if '--align-audit' in sys.argv:
		_audit = load_align_audit(os.path.abspath(sys.argv[sys.argv.index('--align-audit') + 1]))
		print(f"对齐审计: {len(_audit)} 帧（off-1 帧取 N-1 窗，保持图与既有标签同画面）")
	else:
		print("警告: 未给 --align-audit，按标称帧号取窗；"
		      "既有标签若偏 −1，重渲染后会与标签错配一帧")
	_excl = set()
	if '--exclude' in sys.argv:
		# 逗号分隔单 token：避免与后续 --dry-run / ini 位置参数混淆
		_excl = {s.strip() for s in sys.argv[sys.argv.index('--exclude') + 1].split(',') if s.strip()}
		print(f"排除前缀: {sorted(_excl)}")
	_only = None
	if '--only' in sys.argv:
		_only = {s.strip() for s in sys.argv[sys.argv.index('--only') + 1].split(',') if s.strip()}
		print(f"只处理前缀: {sorted(_only)}")
	_other_as_n = set()
	if '--other-as-n' in sys.argv:
		_other_as_n = {s.strip() for s in sys.argv[sys.argv.index('--other-as-n') + 1].split(',') if s.strip()}
		print(f"other 按 N 处理的前缀: {sorted(_other_as_n)}")
	_gop_fast = '--gop-fast' in sys.argv
	if _gop_fast:
		print("GOP 快路径: 开（坏流/解码失败自动回退顺序路径）")
	start_t = time.time()
	regenerate_annotations(config_path, dry_run='--dry-run' in sys.argv,
	                        align_audit=_audit, exclude=_excl, only=_only, other_as_n=_other_as_n,
	                        gop_fast=_gop_fast)
	elapsed = time.time() - start_t
	print(f"Regeneration complete! Elapsed {elapsed:.1f} s")
