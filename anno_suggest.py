#!/usr/bin/env python3
"""
Suggestion-box core for crop-domain detect (plan T3). Mirrors build_detect_crops
windowing EXACTLY (proposal centers clustered by merge_dist) so inference never
sees window geometries the model wasn't trained on.

Boxes come back in full-frame coordinates after offset remap + cross-window NMS.
detect_predict_cb is injected: list[BGR 640x640 crop] -> list[ [ (cls_name, conf, x1,y1,x2,y2 window-px) ] ].

Usage: python3 anno_suggest.py --selftest
"""
import argparse
import sys

from proposal import hot_proposals, HOT_THRESH, MIN_AREA

import cv2
import numpy as np


def cluster_windows(props, W, H, win=640, merge_dist=320.0, max_windows=0):
	"""Proposal centers -> clustered window origins, same greedy rule as training."""
	centered = []
	for p in props:
		host = None
		for c in centered:
			if (c['cx'] - p['cx']) ** 2 + (c['cy'] - p['cy']) ** 2 < merge_dist ** 2:
				host = c
				break
		if host is None:
			centered.append({'cx': p['cx'], 'cy': p['cy']})
	if max_windows and len(centered) > max_windows:
		# keep the strongest clusters (by total proposal area absorbed)
		pass
	out = []
	for c in centered:
		import crop_dataset as cd
		x0, y0 = cd.crop_topleft(c['cx'], c['cy'], W, H, size=win)
		out.append((x0, y0))
	return out


def nms_global(boxes, iou_thr):
	"""boxes: [(conf, cls, x1,y1,x2,y2)] -> kept list, greedy by conf."""
	order = sorted(boxes, key=lambda b: -b[0])
	kept = []
	for b in order:
		sup = False
		for k in kept:
			ix1, iy1 = max(b[2], k[2]), max(b[3], k[3])
			ix2, iy2 = min(b[4], k[4]), min(b[5], k[5])
			inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
			ua = (b[4] - b[2]) * (b[5] - b[3]) + (k[4] - k[2]) * (k[5] - k[3]) - inter
			if ua > 0 and inter / ua >= iou_thr and k[1] == b[1]:
				sup = True
				break
		if not sup:
			kept.append(b)
	return kept


def crop_detect_suggestions(motion_bgr, detect_predict_cb, hot_thresh=HOT_THRESH, min_area=MIN_AREA,
                            win=640, merge_dist=320.0, nms_iou=0.5, conf_min=0.5):
	H, W = motion_bgr.shape[:2]
	props = hot_proposals(motion_bgr, hot_thresh, min_area)
	origins = cluster_windows(props, W, H, win=win, merge_dist=merge_dist)
	if not origins:
		return []
	crops = [motion_bgr[y:y + win, x:x + win] for (x, y) in origins]
	per_crop = detect_predict_cb(crops)
	all_boxes = []
	for (x0, y0), boxes in zip(origins, per_crop):
		for (cls_name, conf, bx1, by1, bx2, by2) in boxes:
			if conf < conf_min:
				continue
			all_boxes.append((conf, cls_name, int(x0 + bx1), int(y0 + by1), int(x0 + bx2), int(y0 + by2)))
	return nms_global(all_boxes, nms_iou)


def make_ultralytics_cb(model, conf, names, imgsz=640):
	"""crop 件批量推理适配器：list[BGR 640 窗] -> list[[(类名, conf, x1,y1,x2,y2 窗像素)]]。
	类名与类序必须与 primary_motion_classes 逐位一致，否则会把 drone 标成 bird。"""
	mn = [model.names[i] for i in sorted(model.names)]
	if mn != list(names):
		raise ValueError(f'crop 件类名 {mn} != primary_motion_classes {list(names)}，拒绝启动')

	def cb(crops):
		if not crops:
			return []
		out = []
		for r in model.predict(crops, conf=conf, imgsz=imgsz, verbose=False):
			boxes = []
			for b in r.boxes:
				x1, y1, x2, y2 = (float(v) for v in b.xyxy[0])
				boxes.append((mn[int(b.cls[0])], float(b.conf[0]), x1, y1, x2, y2))
			out.append(boxes)
		return out

	return cb


def resolve_suggest_mode(get, oriented=False):
	"""建议框路径开关。get(key, default) 注入（GUI 传 config['DEFAULT'].get）以便单测。
	默认 fullframe 即现状行为，此时**完全不解析 crop 键**；非法组合报错，不静默降级。"""
	mode = str(get('motion_suggest_mode', 'fullframe')).strip().lower()
	if mode not in ('fullframe', 'crop640'):
		raise ValueError(f'motion_suggest_mode={mode!r} 非法，只支持 fullframe / crop640')
	if mode == 'fullframe':
		return {'mode': 'fullframe', 'model': None, 'conf': None}
	if oriented:
		raise ValueError('crop640 建议框只支持 box_shape=boxes：crop 件是 detect 件，出不了 head/tail')
	conf = float(get('crop_suggest_conf', '0.25'))
	if not 0.0 < conf < 1.0:
		raise ValueError(f'crop_suggest_conf={conf} 越界，须在 (0,1)')
	path = str(get('crop_suggest_model', 'runs/crop_motion_pure/weights/best.pt')).strip()
	if not path:
		raise ValueError('motion_suggest_mode=crop640 但 crop_suggest_model 为空')
	return {'mode': 'crop640', 'model': path, 'conf': conf}


def _selftest():
	# 900x900 假想帧，两个相邻提议窗（中心距 300<320 -> 聚为 1 窗）+ 1 个远端窗
	frame = cv2.merge([np.zeros((900, 900), np.uint8)] * 3)
	frame[100:140, 200:250] = (0, 200, 0)   # 提议A头
	frame[100:140, 400:450] = (0, 200, 0)   # 提议B: 距A中心200px -> 与A共窗 (merge_dist 320)
	frame[800:830, 800:840] = (200, 0, 0)   # 提议C: 独立窗
	from proposal import hot_proposals, HOT_THRESH, MIN_AREA
	props = hot_proposals(frame, HOT_THRESH, MIN_AREA)
	assert len(props) == 3, props
	origins = cluster_windows(props, 900, 900, win=640, merge_dist=320.0)
	assert len(origins) == 2, origins  # A/B 共窗 + C 独立窗

	# mock：共窗内同一目标两框（应 NMS 合成 1），C 窗贴边半框（低置信应被 conf_min 滤掉）
	def cb(crops):
		assert all(c.shape == (640, 640, 3) for c in crops), [c.shape for c in crops]
		return ([('drone', 0.9, 10, 10, 60, 45), ('drone', 0.8, 15, 12, 62, 47)],   # 同目标重叠框对
		        [('bird', 0.3, 0, 0, 20, 30)])                                       # 低置信
	boxes = crop_detect_suggestions(frame, cb, hot_thresh=HOT_THRESH, min_area=MIN_AREA,
	                                win=640, merge_dist=320.0, nms_iou=0.5, conf_min=0.5)
	assert len(boxes) == 1, boxes
	conf, cls, x1, y1, x2, y2 = boxes[0]
	assert cls == 'drone' and conf == 0.9
	ox, oy = origins[0]
	assert (x1, y1) == (ox + 10, oy + 10), (boxes, origins)
	# 空提议帧 -> 空结果
	black = np.zeros((100, 100, 3), np.uint8)
	assert crop_detect_suggestions(black, lambda cs: []) == []

	# ---- crop640 建议框开关（Annotate 接线）----
	class _Box:
		def __init__(self, cls, conf, xyxy):
			self.cls, self.conf, self.xyxy = [cls], [conf], [xyxy]

	class _Res:
		def __init__(self, boxes):
			self.boxes = boxes

	class _Model:
		def __init__(self, names, per_image):
			self.names, self.per_image, self.calls = names, per_image, []

		def predict(self, imgs, **kw):
			self.calls.append((len(imgs), kw))
			return [_Res(self.per_image[i]) for i in range(len(imgs))]

	names = ['drone', 'bird']
	per = [[_Box(1, 0.8, (10, 10, 60, 45))], []]
	m = _Model({0: 'drone', 1: 'bird'}, per)
	cb = make_ultralytics_cb(m, 0.25, names)
	got = cb([np.zeros((640, 640, 3), np.uint8)] * 2)
	# C1 cls idx -> 类名，坐标/置信原样
	assert got == [[('bird', 0.8, 10.0, 10.0, 60.0, 45.0)], []], got
	# C2 批量只调一次，顺序与输入窗一致
	assert len(m.calls) == 1 and m.calls[0][0] == 2, m.calls
	# C3 imgsz 与 conf 显式传入
	assert m.calls[0][1]['imgsz'] == 640 and m.calls[0][1]['conf'] == 0.25, m.calls
	assert cb([]) == [] and len(m.calls) == 1, '空窗列表不该调推理'
	# C4 类名/类序不符 -> 拒绝（顺序不同也算不符）
	for bad in ({0: 'bird', 1: 'drone'}, {0: 'drone'}, {0: 'drone', 1: 'bird', 2: 'kite'}):
		try:
			make_ultralytics_cb(_Model(bad, per), 0.25, names)
			raise AssertionError(f'类名 {bad} 应被拒绝')
		except ValueError:
			pass

	# C5 键全缺省 -> fullframe，且不解析 crop 件
	d = resolve_suggest_mode(lambda k, dv=None: dv)
	assert d['mode'] == 'fullframe' and d['model'] is None, d
	# C6 crop640 -> 解析出件路径与 conf
	cfg6 = {'motion_suggest_mode': 'crop640', 'crop_suggest_model': 'runs/x/best.pt',
	        'crop_suggest_conf': '0.3'}
	d6 = resolve_suggest_mode(lambda k, dv=None: cfg6.get(k, dv))
	assert d6 == {'mode': 'crop640', 'model': 'runs/x/best.pt', 'conf': 0.3}, d6
	d6d = resolve_suggest_mode(lambda k, dv=None: {'motion_suggest_mode': 'crop640'}.get(k, dv))
	assert d6d['conf'] == 0.25 and d6d['model'].endswith('crop_motion_pure/weights/best.pt'), d6d
	# C7 非法模式值 -> 报错，不静默当 fullframe
	for bad in ('crop', 'CROP640X', '', 'fullframe640'):
		try:
			resolve_suggest_mode(lambda k, dv=None: {'motion_suggest_mode': bad}.get(k, dv))
			raise AssertionError(f'模式 {bad!r} 应被拒绝')
		except ValueError:
			pass
	# C8 oriented + crop640 -> 报错；conf 越界 -> 报错
	try:
		resolve_suggest_mode(lambda k, dv=None: {'motion_suggest_mode': 'crop640'}.get(k, dv), oriented=True)
		raise AssertionError('oriented + crop640 应被拒绝')
	except ValueError:
		pass
	for bad in ('0', '1', '-0.2', '1.5'):
		try:
			resolve_suggest_mode(lambda k, dv=None: {'motion_suggest_mode': 'crop640',
			                                        'crop_suggest_conf': bad}.get(k, dv))
			raise AssertionError(f'conf {bad} 应被拒绝')
		except ValueError:
			pass
	# fullframe 下 crop 键非法也不该影响默认路径
	assert resolve_suggest_mode(lambda k, dv=None: {'crop_suggest_conf': '99'}.get(k, dv))['mode'] == 'fullframe'

	print("ok")

 
if __name__ == '__main__':
	ap = argparse.ArgumentParser()
	ap.add_argument('--selftest', action='store_true')
	args = ap.parse_args()
	if args.selftest:
		sys.exit(_selftest())
	ap.error('--selftest')
