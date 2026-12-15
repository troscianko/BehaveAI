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

from proposal import hot_proposals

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


def crop_detect_suggestions(motion_bgr, detect_predict_cb, hot_thresh=60, min_area=50,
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


def _selftest():
	# 900x900 假想帧，两个相邻提议窗（中心距 300<320 -> 聚为 1 窗）+ 1 个远端窗
	frame = cv2.merge([np.zeros((900, 900), np.uint8)] * 3)
	frame[100:140, 200:250] = (0, 200, 0)   # 提议A头
	frame[100:140, 400:450] = (0, 200, 0)   # 提议B: 距A中心200px -> 与A共窗 (merge_dist 320)
	frame[800:830, 800:840] = (200, 0, 0)   # 提议C: 独立窗
	from proposal import hot_proposals
	props = hot_proposals(frame, 60, 50)
	assert len(props) == 3, props
	origins = cluster_windows(props, 900, 900, win=640, merge_dist=320.0)
	assert len(origins) == 2, origins  # A/B 共窗 + C 独立窗

	# mock：共窗内同一目标两框（应 NMS 合成 1），C 窗贴边半框（低置信应被 conf_min 滤掉）
	def cb(crops):
		assert all(c.shape == (640, 640, 3) for c in crops), [c.shape for c in crops]
		return ([('drone', 0.9, 10, 10, 60, 45), ('drone', 0.8, 15, 12, 62, 47)],   # 同目标重叠框对
		        [('bird', 0.3, 0, 0, 20, 30)])                                       # 低置信
	boxes = crop_detect_suggestions(frame, cb, hot_thresh=60, min_area=50,
	                                win=640, merge_dist=320.0, nms_iou=0.5, conf_min=0.5)
	assert len(boxes) == 1, boxes
	conf, cls, x1, y1, x2, y2 = boxes[0]
	assert cls == 'drone' and conf == 0.9
	ox, oy = origins[0]
	assert (x1, y1) == (ox + 10, oy + 10), (boxes, origins)
	# 空提议帧 -> 空结果
	black = np.zeros((100, 100, 3), np.uint8)
	assert crop_detect_suggestions(black, lambda cs: []) == []
	print("ok")

 
if __name__ == '__main__':
	ap = argparse.ArgumentParser()
	ap.add_argument('--selftest', action='store_true')
	args = ap.parse_args()
	if args.selftest:
		sys.exit(_selftest())
	ap.error('--selftest')
