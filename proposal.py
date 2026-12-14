#!/usr/bin/env python3
"""
BE hot-region proposal generator for pseudo-colour motion images.

Threshold on per-pixel max(R,G,B) -> connected components (with a small
dilation to stitch trail fragments of the same object) -> proposal boxes.

Usage:
	python proposal.py --selftest
	python proposal.py --image X.jpg --out preview.jpg [--hot-thresh 30] [--min-area 8]
"""
import argparse
import sys

import cv2
import numpy as np

MERGE_KERNEL = 9  # px, closes trail fragments into one component


def hot_proposals(motion_bgr, thresh=30, min_area=8):
	"""Return list of dicts {x,y,w,h,cx,cy,area}, largest-first-ish (component order)."""
	hot = motion_bgr.max(axis=2) >= thresh
	if not hot.any():
		return []
	k = np.ones((MERGE_KERNEL, MERGE_KERNEL), np.uint8)
	jointed = cv2.dilate(hot.astype(np.uint8), k)
	n, lab = cv2.connectedComponents(jointed, connectivity=8)
	proposals = []
	for i in range(1, n):
		comp = (lab == i) & hot  # bbox from ORIGINAL hot pixels, not dilation halo
		ys, xs = np.nonzero(comp)
		area = int(xs.size)
		if area < min_area:
			continue
		x1, x2 = int(xs.min()), int(xs.max())
		y1, y2 = int(ys.min()), int(ys.max())
		proposals.append({
			'x': x1, 'y': y1, 'w': x2 - x1 + 1, 'h': y2 - y1 + 1,
			'cx': float(xs.mean()), 'cy': float(ys.mean()), 'area': area,
		})
	proposals.sort(key=lambda p: -p['area'])
	return proposals


def _selftest():
	# fixture: 400x400 black frame, 3 well-separated hot blobs + 1 near-duplicate
	# fragment pair (same object, should merge) + 2px noise dot (area gate kills it).
	# MUST keep >=2 real blobs so single-median traps cannot pass (plan §T2).
	img = np.zeros((400, 400, 3), np.uint8)
	img[50:80, 60:110] = (0, 80, 255)      # blob A (bright in R/B)
	img[200:230, 300:380] = (255, 200, 0)  # blob B
	img[100:112, 100:112] = (0, 255, 0)    # fragment C1
	img[100:112, 116:126] = (0, 200, 0)    # fragment C2, 6px gap -> merges with C1
	img[350, 350:352] = (200, 200, 200)    # 2px noise, area=2 < min_area=8

	props = hot_proposals(img, thresh=30, min_area=8)
	assert len(props) == 3, f"expected 3 proposals (A,B,C merged), got {len(props)}: {props}"
	areas = sorted(p['area'] for p in props)
	assert areas == sorted(areas)
	# C merged bbox must span both fragments
	c = [p for p in props if p['x'] <= 100 and p['x'] + p['w'] >= 126]
	assert len(c) == 1, f"fragment merge failed: {props}"
	# noise must not survive
	assert all(p['area'] >= 8 for p in props)
	# empty image
	assert hot_proposals(np.zeros((64, 64, 3), np.uint8)) == []
	print("ok")


def main():
	ap = argparse.ArgumentParser()
	ap.add_argument('--selftest', action='store_true')
	ap.add_argument('--image', help='motion jpg to demo on')
	ap.add_argument('--out', default=None, help='preview output jpg (numbered proposals)')
	ap.add_argument("--hot-thresh", type=int, default=60)
	ap.add_argument("--min-area", type=int, default=50)
	args = ap.parse_args()

	if args.selftest:
		return _selftest()
	if not args.image:
		ap.error('need --selftest or --image')
	img = cv2.imread(args.image)
	if img is None:
		raise SystemExit(f"cannot read {args.image}")
	props = hot_proposals(img, args.hot_thresh, args.min_area)
	print(f"{args.image}: {len(props)} proposals")
	for i, p in enumerate(props, 1):
		print(f"  #{i}: x={p['x']} y={p['y']} w={p['w']} h={p['h']} area={p['area']}")
	if args.out:
		vis = img.copy()
		for i, p in enumerate(props, 1):
			cv2.rectangle(vis, (p['x'] - 2, p['y'] - 2), (p['x'] + p['w'] + 2, p['y'] + p['h'] + 2), (255, 255, 0), 2)
			cv2.putText(vis, f"#{i} {p['area']}px", (p['x'], max(12, p['y'] - 6)),
			            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
		cv2.imwrite(args.out, vis)
		print(f"preview -> {args.out}")


if __name__ == '__main__':
	main()
