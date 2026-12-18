#!/usr/bin/env python3
"""
BE hot-region proposal generator for pseudo-colour motion images.

Threshold on per-pixel max(R,G,B) -> connected components (with a small
dilation to stitch trail fragments of the same object) -> proposal boxes.

Usage:
	python proposal.py --selftest
	python proposal.py --image X.jpg --out preview.jpg [--hot-thresh 60] [--min-area 12]
"""
import argparse
import sys

import cv2
import numpy as np

MERGE_KERNEL = 9  # px, closes trail fragments into one component

# 生产门限单一真相源：推理（anno_suggest）与建库（build_detect_crops / crop_dataset）
# 必须取同一对值，否则推理会见到训练没采过的窗。
HOT_THRESH = 60  # 逐像素 max(R,G,B) 门限
MIN_AREA = 12    # 连通域最小原始热像素数；50 会把碎成 <50px 多块的目标整帧滤空


def hot_proposals(motion_bgr, thresh=HOT_THRESH, min_area=MIN_AREA):
	"""Return list of dicts {x,y,w,h,cx,cy,area}, largest-first-ish (component order)."""
	# 逐平面 maximum 比 ndarray.max(axis=2) 快一个量级（4K 实测 12ms vs 165ms）：
	# 后者是沿末轴的跨步 reduce，单线程且访存不连续。结果逐像素相同。
	hot = np.maximum(np.maximum(motion_bgr[:, :, 0], motion_bgr[:, :, 1]), motion_bgr[:, :, 2]) >= thresh
	if not hot.any():
		return []
	k = np.ones((MERGE_KERNEL, MERGE_KERNEL), np.uint8)
	jointed = cv2.dilate(hot.astype(np.uint8), k)
	n, lab, stats, _ = cv2.connectedComponentsWithStats(jointed, connectivity=8)
	proposals = []
	for i in range(1, n):
		# 膨胀只增不减：膨胀域面积不足 min_area 的，原始热像素必然也不足。
		# 靠这条预筛 + 只在域 bbox 内取像素，避免对每个连通域扫整张 4K
		# （实测 4K 下 149 个域要 3.0s/帧，其中过 min_area 的只有 15 个）。
		if stats[i, cv2.CC_STAT_AREA] < min_area:
			continue
		bx, by = int(stats[i, cv2.CC_STAT_LEFT]), int(stats[i, cv2.CC_STAT_TOP])
		bw, bh = int(stats[i, cv2.CC_STAT_WIDTH]), int(stats[i, cv2.CC_STAT_HEIGHT])
		comp = (lab[by:by + bh, bx:bx + bw] == i) & hot[by:by + bh, bx:bx + bw]
		ys, xs = np.nonzero(comp)
		area = int(xs.size)
		if area < min_area:
			continue
		xs, ys = xs + bx, ys + by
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

	# 碎片响应：目标运动响应被拆成 40/29/17/5 四块（实测 bird_20261206160457868_0103_342
	# 就是这个形态）。块间留 >MERGE_KERNEL 的间隔，膨胀不会把它们连成一个域。
	# 面积门 50 时最大的一块也不过关 => 整帧零提议 => 模型根本没跑。
	frag = np.zeros((1280, 1280, 3), np.uint8)
	frag[600:605, 600:608] = (0, 0, 255)   # 40 px
	frag[620:621, 600:629] = (0, 0, 255)   # 29 px
	frag[640:641, 600:617] = (0, 0, 255)   # 17 px
	frag[660:661, 600:605] = (0, 0, 255)   # 5 px
	tx, ty = 614, 630
	assert hot_proposals(frag, 60, 50) == [], '旧面积门本应把四块全滤掉'
	props = hot_proposals(frag, HOT_THRESH, MIN_AREA)
	assert len(props) >= 1, f'新面积门应放行碎片块，实得 {len(props)}'
	from anno_suggest import cluster_windows
	origins = cluster_windows(props, 1280, 1280, win=640, merge_dist=320.0)
	assert any(x <= tx < x + 640 and y <= ty < y + 640 for x, y in origins), \
		f'聚类窗未覆盖目标中心 {(tx, ty)}: {origins}'
	# 生产入口的默认门限必须与常量同源，否则推理与建库口径会分家
	import inspect
	import anno_suggest
	for fn, keys in ((hot_proposals, ('thresh', 'min_area')),
	                 (anno_suggest.crop_detect_suggestions, ('hot_thresh', 'min_area'))):
		sig = inspect.signature(fn).parameters
		assert sig[keys[0]].default == HOT_THRESH, (fn.__name__, keys[0])
		assert sig[keys[1]].default == MIN_AREA, (fn.__name__, keys[1])

	# 等价门：与"逐连通域扫全帧"的参考实现逐字段（含浮点 cx/cy）一致。
	# 快路径按 ROI 取像素 + 用膨胀域面积预筛，两者都不许改变输出。
	def _reference(img, thresh, min_area):
		h = img.max(axis=2) >= thresh
		if not h.any():
			return []
		j = cv2.dilate(h.astype(np.uint8), np.ones((MERGE_KERNEL, MERGE_KERNEL), np.uint8))
		m, lb = cv2.connectedComponents(j, connectivity=8)
		out = []
		for i in range(1, m):
			yy, xx = np.nonzero((lb == i) & h)
			a = int(xx.size)
			if a < min_area:
				continue
			out.append({'x': int(xx.min()), 'y': int(yy.min()),
			            'w': int(xx.max()) - int(xx.min()) + 1,
			            'h': int(yy.max()) - int(yy.min()) + 1,
			            'cx': float(xx.mean()), 'cy': float(yy.mean()), 'area': a})
		out.sort(key=lambda p: -p['area'])
		return out

	rng = np.random.default_rng(0)
	cases = [(img, 30, 8), (img, 60, 50)]
	# 多连通域 + 大量小于 min_area 的噪点：预筛路径必须与参考实现同样丢弃它们
	noisy = np.zeros((300, 400, 3), np.uint8)
	for _ in range(200):
		y, x = rng.integers(0, 298), rng.integers(0, 398)
		noisy[y:y + 2, x:x + 2] = (0, 200, 0)
	noisy[100:140, 50:120] = (255, 0, 0)
	noisy[200:260, 300:390] = (0, 0, 255)
	cases += [(noisy, 60, 50), (noisy, 30, 8)]
	for _ in range(5):
		f = (rng.random((120, 160, 3)) * 255).astype(np.uint8)
		f[rng.random((120, 160, 3)) < 0.97] = 0
		cases.append((f, 30, 8))
	for k, (im, th, ma) in enumerate(cases):
		assert hot_proposals(im, th, ma) == _reference(im, th, ma), f'case {k} 与参考实现不一致'
	print("ok")


def main():
	ap = argparse.ArgumentParser()
	ap.add_argument('--selftest', action='store_true')
	ap.add_argument('--image', help='motion jpg to demo on')
	ap.add_argument('--out', default=None, help='preview output jpg (numbered proposals)')
	ap.add_argument("--hot-thresh", type=int, default=HOT_THRESH)
	ap.add_argument("--min-area", type=int, default=MIN_AREA)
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
