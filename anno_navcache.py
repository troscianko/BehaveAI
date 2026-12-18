#!/usr/bin/env python3
"""Annotate 已访问帧的渲染结果缓存（方向键来回切帧免解码免渲染）。

为什么只做缓存、不做顺序取帧提速（2026-12-18 实测后用户裁决）：
这批 4K mp4 的 `cap.set(CAP_PROP_POS_FRAMES, n)` 在后段永久偏 −1
（≤~1500 为 0，≥~1520 恒 −1，单次跳变、非周期性）。半帧时间戳补偿在
1520/2000/2959 对但在 1500 变 +1，`FRAMES+1` 后段对前段 +1 —— 没有公式跨边界都成立。
从 seek 锚点顺序前进虽快（~850ms vs ~2000ms），但跨越 ~1536 后与"重新 seek"
永久差一帧（81 帧连续对拍 25 帧不一致且此后全不一致），做不到保真。
完全不 seek 则跳转要 15s(grab)/37s(read) 到第 2000 帧。
故本次只缓存已访问帧：**帧语义完全不变**，来回切帧瞬时。

Usage: python3 anno_navcache.py --selftest
"""
import argparse
import sys
from collections import OrderedDict


class NavCache:
	"""LRU。只存背景图与 raw_buf，不存 boxes，故标注编辑不会污染缓存。
	maxsize<=0 即关闭。

	存数组引用而非拷贝：调用方须保证不就地改写它们
	（已核 padded_crop 与 load_labels_and_masks_for_item 都只读入参）。
	"""

	def __init__(self, maxsize):
		self.maxsize = int(maxsize)
		self.d = OrderedDict()

	def get(self, key):
		v = self.d.get(key)
		if v is not None:
			self.d.move_to_end(key)
		return v

	def put(self, key, val):
		if self.maxsize <= 0:
			return
		self.d[key] = val
		self.d.move_to_end(key)
		while len(self.d) > self.maxsize:
			self.d.popitem(last=False)

	def clear(self):
		self.d.clear()

	def __len__(self):
		return len(self.d)


def _selftest():
	img = list(range(12))  # 用可辨识对象验证"存引用不拷贝"
	c = NavCache(3)
	assert c.get(1) is None
	for k in (1, 2, 3):
		c.put(k, (img, k))
	assert len(c) == 3
	assert c.get(1)[0] is img, '应存引用而非拷贝'
	c.put(4, (img, 4))  # 1 刚被访问，淘汰的应是 2
	assert len(c) == 3 and c.get(2) is None and c.get(1) is not None
	assert c.get(3) is not None and c.get(4) is not None
	c.put(1, (img, 99))  # 同键覆盖，不增长
	assert c.get(1)[1] == 99 and len(c) == 3
	c.clear()
	assert len(c) == 0
	off = NavCache(0)
	off.put(1, (img, 1))
	assert len(off) == 0 and off.get(1) is None
	# 不同帧号不得串味
	c2 = NavCache(2)
	c2.put(100, ('a',))
	c2.put(200, ('b',))
	assert c2.get(100) == ('a',) and c2.get(200) == ('b',)
	assert c2.get(300) is None
	print('ok')
	return 0


if __name__ == '__main__':
	ap = argparse.ArgumentParser()
	ap.add_argument('--selftest', action='store_true')
	a = ap.parse_args()
	if a.selftest:
		sys.exit(_selftest())
	ap.error('--selftest')