#!/usr/bin/env python3
"""
Strip-fused pseudo-colour motion renderer (bitwise-identical to the inline
OpenCV chain in BehaveAI_classify_track.py / BehaveAI_annotation.py).

Why strips: every operator here is pixel-wise, so splitting the frame into
horizontal bands and running the FULL chain per band changes nothing
numerically, but the intermediates (diffs, tail buffers, colour planes) stay
in L2/L3 instead of ~280MB of main-memory traffic per 4K frame.

Usage:
	python3 motion_render.py --selftest
	from motion_render import MotionRenderer
	MotionRenderer(strategy, expA, expB, lum_weight, rgb_multipliers,
	               chromatic_tail_only, motion_threshold_gamma, strip_rows=256,
	               tail_red_bonus=0.0)
	motion_bgr = r.step(gray)   # gray: uint8 HW frame, stateful EMA inside

tail_red_bonus>0 adds bonus*max(0, d2-d1) to the red channel only: d2-d1 is
positive solely where the fast reference has forgotten but the slow one still
remembers, so the far tail brightens while the white head and near trail stay
byte-identical. Raising rgb_multipliers[0] instead tints the whole trail and
pushes red into saturation, collapsing distinct frame ages onto one value.
"""
import argparse
import concurrent.futures
import sys

import cv2
import numpy as np


def add_tail_bonus(red, d2, d1, gain):
	"""Single source of truth for the tail-only red lift, shared by all three
	render chains (this module, BehaveAI_annotation, Regenerate_annotations).

	d2-d1 is positive only where the fast reference has forgotten but the slow
	one still remembers, so the lift lands on the far tail; the white head and
	near trail stay byte-identical and red saturation does not grow.
	"""
	if not gain:
		return red
	return cv2.add(red, cv2.convertScaleAbs(cv2.subtract(d2, d1), alpha=float(gain)))


class MotionRenderer:
	"""Stateful holder of prev_frames[3] (grayscale EMAs), same semantics as the
	annotation/batch chain. step() must be called once per sampled frame.

	parallel>1 dispatches strip chains to a thread pool with cv2 threads pinned to 1
	(cv2 releases the GIL). Every pixel still runs through the exact same OpenCV
	kernels, so output stays bitwise identical to the inline chain."""

	def __init__(self, strategy='exponential', expA=0.7, expB=0.85, lum_weight=0.0,
	             rgb_multipliers=(6.0, 6.0, 6.0), chromatic_tail_only=True,
	             motion_threshold_gamma=0.0, strip_rows=256, parallel=0,
	             tail_red_bonus=0.0):
		self.strategy = strategy
		self.expA = float(expA)
		self.expB = float(expB)
		self.expA2 = 1.0 - self.expA
		self.expB2 = 1.0 - self.expB
		self.lw = float(lum_weight)
		self.mul = [float(x) for x in rgb_multipliers]
		self.tail_only = chromatic_tail_only
		self.gamma = float(motion_threshold_gamma)
		self.tb_gain = float(tail_red_bonus)
		self.strip = int(strip_rows)
		self.parallel = int(parallel)
		self.pool = None
		self.prev = None  # list of 3 gray buffers (rows are views; full arrays kept)

	def reset(self):
		self.prev = None

	def _strip_job(self, gray, out, p0, p1, p2, y):
		s = slice(y, min(y + self.strip, gray.shape[0]))
		gr = gray[s]
		d0 = cv2.absdiff(p0[s], gr)
		d1 = cv2.absdiff(p1[s], gr)
		d2 = cv2.absdiff(p2[s], gr)
		exp = self.strategy == 'exponential'
		tail = self.tail_only
		lw, g, m = self.lw, self.gamma, self.mul
		# sequential rotation must read PRE-update buffers: snapshot before overwriting p0
		old0, old1 = (None, None) if exp else (p0[s].copy(), p1[s].copy())
		p0[s] = gr
		if exp:
			new1 = cv2.addWeighted(p1[s], self.expA, gr, self.expA2, 0.0)
			new2 = cv2.addWeighted(p2[s], self.expB, gr, self.expB2, 0.0)
			p1[s] = new1
			p2[s] = new2
		else:
			p2[s] = old1
			p1[s] = old0
		if tail:
			tb = cv2.subtract(d0, d1)
			tr = cv2.subtract(d2, d1)
			tg = cv2.subtract(d1, d0)
			blue = cv2.addWeighted(gr, lw, tb, m[2], g)
			green = cv2.addWeighted(gr, lw, tg, m[1], g)
			red = cv2.addWeighted(gr, lw, tr, m[0], g)
		else:
			blue = cv2.addWeighted(gr, lw, d0, m[2], g)
			green = cv2.addWeighted(gr, lw, d1, m[1], g)
			red = cv2.addWeighted(gr, lw, d2, m[0], g)
		if self.tb_gain:
			# d2-d1 只在快参考已遗忘、慢参考仍记得的旧段为正，故只提尾端不动白头
			red = add_tail_bonus(red, d2, d1, self.tb_gain)
		cv2.merge((blue, green, red), dst=out[s])

	def step(self, gray):
		"""gray: uint8 (H,W). Returns motion BGR uint8 (H,W,3)."""
		H, W = gray.shape
		if self.prev is None:
			self.prev = [gray.copy() for _ in range(3)]
			return np.zeros((H, W, 3), np.uint8)  # matches caller's "first frame" guard
		out = np.empty((H, W, 3), np.uint8)
		p0, p1, p2 = self.prev
		offs = list(range(0, H, self.strip))
		if self.parallel > 1:
			prev_threads = cv2.getNumThreads()
			cv2.setNumThreads(1)
			if self.pool is None:
				from concurrent.futures import ThreadPoolExecutor
				self.pool = concurrent.futures.ThreadPoolExecutor(max_workers=self.parallel)
			futures = [self.pool.submit(self._strip_job, gray, out, p0, p1, p2, y) for y in offs]
			for fu in futures:
				fu.result()
			cv2.setNumThreads(prev_threads)
		else:
			for y in offs:
				self._strip_job(gray, out, p0, p1, p2, y)
		return out


def _reference(gray_seq, strategy, expA, expB, lum_weight, mul, tail, gamma, tb_gain=0.0):
	"""The original inline chain, kept as the bitwise oracle."""
	prev = None
	out = []
	for gray in gray_seq:
		if prev is None:
			prev = [gray.copy() for _ in range(3)]
			out.append(np.zeros((*gray.shape, 3), np.uint8))
			continue
		diffs = [cv2.absdiff(prev[j], gray) for j in range(3)]
		if strategy == 'exponential':
			prev[0] = gray
			prev[1] = cv2.addWeighted(prev[1], expA, gray, 1 - expA, 0)
			prev[2] = cv2.addWeighted(prev[2], expB, gray, 1 - expB, 0)
		else:
			prev[2] = prev[1]
			prev[1] = prev[0]
			prev[0] = gray
		if tail:
			tb = cv2.subtract(diffs[0], diffs[1])
			tr = cv2.subtract(diffs[2], diffs[1])
			tg = cv2.subtract(diffs[1], diffs[0])
			b = cv2.addWeighted(gray, lum_weight, tb, mul[2], gamma)
			g2 = cv2.addWeighted(gray, lum_weight, tg, mul[1], gamma)
			r = cv2.addWeighted(gray, lum_weight, tr, mul[0], gamma)
		else:
			b = cv2.addWeighted(gray, lum_weight, diffs[0], mul[2], gamma)
			g2 = cv2.addWeighted(gray, lum_weight, diffs[1], mul[1], gamma)
			r = cv2.addWeighted(gray, lum_weight, diffs[2], mul[0], gamma)
		if tb_gain:
			r = add_tail_bonus(r, diffs[2], diffs[1], tb_gain)
		out.append(cv2.merge((b, g2, r)).astype(np.uint8))
	return out


def _tail_bonus_fixture():
	"""移动点目标：每帧右移 9px、半径 4、亮度 220，背景 0。头在 x=227。"""
	seq = []
	for i in range(24):
		g = np.zeros((256, 256), np.uint8)
		cv2.circle(g, (20 + i * 9, 128), 4, 220, -1)
		seq.append(g)
	return seq


def _selftest_tail_bonus():
	"""尾端定向加亮：红 = 原红 + bonus*max(0, d2-d1)。

	不变量而非硬编码计数：蓝绿不动、白头保住、改动只落在快参考已遗忘的旧段、
	只变亮不变暗、红饱和像素不增（饱和会把不同帧龄压成同值，损失帧龄分辨力）。
	"""
	seq = _tail_bonus_fixture()

	def run(bonus, mul=(6.0, 6.0, 6.0), **kw):
		r = MotionRenderer(strategy='exponential', expA=0.7, expB=0.85, lum_weight=0.0,
		                   rgb_multipliers=mul, chromatic_tail_only=False,
		                   motion_threshold_gamma=0.0, tail_red_bonus=bonus, **kw)
		out = None
		for g in seq:
			out = r.step(g)
		return out

	base = run(0.0)
	got = run(12.0)
	# mul=(1,1,1) 且 lw=gamma=0 时绿通道就是 d1，用它界定"近段"
	d1 = run(0.0, mul=(1.0, 1.0, 1.0))[:, :, 1]
	assert np.array_equal(got[:, :, 0], base[:, :, 0]), '蓝通道被改动'
	assert np.array_equal(got[:, :, 1], base[:, :, 1]), '绿通道被改动'
	wb = int((base.min(axis=2) >= 200).sum())
	wg = int((got.min(axis=2) >= 200).sum())
	assert wb > 0 and wb == wg, f'白头像素数变了 {wb} -> {wg}'
	ch = np.any(got != base, axis=2)
	assert ch.any(), '尾端没有任何像素变亮'
	assert int(d1[ch].max()) <= 16, f'改动越界到近段: d1 max {int(d1[ch].max())}'
	assert (got[:, :, 2][ch] > base[:, :, 2][ch]).all(), '有像素变暗'
	sb = int((base[:, :, 2] == 255).sum())
	sg = int((got[:, :, 2] == 255).sum())
	assert sb == sg, f'红饱和像素增加 {sb} -> {sg}'
	# bonus=0 必须与不传该参数的旧行为逐位相同
	old = MotionRenderer(strategy='exponential', expA=0.7, expB=0.85, lum_weight=0.0,
	                     rgb_multipliers=(6.0, 6.0, 6.0), chromatic_tail_only=False,
	                     motion_threshold_gamma=0.0)
	oo = None
	for g in seq:
		oo = old.step(g)
	assert np.array_equal(oo, base), 'bonus=0 改变了原行为'


def _selftest():
	rng = np.random.default_rng(7)
	seqs = [
		# hard fixture: saturated edges + near-zero frames exercise saturation paths
		[rng.integers(0, 256, (600, 900), np.uint8) for _ in range(6)],
		[np.clip(rng.normal(30, 60, (300, 400)), 0, 255).astype(np.uint8) for _ in range(5)],
		[np.full((120, 130), 255, np.uint8), np.zeros((120, 130), np.uint8),
		 np.full((120, 130), 128, np.uint8), np.full((120, 130), 200, np.uint8)],
	]
	params = [
		dict(strategy='exponential', expA=0.7, expB=0.85, lum_weight=0.0, mul=(6, 6, 6), tail=True, gamma=0.0),
		dict(strategy='exponential', expA=0.5, expB=0.7, lum_weight=0.5, mul=(4.0, 4.0, 4.0), tail=False, gamma=-10.0, tb=12.0),
		dict(strategy='sequential', expA=0.3, expB=0.9, lum_weight=0.2, mul=(6, 3, 8), tail=True, gamma=-30.0, tb=24.0),
	]
	for seq in seqs:
		for p in params:
			ref = _reference(seq, p['strategy'], p['expA'], p['expB'], p['lum_weight'],
			                 p['mul'], p['tail'], p['gamma'], p.get('tb', 0.0))
			r = MotionRenderer(p['strategy'], p['expA'], p['expB'], p['lum_weight'],
			                   p['mul'], p['tail'], p['gamma'], strip_rows=128,
			                   tail_red_bonus=p.get('tb', 0.0))
			for gray, want in zip(seq, ref):
				got = r.step(gray)
				assert np.array_equal(got, want), f"strip fusion not bitwise equal: {p}"
	_selftest_tail_bonus()
	print("ok")


def _bench(path, n=60, strip=256):
	cap = cv2.VideoCapture(path)
	grays = []
	while len(grays) < n + 1:
		ret, fr = cap.read()
		if not ret:
			break
		grays.append(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY))
	cap.release()
	r_old = MotionRenderer(strip_rows=10 ** 9)  # 1 giant strip == original pass behaviour
	r_new = MotionRenderer(strip_rows=strip)
	import time
	out_old = [r_old.step(g) for g in grays]
	out_new = [r_new.step(g) for g in grays]
	equal = all(np.array_equal(a, b) for a, b in zip(out_old[1:], out_new[1:]))
	t0 = time.perf_counter(); [r_old.step(g) for g in grays]; t_old = (time.perf_counter() - t0) / (n + 1) * 1000
	t0 = time.perf_counter(); [r_new.step(g) for g in grays]; t_new = (time.perf_counter() - t0) / (n + 1) * 1000
	print(f"{grays[0].shape[1]}x{grays[0].shape[0]} n={n} bitwise_equal={equal}")
	print(f"full-frame passes: {t_old:.1f} ms/frame | strips({strip}): {t_new:.1f} ms/frame -> {t_old/t_new:.2f}x")


if __name__ == '__main__':
	ap = argparse.ArgumentParser()
	ap.add_argument('--selftest', action='store_true')
	ap.add_argument('--bench', help='real video path for timing/A-B')
	ap.add_argument('--strip', type=int, default=256)
	args = ap.parse_args()
	if args.selftest:
		sys.exit(_selftest())
	if args.bench:
		sys.exit(_bench(args.bench, strip=args.strip))
	ap.error('need --selftest or --bench')
