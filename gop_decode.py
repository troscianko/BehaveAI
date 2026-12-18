#!/usr/bin/env python3
"""GOP 级解码缓存 + PTS 真索引（只读探测工具）。

背景（docs/plans/2026-12-18-gop-decode-cache-plan.md §3.2）：
  - cv2 set(POS_FRAMES, n) 在本机落在 n-1，且偏移随帧号变化，不可作真索引；
  - cap.get(POS_MSEC)（读后）是刚读出的帧相对起始 PTS 的毫秒值，可查表得真帧号；
  - set(POS_MSEC, 关键帧相对 PTS) 精确落在该关键帧，整 GOP 与顺序解码逐位一致。

本文件不写 projects/，探测结果只缓存到 ~/.cache/behaveai/gop_probe/。

Usage:
  python3 gop_decode.py --selftest
  python3 gop_decode.py --probe-video VIDEO --ini INI [--seek-frame N] [--check-gop]
  python3 gop_decode.py --check-all --ini INI [--points N] [--verbose]
"""
import argparse
import bisect
import hashlib
import json
import os
import subprocess
import sys
from collections import OrderedDict

import cv2

FFPROBE = 'ffprobe'
CACHE_DIR = os.path.join(os.environ.get('XDG_CACHE_HOME', os.path.expanduser('~/.cache')),
                         'behaveai', 'gop_probe')


class GopDecodeError(RuntimeError):
	pass


def _md5(arr):
	return hashlib.md5(arr.tobytes()).hexdigest()


def seek_candidates(pts_ms, k):
	"""关键帧 PTS 的 seek 候选，按优先级排列；调用方用落点校验挑正确的那个。

	实测两种相反行为：drone500 关键帧 1525 精确 PTS 会解出 1526（需 −1 ms）；
	bird_0101 关键帧 150 必须用精确 PTS（−1 ms 落到 149）。不能固定偏移。
	帧间隔≥39 ms，±1 ms 不会越过相邻帧。
	"""
	if k == 0 or pts_ms <= 0:
		return [0.0]
	return [float(pts_ms), float(pts_ms) - 1.0, float(pts_ms) + 1.0]


def seek_to_frame(cap, pts_index, pts_ms, k):
	"""seek 并校验首帧真索引 == k；返回 (ok, frame)。"""
	for ms in seek_candidates(pts_ms, k):
		if not cap.set(cv2.CAP_PROP_POS_MSEC, ms):
			continue
		ok, fr = cap.read()
		if not ok:
			continue
		try:
			got = pts_index.from_msec(cap.get(cv2.CAP_PROP_POS_MSEC))
		except LookupError:
			continue
		if got == k:
			return True, fr
	return False, None


def _run(cmd):
	return subprocess.run(cmd, capture_output=True, text=True)


DECODE_ERR_PATTERNS = ('Could not find ref', 'Error constructing the frame RPS',
                       'cu_qp_delta', 'Invalid NAL', 'corrupt')


def check_decode_errors(path):
	"""用 OpenCV（与生产同源）全解码一遍并抓 C 层 stderr。

	不能用 `ffmpeg -v error -f null -`：实测对 bird_0101 报 0 条，
	而 OpenCV 内置解码器会报 RPS/POC 错误。坏流的 seek 解码与顺序解码不逐位
	一致，必须据此整支禁用 GOP 快路径（计划 §8.3）。
	"""
	def decode():
		cap = cv2.VideoCapture(path)
		n = 0
		while True:
			ok, _ = cap.read()
			if not ok:
				break
			n += 1
		cap.release()
		return n

	_, text = _capture_fd2(decode)
	return _decode_error_lines(text)


def _decode_error_lines(text):
	return [l for l in text.splitlines() if any(p in l for p in DECODE_ERR_PATTERNS)]


# -----------------------
# 探测：ffprobe packet 层（无需解码，显示序排序后即帧序）
# -----------------------

class VideoIndex:
	def __init__(self, path, stat, stream, packets, err_lines):
		self.path = path
		self.size = stat.st_size
		self.mtime_ns = stat.st_mtime_ns
		self.codec = stream.get('codec_name')
		self.pix_fmt = stream.get('pix_fmt')
		self.width = int(stream.get('width', 0) or 0)
		self.height = int(stream.get('height', 0) or 0)
		self.avg_fps = stream.get('avg_frame_rate')
		self.start_time = float(stream.get('start_time', 0) or 0)
		self.container_frames = int(stream.get('nb_frames', 0) or 0)
		order = sorted(range(len(packets)), key=lambda i: packets[i][0])
		# 不取整：PTS 落在毫秒边界外时，取整后的 seek 目标可能越过关键帧落到下一帧
		self.pts_ms = [(packets[i][0] - self.start_time) * 1000.0 for i in order]
		self.keyframes = [pos for pos, i in enumerate(order) if packets[i][1]]
		self.errors = err_lines
		self.decode_errors = []
		self.suspect = bool(err_lines) or (
			self.container_frames > 0 and self.container_frames != len(self.pts_ms))

	@property
	def n_frames(self):
		return len(self.pts_ms)

	def gop_sizes(self):
		ks = self.keyframes
		out = [ks[i + 1] - ks[i] for i in range(len(ks) - 1)]
		if ks and self.n_frames > ks[-1]:
			out.append(self.n_frames - ks[-1])
		return out

	def to_dict(self):
		return self.__dict__.copy()

	@classmethod
	def from_dict(cls, d):
		obj = cls.__new__(cls)
		obj.__dict__.update(d)
		return obj


def probe_video(path, use_cache=True, check_errors=False):
	path = os.path.abspath(path)
	st = os.stat(path)
	key = (f'{hashlib.sha1(os.path.realpath(path).encode()).hexdigest()[:16]}_'
	       f'{st.st_size}_{st.st_mtime_ns}_v2')
	cache_path = os.path.join(CACHE_DIR, key + '.json')
	if use_cache and os.path.exists(cache_path):
		with open(cache_path, encoding='utf-8') as f:
			vi = VideoIndex.from_dict(json.load(f))
		vi.__dict__.setdefault('decode_errors', [])
		if not check_errors or 'decode_errors' in vi.__dict__:
			return vi
		vi.decode_errors = check_decode_errors(path)
		vi.suspect = vi.suspect or bool(vi.decode_errors)
		with open(cache_path, 'w', encoding='utf-8') as f:
			json.dump(vi.to_dict(), f)
		return vi

	stream_r = _run([FFPROBE, '-v', 'error', '-select_streams', 'v:0',
	                 '-show_entries',
	                 'stream=codec_name,pix_fmt,width,height,avg_frame_rate,nb_frames,start_time',
	                 '-of', 'default=nw=1', path])
	stream = {}
	for line in stream_r.stdout.splitlines():
		if '=' in line:
			k, v = line.split('=', 1)
			stream[k] = v
	pk_r = _run([FFPROBE, '-v', 'error', '-select_streams', 'v:0',
	             '-show_entries', 'packet=pts_time,flags', '-of', 'csv=p=0', path])
	packets = []
	missing_pts = 0
	for line in pk_r.stdout.splitlines():
		parts = line.strip().split(',')
		if len(parts) < 2:
			continue
		try:
			pts = float(parts[0])
		except ValueError:
			missing_pts += 1
			continue
		packets.append((pts, 'K' in parts[1]))
	err_lines = [l for l in (pk_r.stderr + stream_r.stderr).splitlines() if l.strip()]
	if missing_pts:
		err_lines.append(f'{missing_pts} 个 packet 缺 pts_time，无法建真索引')
	if not packets:
		raise GopDecodeError(f'{path}: 没有可用的视频 packet')
	vi = VideoIndex(path, st, stream, packets, err_lines)
	if check_errors:
		vi.decode_errors = check_decode_errors(path)
		vi.suspect = vi.suspect or bool(vi.decode_errors)
	if use_cache:
		os.makedirs(CACHE_DIR, exist_ok=True)
		with open(cache_path, 'w', encoding='utf-8') as f:
			json.dump(vi.to_dict(), f)
	return vi


# -----------------------
# PTS -> 帧号
# -----------------------

class PtsIndex:
	def __init__(self, pts_ms):
		self.pts = list(pts_ms)

	def from_msec(self, ms, tol=25.0):
		i = bisect.bisect_left(self.pts, ms)
		cands = [j for j in (i - 1, i) if 0 <= j < len(self.pts)]
		if not cands:
			raise LookupError(f'POS_MSEC {ms} 超出 PTS 表')
		j = min(cands, key=lambda x: abs(self.pts[x] - ms))
		if abs(self.pts[j] - ms) > tol:
			raise LookupError(f'POS_MSEC {ms} 距最近 PTS {self.pts[j]} 超过 {tol} ms')
		return j


# -----------------------
# GOP 解码缓存
# -----------------------

class GopFrameCache:
	"""按关键帧 PTS 定位并解码整 GOP，保留最近 keep 个 GOP。"""

	def __init__(self, index, scale_factor=1.0, keep=2):
		self.index = index
		self.pts_index = PtsIndex(index.pts_ms)
		self.kf = index.keyframes
		self.scale = float(scale_factor)
		self.keep = keep
		self._cap = None
		self._gops = OrderedDict()
		self.loads = 0
		self.seeks = 0

	def _gop_of(self, i):
		g = bisect.bisect_right(self.kf, i) - 1
		if g < 0:
			raise GopDecodeError(f'帧 {i} 之前没有关键帧')
		return g

	def get(self, i):
		if i < 0 or i >= self.index.n_frames:
			return None
		g = self._gop_of(i)
		if g not in self._gops:
			self._load_gop(g)
		return self._gops[g].get(i)

	def _load_gop(self, g):
		k = self.kf[g]
		k2 = self.kf[g + 1] if g + 1 < len(self.kf) else self.index.n_frames
		if self._cap is None:
			self._cap = cv2.VideoCapture(self.index.path)
			if not self._cap.isOpened():
				raise GopDecodeError(f'无法打开 {self.index.path}')
		ok, fr = seek_to_frame(self._cap, self.pts_index, self.index.pts_ms[k], k)
		self.seeks += 1
		if not ok:
			raise GopDecodeError(f'关键帧 {k} PTS {self.index.pts_ms[k]} 无法稳定落点')
		frames = {}
		for j in range(k2 - k):
			if j > 0:
				ok, fr = self._cap.read()
				if not ok:
					break
				ms = self._cap.get(cv2.CAP_PROP_POS_MSEC)
				try:
					got = self.pts_index.from_msec(ms)
				except LookupError as e:
					raise GopDecodeError(f'GOP@{k} 第 {j} 帧 PTS 无法查表: {e}') from e
				if got != k + j:
					raise GopDecodeError(
						f'GOP@{k} 第 {j} 帧落点错位: POS_MSEC {ms} -> 帧 {got}，应为 {k + j}')
			if self.scale != 1.0:
				fr = cv2.resize(fr, None, fx=self.scale, fy=self.scale)
			frames[k + j] = fr
		self.loads += 1
		self._gops[g] = frames
		self._gops.move_to_end(g)
		while len(self._gops) > self.keep:
			self._gops.popitem(last=False)

	def collect_window(self, target, params):
		"""与 Regenerate_annotations._collect_window 同语义：末帧应为 target。"""
		step = params['frame_skip'] + 1
		base = params.get('base_frame_window', 4)
		start = max(0, int(target - (base - 1) * step))
		out = []
		for k in range(base):
			i = start + k * step
			if i >= self.index.n_frames:
				break
			f = self.get(i)
			if f is None:
				break
			out.append(f)
		return out

	def release(self):
		if self._cap is not None:
			self._cap.release()
			self._cap = None
		self._gops.clear()


# -----------------------
# 采样点
# -----------------------

def sample_targets(vi, params, extra=()):
	"""每支视频 ≥9 点：GOP 边界 k-1/k/k+1、>=1881 后段、首尾。"""
	step = params['frame_skip'] + 1
	lo = (params.get('base_frame_window', 4) - 1) * step
	nf = vi.n_frames
	if nf <= lo:
		return sorted(set(t for t in extra if 0 <= t < nf))
	picks = set(t for t in extra if lo <= t < nf)
	kfs = [k for k in vi.keyframes if lo <= k < nf]
	if kfs:
		picks.add(max(lo, kfs[0] - 1))
		for frac in (0.05, 0.33, 0.6, 0.85):
			k = kfs[min(len(kfs) - 1, int(frac * (len(kfs) - 1)))]
			for d in (-1, 0, 1):
				if lo <= k + d < nf:
					picks.add(k + d)
	for t in (lo, 1881, 1882, nf - 2, nf - 1):
		if lo <= t < nf:
			picks.add(t)
	return sorted(picks)


# -----------------------
# T1 seek 探测
# -----------------------

def seek_probe(vi, seek_frame):
	print('## T1 seek 探测（顺序解码为基准，不用 seek）')
	cap = cv2.VideoCapture(vi.path)
	hs = {}
	i = 0
	while i <= seek_frame + 1:
		ok, fr = cap.read()
		if not ok:
			break
		if i >= seek_frame - 1:
			hs[i] = _md5(fr)
		i += 1
	print(f'  顺序解码到帧 {i - 1}（用于判定落点）')
	cap.release()
	for n in (seek_frame, seek_frame + 1):
		cap = cv2.VideoCapture(vi.path)
		ok_seek = cap.set(cv2.CAP_PROP_POS_FRAMES, n)
		ok, fr = cap.read()
		ms = cap.get(cv2.CAP_PROP_POS_MSEC)
		cap.release()
		if not ok:
			print(f'  set(POS_FRAMES, {n}) -> 读取失败 (seek={ok_seek})')
			continue
		h = _md5(fr)
		landed = [k for k, v in hs.items() if v == h]
		try:
			idx = PtsIndex(vi.pts_ms).from_msec(ms)
		except LookupError as e:
			idx = f'查表失败({e})'
		print(f'  set(POS_FRAMES, {n}) -> 首帧 {landed}  POS_MSEC {ms:.1f} '
		      f'(+start {ms / 1000 + vi.start_time:.3f}s)  PtsIndex={idx}')


def raw_y_probe(vi, frame):
	"""验证 CONVERT_RGB=0 的 Y 与 cvtColor(BGR2GRAY) 是否逐位相等（T5 前置）。"""
	pi = PtsIndex(vi.pts_ms)
	cap = cv2.VideoCapture()
	cap.open(vi.path, cv2.CAP_FFMPEG, [cv2.CAP_PROP_CONVERT_RGB, 0])
	if not cap.isOpened():
		cap = cv2.VideoCapture(vi.path)
		cap.set(cv2.CAP_PROP_CONVERT_RGB, 0)
	if not cap.isOpened():
		print('## YUV 探测: 无法打开')
		return
	ok, y = seek_to_frame(cap, pi, vi.pts_ms[frame], frame)
	cap.release()
	cap = cv2.VideoCapture(vi.path)
	ok2, bgr = seek_to_frame(cap, pi, vi.pts_ms[frame], frame)
	cap.release()
	if not ok or not ok2:
		print('## YUV 探测: 读帧失败')
		return
	gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr
	import numpy as np
	d = cv2.absdiff(y, gray)
	print(f'## YUV 探测 @帧 {frame}: raw shape {y.shape} dtype {y.dtype}; '
	      f'Y==BGR2GRAY {bool((d == 0).all())} MAD {d.mean():.2f} max {int(d.max())}')


# -----------------------
# T2 逐位对拍
# -----------------------

def _check_video(video, params, extra=(), verbose=False):
	import Regenerate_annotations as R
	vi = probe_video(video)
	targets = sample_targets(vi, params, extra)
	cache = GopFrameCache(vi, params.get('scale_factor', 1.0))
	R._seq_close_all()
	short = 0
	ok = True
	try:
		for t in targets:
			ref, _ = R._collect_window(video, t, params)
			if not ref:
				print(f'  FAIL {os.path.basename(video)} 目标 {t}: 顺序路径取窗失败')
				ok = False
				break
			try:
				got = cache.collect_window(t, params)
			except GopDecodeError as e:
				print(f'  FAIL {os.path.basename(video)} 目标 {t}: {e}')
				ok = False
				break
			n = min(len(ref), len(got))
			mism = [k for k in range(n) if _md5(ref[k]) != _md5(got[k])]
			if len(ref) != len(got) or mism:
				base = max(0, t - (params.get('base_frame_window', 4) - 1) * (params['frame_skip'] + 1))
				detail = '窗口长度' if len(ref) != len(got) else f'首个不符帧 {base + mism[0]}'
				print(f'  FAIL {os.path.basename(video)} 目标 {t}: {detail} '
				      f'(ref {len(ref)} 帧 / gop {len(got)} 帧, md5 '
				      f'{_md5(ref[mism[0]])[:12] if mism else "-"} vs '
				      f'{_md5(got[mism[0]])[:12] if mism else "-"})')
				ok = False
				break
			if len(ref) < params.get('base_frame_window', 4):
				short += 1
			if verbose:
				print(f'    t={t} window={len(got)} ok')
	finally:
		cache.release()
		R._seq_close_all()
	return vi, targets, ok, short


def _audit_targets(ini_dir, video, audit_tsv):
	"""坏流兜底：读回该视频在审计表里的所有标注帧（产物实际用到的 target）。"""
	import csv
	from Regenerate_annotations import load_config
	params, _ = load_config(os.path.join(ini_dir, 'BehaveAI_settings.ini'))
	stem = os.path.splitext(os.path.basename(video))[0]
	prefix = params['video_aliases'].get(stem, stem)
	out = []
	with open(audit_tsv, newline='', encoding='utf-8') as f:
		r = csv.reader(f, delimiter='\t')
		next(r, None)
		for row in r:
			if len(row) < 5 or row[0] != prefix:
				continue
			n = int(row[2])
			out.append(n - 1 if row[4] == 'off-1' else n)
	return sorted(set(out))


def _check_seq_stable(video, params, targets):
	"""坏流兜底路径自洽：两次独立顺序解码的窗口逐位一致。"""
	import Regenerate_annotations as R

	def once():
		R._seq_close_all()
		out = {}
		for t in targets:
			win, _ = R._collect_window(video, t, params)
			out[t] = [_md5(f) for f in win] if win else []
		R._seq_close_all()
		return out

	a, b = once(), once()
	bad = [t for t in targets if not a[t] or a[t] != b[t]]
	return f'ok ({len(targets)} 帧两次顺序解码一致)' if not bad else f'FAIL {bad[:5]}'


def _capture_fd2(fn):
	"""把 C 层 stderr（OpenCV/FFmpeg 解码告警）抓回来，不污染判定输出。"""
	import tempfile
	sys.stdout.flush()
	saved = os.dup(2)
	tmp = tempfile.TemporaryFile()
	os.dup2(tmp.fileno(), 2)
	try:
		out = fn()
	finally:
		os.dup2(saved, 2)
		os.close(saved)
		tmp.seek(0)
		text = tmp.read().decode('utf-8', 'replace')
		tmp.close()
	return out, text


def check_all(ini, verbose, audit_stems, limit=0, only=()):
	import video_alias
	import Regenerate_annotations as R
	ini = os.path.abspath(ini)
	ini_dir = os.path.dirname(ini)
	params, clips_dir = R.load_config(ini)
	audit_tsv = os.path.join(ini_dir, 'frame_align_audit.tsv')
	rev = video_alias.reverse_aliases(params['video_aliases'])
	prefixes = set()
	with open(audit_tsv, newline='', encoding='utf-8') as f:
		import csv
		r = csv.reader(f, delimiter='\t')
		next(r, None)
		for row in r:
			prefixes.add(row[0])
	exts = ['.mp4', '.avi', '.mov', '.mkv', '.MP4']
	videos = []
	for p in sorted(prefixes):
		stem = rev.get(p, p)
		for ext in exts:
			vp = os.path.join(clips_dir, stem + ext)
			if os.path.exists(vp):
				videos.append(vp)
				break
	print(f'# T2 逐位对拍：{len(videos)} 支视频（审计表 {len(prefixes)} 个 GT 前缀），'
	      f'base_N={params.get("base_frame_window")} step={params["frame_skip"] + 1}')
	if only:
		videos = [v for v in videos if os.path.splitext(os.path.basename(v))[0] in only]
		print(f'# --only {sorted(only)}')
	if limit:
		videos = videos[:limit]
		print(f'# --limit {limit}')
	bad = fallback = 0
	for n, video in enumerate(videos, 1):
		stem = os.path.splitext(os.path.basename(video))[0]
		extra = _audit_targets(ini_dir, video, audit_tsv) if stem in audit_stems else ()
		t0 = __import__('time').time()
		(vi, targets, ok, short), err_text = _capture_fd2(
			lambda: _check_video(video, params, extra, verbose))
		dt = __import__('time').time() - t0
		errs = _decode_error_lines(err_text)
		if not ok and not errs:
			# 失败点可能早于首个解码报错；整支解码确认后再判 FAIL / fallback
			errs = check_decode_errors(video)
			if errs:
				vi.decode_errors = errs
		vi.suspect = vi.suspect or bool(errs)
		if errs:
			status = 'fallback'
			fallback += 1
		else:
			status = 'ok' if ok else 'FAIL'
		gop = ','.join(map(str, sorted(set(vi.gop_sizes()))))
		print(f'[{n:2d}/{len(videos)}] {os.path.basename(video)}: pkt={vi.n_frames} '
		      f'container={vi.container_frames} kf={len(vi.keyframes)} gop={gop} '
		      f'suspect={vi.suspect} points={len(targets)} short={short} '
		      f'{status} ({dt:.0f}s)')
		if errs:
			print(f'  解码器报错 {len(errs)} 条 → 整支禁用 GOP 快路径，顺序兜底。例：')
			for line in errs[:3]:
				print('    ' + line)
			if extra:
				stable, _ = _capture_fd2(lambda: _check_seq_stable(video, params, extra))
				print('  兜底自洽: ' + stable)
			continue
		if status == 'FAIL':
			bad += 1
			print('第一个无法解释的失败即停。')
			break
	print('ok' if bad == 0 else f'FAIL: {bad} 支视频', end='')
	print(f'（其中 fallback {fallback} 支）' if fallback else '')
	return 0 if bad == 0 else 1


# -----------------------
# selftest
# -----------------------

def _selftest():
	import tempfile
	import numpy as np
	d = tempfile.mkdtemp(prefix='gop_selftest_')
	vp = os.path.join(d, 'g.avi')
	vw = cv2.VideoWriter(vp, cv2.VideoWriter_fourcc(*'MJPG'), 10, (160, 120))
	for i in range(90):
		fr = np.full((120, 160, 3), (i * 7) % 256, np.uint8)
		fr[0, 0] = (i, (i * 3) % 256, (i * 5) % 256)
		vw.write(fr)
	vw.release()

	vi = probe_video(vp, use_cache=False)
	assert vi.n_frames == 90, vi.n_frames
	assert vi.keyframes and vi.keyframes[0] == 0, vi.keyframes[:5]
	pi = PtsIndex(vi.pts_ms)
	assert pi.from_msec(float(vi.pts_ms[37])) == 37
	with_tol = vi.pts_ms[37] + 10
	assert pi.from_msec(with_tol) == 37
	try:
		pi.from_msec(float(vi.pts_ms[37]) + 50)
		raise AssertionError('超 tolerance 应拒绝')
	except LookupError:
		pass

	cap = cv2.VideoCapture(vp)
	ref = []
	ok, fr = cap.read()
	while ok:
		ref.append(fr)
		ok, fr = cap.read()
	cap.release()
	assert len(ref) == 90

	cache = GopFrameCache(vi)
	try:
		for i in range(90):
			got = cache.get(i)
			assert got is not None and np.array_equal(got, ref[i]), f'帧 {i} 不符'
		assert len(cache._gops) <= 2, f'LRU 应只留 2 个 GOP，实际 {len(cache._gops)}'
		params = {'frame_skip': 0, 'base_frame_window': 5, 'scale_factor': 1.0}
		for t in range(30, 46):
			win = cache.collect_window(t, params)
			assert len(win) == 5, f'target {t} 窗口 {len(win)}'
			for k, f in enumerate(win):
				assert np.array_equal(f, ref[t - 4 + k]), f'target {t} 第 {k} 帧不符'
	finally:
		cache.release()

	targets = sample_targets(vi, {'frame_skip': 0, 'base_frame_window': 20})
	assert len(targets) >= 9, targets
	assert 89 in targets and 19 in targets, targets

	# 落点校验必须能抓住关键帧 PTS 与真实解码落点不一致的索引
	bad = VideoIndex.from_dict(vi.to_dict())
	bad.pts_ms = list(bad.pts_ms)
	bad.pts_ms[30] += 150  # seek 目标落到下一帧，PTS 查表随之错位
	c = GopFrameCache(bad)
	try:
		c.get(30)
		raise AssertionError('PTS 偏移后落点校验应报错')
	except GopDecodeError:
		pass
	finally:
		c.release()
	print('ok')
	return 0


def main(argv=None):
	ap = argparse.ArgumentParser(description=__doc__)
	ap.add_argument('--selftest', action='store_true')
	ap.add_argument('--probe-video')
	ap.add_argument('--ini')
	ap.add_argument('--seek-frame', type=int, default=2000)
	ap.add_argument('--check-gop', action='store_true')
	ap.add_argument('--check-all', action='store_true')
	ap.add_argument('--verbose', action='store_true')
	ap.add_argument('--audit-frames', default='',
	                help='check-all 时给这些视频（逗号分隔 stem）补上审计表里的全部标注帧')
	ap.add_argument('--limit', type=int, default=0)
	ap.add_argument('--only', default='', help='check-all 只跑这些 stem（逗号分隔）')
	ap.add_argument('--check-errors', action='store_true',
	                help='--probe-video 时全解码一遍收集解码器报错（坏流识别）')
	a = ap.parse_args(argv)

	if a.selftest:
		return _selftest()
	if a.check_all:
		if not a.ini:
			print('--check-all 需要 --ini')
			return 2
		stems = {s.strip() for s in a.audit_frames.split(',') if s.strip()}
		only = {s.strip() for s in a.only.split(',') if s.strip()}
		return check_all(a.ini, a.verbose, stems, a.limit, only)
	if a.probe_video:
		vi = probe_video(a.probe_video, check_errors=a.check_errors)
		print(f'# {vi.path}')
		print(f'codec={vi.codec} pix_fmt={vi.pix_fmt} {vi.width}x{vi.height} '
		      f'fps={vi.avg_fps} start={vi.start_time:.6f}')
		print(f'packets={vi.n_frames} container_nb_frames={vi.container_frames} '
		      f'keyframes={len(vi.keyframes)} gop_sizes={sorted(set(vi.gop_sizes()))} '
		      f'suspect={vi.suspect}')
		if vi.errors:
			print(f'ffprobe errors ({len(vi.errors)}):')
			for line in vi.errors[:5]:
				print('  ' + line)
		if a.check_errors:
			print(f'解码器报错 {len(vi.decode_errors)} 条')
			for line in vi.decode_errors[:5]:
				print('  ' + line)
		seek_probe(vi, min(a.seek_frame, vi.n_frames - 1))
		raw_y_probe(vi, min(a.seek_frame, vi.n_frames - 1))
		if a.check_gop:
			if not a.ini:
				print('--check-gop 需要 --ini')
				return 2
			import Regenerate_annotations as R
			params, _ = R.load_config(os.path.abspath(a.ini))
			(vi2, targets, ok, short), err_text = _capture_fd2(
				lambda: _check_video(vi.path, params, verbose=a.verbose))
			errs = _decode_error_lines(err_text)
			if errs:
				print(f'  解码器报错 {len(errs)} 条 → 该视频须顺序兜底，例如：')
				for line in errs[:3]:
					print('    ' + line)
			print(f'## T2 目标 {len(targets)} 点, short={short}: '
			      f'{"fallback" if errs else ("ok" if ok else "FAIL")}')
			return 0 if (ok or errs) else 1
		return 0
	ap.print_help()
	return 2


if __name__ == '__main__':
	sys.exit(main())
