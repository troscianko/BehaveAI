#!/usr/bin/env python3
"""标注帧对齐审计（只读，绝不写 GT）。

背景：`Regenerate_annotations.py` 与 `BehaveAI_annotation.py` 原先用
`cap.set(CAP_PROP_POS_FRAMES, N-19)` 取 20 帧窗。实测这批 4K mp4 后段 seek 落点
偏早一帧，于是末帧是 N−1，而标注按 `{GT前缀}_{N}` 存盘 ⇒ 标签几何对应 N−1 的画面。

本工具回答"哪些已存标注受影响"，产清单交人决定，不动任何标签/图像。

判据：从 0 顺序解码取第 N 与 N−1 帧的 md5 作基准（不用 seek 做基准，seek 正是
被测对象），再走旧 seek 路径比末帧。

用法：
  python3 qc_frame_align.py --selftest
  python3 qc_frame_align.py --ini projects/drone/BehaveAI_settings.ini --out audit.tsv
"""
import argparse
import collections
import csv
import glob
import hashlib
import os
import re
import sys

import cv2

import video_alias


def classify(got, want_n, want_prev):
	"""got 为取窗末帧 md5。want_* 为 None 表示基准缺失，判 unknown 而非 ok。"""
	if want_n is None:
		return 'unknown'
	if got == want_n:
		return 'ok'
	if want_prev is not None and got == want_prev:
		return 'off-1'
	return 'other'


def md5(fr):
	return hashlib.md5(fr.tobytes()).hexdigest()


def annotated_frames(project_dir, stream='annot_motion'):
	"""{GT前缀: {帧号: split}}，取自 labels 文件名。"""
	out = collections.defaultdict(dict)
	for split in ('train', 'val'):
		for p in glob.glob(os.path.join(project_dir, stream, 'labels', split, '*.txt')):
			if p.endswith('.mask.txt'):
				continue
			m = re.match(r'(.+)_(\d+)$', os.path.splitext(os.path.basename(p))[0])
			if m:
				out[m.group(1)][int(m.group(2))] = split
	return out


def find_video(clips_dir, stem, exts=('.mp4', '.avi', '.mov', '.mkv', '.MP4', '.AVI', '.MOV', '.MKV')):
	for e in exts:
		p = os.path.join(clips_dir, stem + e)
		if os.path.exists(p):
			return p
	return None


def audit_video(path, frames, base_N, step):
	"""frames: sorted 帧号列表。返回 [(帧号, 判定)]。

	旧路径每帧只 seek+读 1 帧：seek 落点偏移对整窗恒定（后续是顺序 read），
	故首帧判定即整窗判定。该假设由 --check-offset 在真实素材上核验。
	"""
	want = set()
	for n in frames:
		start = max(0, n - (base_N - 1) * step)
		# 只读首帧，故基准是 start/start-1（不是 n/n-1）；偏移对整窗恒定
		want.update([start, start - 1])
	seq = {}
	cap = cv2.VideoCapture(path)
	i = 0
	top = max(want)
	while i <= top:
		ok, fr = cap.read()
		if not ok:
			break
		if i in want:
			seq[i] = md5(fr)
		i += 1
	cap.release()
	rows = []
	for n in frames:
		start = max(0, n - (base_N - 1) * step)
		c = cv2.VideoCapture(path)
		c.set(cv2.CAP_PROP_POS_FRAMES, start)
		ok, fr = c.read()
		c.release()
		rows.append((n, classify(md5(fr) if ok else None, seq.get(start), seq.get(start - 1))))
	return rows


def check_offset_assumption(path, frames, base_N, step, k=5):
	"""核验"首帧判定 == 末帧判定"。抽 k 帧读满整窗比末帧。"""
	sub = frames[::max(1, len(frames) // k)][:k]
	want = set()
	for n in sub:
		start = max(0, n - (base_N - 1) * step)
		# 首帧判定要用 start/start-1 作基准，末帧判定要用 n/n-1，四个都得收
		want.update([n, n - 1, start, start - 1])
	seq = {}
	cap = cv2.VideoCapture(path)
	i = 0
	while i <= max(want):
		ok, fr = cap.read()
		if not ok:
			break
		if i in want:
			seq[i] = md5(fr)
		i += 1
	cap.release()
	bad = []
	for n in sub:
		start = max(0, n - (base_N - 1) * step)
		c = cv2.VideoCapture(path)
		c.set(cv2.CAP_PROP_POS_FRAMES, start)
		first = last = None
		for j in range((base_N - 1) * step + 1):
			ok, fr = c.read()
			if not ok:
				break
			if j == 0:
				first = md5(fr)
			last = md5(fr)
		c.release()
		a = classify(first, seq.get(start), seq.get(start - 1))
		b = classify(last, seq.get(n), seq.get(n - 1))
		if a != b:
			bad.append((n, a, b))
	return sub, bad


def _selftest():
	# 注入三例 + 基准缺失例：分类器不得把"没测到"当成 ok
	assert classify('A', 'A', 'B') == 'ok'
	assert classify('B', 'A', 'B') == 'off-1'
	assert classify('C', 'A', 'B') == 'other'
	assert classify('A', None, 'B') == 'unknown'
	assert classify(None, 'A', 'B') == 'other'
	assert classify('B', 'A', None) == 'other'
	# 文件名解析：多段下划线前缀 + '+' 等特殊字符不被破坏
	import tempfile
	with tempfile.TemporaryDirectory() as d:
		for sp in ('train', 'val'):
			os.makedirs(os.path.join(d, 'annot_motion', 'labels', sp))
		for nm in ('200m_drone+bird_12', 'a_b_c_0103_7', 'x_9.mask'):
			open(os.path.join(d, 'annot_motion', 'labels', 'train', nm + '.txt'), 'w').close()
		open(os.path.join(d, 'annot_motion', 'labels', 'val', '200m_drone+bird_30.txt'), 'w').close()
		got = annotated_frames(d)
		assert got['200m_drone+bird'] == {12: 'train', 30: 'val'}, got
		assert got['a_b_c_0103'] == {7: 'train'}, got
		assert 'x_9' not in got, 'mask 文件不应计入'
	# 增量续跑：表头不符拒绝合并；覆盖判定按"该前缀全部帧都在"而非"有一条在"
	with tempfile.TemporaryDirectory() as d:
		p = os.path.join(d, 'a.tsv')
		assert load_existing(p) == {}
		with open(p, 'w', newline='', encoding='utf-8') as f:
			w = csv.writer(f, delimiter='\t')
			w.writerow(HEAD)
			w.writerow(['v', 'stem', 10, 'train', 'off-1'])
		got = load_existing(p)
		assert got == {('v', 10): ('stem', 'train', 'off-1')}, got
		assert all(('v', n) in got for n in [10])
		assert not all(('v', n) in got for n in [10, 11]), '缺一帧就不算已覆盖'
		with open(p, 'w', encoding='utf-8') as f:
			f.write('bad\theader\n')
		try:
			load_existing(p)
			raise AssertionError('表头不符应拒绝')
		except ValueError:
			pass
	print('ok')
	return 0


HEAD = ['gt_prefix', 'video_stem', 'frame', 'split', 'verdict']


def load_existing(path):
	"""读已落盘清单 -> {(前缀, 帧号): (stem, split, verdict)}，供 --merge 续跑。"""
	if not path or not os.path.exists(path):
		return {}
	out = {}
	with open(path, newline='', encoding='utf-8') as f:
		r = csv.reader(f, delimiter='\t')
		if next(r, None) != HEAD:
			raise ValueError(f'{path} 表头不符，拒绝合并')
		for row in r:
			out[(row[0], int(row[2]))] = (row[1], row[3], row[4])
	return out


def main():
	ap = argparse.ArgumentParser()
	ap.add_argument('--selftest', action='store_true')
	ap.add_argument('--ini')
	ap.add_argument('--out')
	ap.add_argument('--merge', action='store_true', help='续跑：已覆盖全部帧的前缀直接 SKIP')
	ap.add_argument('--stream', default='annot_motion')
	ap.add_argument('--videos', nargs='*', default=None, help='只审这些 GT 前缀')
	ap.add_argument('--check-offset', action='store_true')
	a = ap.parse_args()
	if a.selftest:
		return _selftest()
	if not a.ini:
		ap.error('--ini 必填（或用 --selftest）')
	import Regenerate_annotations as R
	params, clips_dir = R.load_config(os.path.abspath(a.ini))
	project_dir = os.path.dirname(os.path.abspath(a.ini))
	rev = video_alias.reverse_aliases(params['video_aliases'])
	base_N = params.get('base_frame_window', 4)
	step = params['frame_skip'] + 1
	groups = annotated_frames(project_dir, a.stream)
	if a.videos:
		groups = {k: v for k, v in groups.items() if k in a.videos}
	existing = load_existing(a.out) if a.merge else {}
	fh = None
	if a.out:
		new = not (a.merge and os.path.exists(a.out))
		fh = open(a.out, 'w' if new else 'a', newline='', encoding='utf-8')
		wr = csv.writer(fh, delimiter='\t')
		if new:
			wr.writerow(HEAD)
			fh.flush()
	summary = []
	for pref in sorted(groups):
		frames = sorted(groups[pref])
		stem = rev.get(pref, pref)
		if a.merge and all((pref, n) in existing for n in frames):
			c = collections.Counter(existing[(pref, n)][2] for n in frames)
			summary.append((pref, len(frames), c['ok'], c['off-1'],
			                c['other'] + c['unknown'], 'SKIP(已覆盖)'))
			print(f'SKIP {pref}（{len(frames)} 帧已覆盖）', flush=True)
			continue
		path = find_video(clips_dir, stem)
		if path is None:
			summary.append((pref, len(frames), 0, 0, 0, '视频缺失'))
			print(f'{pref}: 视频缺失（找 {stem}.*），{len(frames)} 帧未审', flush=True)
			continue
		if a.check_offset:
			sub, bad = check_offset_assumption(path, frames, base_N, step)
			assert not bad, f'首帧判定 != 末帧判定，优化不成立: {bad}'
		res = audit_video(path, frames, base_N, step)
		c = collections.Counter(v for _, v in res)
		if fh:
			for n, v in res:
				wr.writerow([pref, stem, n, groups[pref][n], v])
			fh.flush()  # 逐支落盘：长跑被中断也不丢已完成部分
		summary.append((pref, len(frames), c['ok'], c['off-1'], c['other'] + c['unknown'], ''))
		print(f'{pref}: {len(frames)} 帧  ok {c["ok"]}  off-1 {c["off-1"]}  '
		      f'other/unknown {c["other"] + c["unknown"]}', flush=True)
	if fh:
		fh.close()
	print('\n| GT前缀 | 帧数 | ok | off-1 | other/unknown | 备注 |')
	print('|---|---|---|---|---|---|')
	tot = collections.Counter()
	for pref, n, ok, off, oth, note in summary:
		print(f'| {pref} | {n} | {ok} | {off} | {oth} | {note} |')
		tot['n'] += n; tot['ok'] += ok; tot['off'] += off; tot['oth'] += oth
	print(f'| **合计** | **{tot["n"]}** | **{tot["ok"]}** | **{tot["off"]}** | **{tot["oth"]}** | |')
	if a.out:
		nrow = sum(1 for _ in open(a.out, encoding='utf-8')) - 1
		print(f'清单 -> {a.out}（{nrow} 行，未改动任何 GT）')
	return 0


if __name__ == '__main__':
	sys.exit(main())