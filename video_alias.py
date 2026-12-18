#!/usr/bin/env python3
"""视频文件名 -> GT 前缀别名。

GT 文件名主键是 `<video_label>_<帧号>`，而 video_label 取自视频文件名。
用户重命名 input 下的视频后，靠本模块把新文件名映射回旧 GT 前缀，
**读与写都用映射后的前缀**，避免同一物理帧分裂出第二套 GT。

Usage: python3 video_alias.py --selftest
"""
import argparse
import sys


def parse_aliases(raw):
	"""'现文件名:GT前缀, ...' -> {现文件名: GT前缀}。空 -> {}。
	两名共用一个前缀会把两个视频的 GT 混成一个命名空间，故拒绝。"""
	out, rev = {}, {}
	for item in str(raw or '').split(','):
		item = item.strip()
		if not item:
			continue
		if item.count(':') != 1:
			raise ValueError(f'video_label_aliases 项 {item!r} 必须恰好一个 ":"')
		k, v = (s.strip() for s in item.split(':'))
		if not k or not v:
			raise ValueError(f'video_label_aliases 项 {item!r} 键或值为空')
		if k in out and out[k] != v:
			raise ValueError(f'视频 {k!r} 配了冲突的 GT 前缀 {out[k]!r} / {v!r}')
		if v in rev and rev[v] != k:
			raise ValueError(f'GT 前缀 {v!r} 被 {rev[v]!r} 与 {k!r} 同时占用，会混成一个命名空间')
		out[k], rev[v] = v, k
	return out


def resolve_video_label(stem, aliases):
	"""未命中即原样返回：新素材不受影响。读写都用本函数的结果。"""
	return aliases.get(stem, stem)


def reverse_aliases(aliases):
	"""{现文件名: GT前缀} -> {GT前缀: 现文件名}。

	Regenerate 从 GT 文件名拿到的是前缀，要反过来找视频文件。parse_aliases 已拒绝
	两个现名共用一个前缀，故这里不会撞键。
	"""
	return {v: k for k, v in aliases.items()}


def unmatched_targets(aliases, known_prefixes):
	"""目标前缀在 GT 里一帧都没有的，列出来供启动告警（多半是笔误）。"""
	return sorted({v for v in aliases.values() if v not in known_prefixes})


def _selftest():
	# V1 空/缺省 -> 空表，任意 stem 原样返回
	for raw in (None, '', '   ', ',,'):
		a = parse_aliases(raw)
		assert a == {}, (raw, a)
		assert resolve_video_label('anything_0103', a) == 'anything_0103'
	# V2 命中原样映射，未命中不动
	a = parse_aliases('bird_20261207160857976_0104:bird_0104')
	assert resolve_video_label('bird_20261207160857976_0104', a) == 'bird_0104'
	assert resolve_video_label('bird_20261207160857976_0106', a) == 'bird_20261207160857976_0106'
	# V3 容忍空格/末尾逗号；'+' 等特殊字符不被破坏
	a = parse_aliases('  drone200_x_0103 : 200m_drone+bird ,  new_b : old_b ,')
	assert a == {'drone200_x_0103': '200m_drone+bird', 'new_b': 'old_b'}, a
	assert resolve_video_label('drone200_x_0103', a) == '200m_drone+bird'
	# V4 两个现名指向同一 GT 前缀 -> 拒绝（会混成一个命名空间）
	try:
		parse_aliases('a:shared, b:shared')
		raise AssertionError('两名共用一个前缀应被拒绝')
	except ValueError:
		pass
	# V5 格式非法 -> 拒绝
	for bad in ('no_colon', ':only_value', 'only_key:', 'a:b:c:d'):
		try:
			parse_aliases(bad)
			raise AssertionError(f'{bad!r} 应被拒绝')
		except ValueError:
			pass
	# V6 同现名重复且目标一致 -> 去重；目标冲突 -> 拒绝
	assert parse_aliases('a:b, a:b') == {'a': 'b'}
	try:
		parse_aliases('a:b, a:c')
		raise AssertionError('同现名冲突目标应被拒绝')
	except ValueError:
		pass
	# D4 目标前缀在 GT 里一帧都没有 -> 列出供告警（不阻断）
	a = parse_aliases('n1:has_gt, n2:no_gt')
	assert unmatched_targets(a, {'has_gt', 'other'}) == ['no_gt']
	assert unmatched_targets(a, {'has_gt', 'no_gt'}) == []
	# V7 反查表：GT 前缀 -> 现文件名。Regenerate 拿 GT 前缀找视频文件用。
	# parse_aliases 已拒绝"两名共用一前缀"，故反查良定义、不会撞键。
	a = parse_aliases('drone200_x_0103:200m_drone+bird, new_b:old_b')
	assert reverse_aliases(a) == {'200m_drone+bird': 'drone200_x_0103', 'old_b': 'new_b'}
	assert reverse_aliases({}) == {}
	assert reverse_aliases(parse_aliases(None)) == {}
	print('ok')
	return 0


if __name__ == '__main__':
	ap = argparse.ArgumentParser()
	ap.add_argument('--selftest', action='store_true')
	args = ap.parse_args()
	if args.selftest:
		sys.exit(_selftest())
	ap.error('--selftest')