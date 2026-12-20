import os
import tempfile

from behaveai_video_discovery import find_input_videos, order_videos, output_subdir


def _tree(root, names):
	for n in names:
		p = os.path.join(root, n)
		os.makedirs(os.path.dirname(p), exist_ok=True)
		open(p, 'w').close()


def test_recursive_discovery_and_filtering():
	with tempfile.TemporaryDirectory() as d:
		_tree(d, ['b.mp4', 'a.MOV', 'notes.txt', 'site1/c.avi', 'site1/day2/d.mkv', 'site1/readme.md', 'output/skip.mp4'])
		found = find_input_videos(d, skip_dirs=[os.path.join(d, 'output')])
		rel = [os.path.relpath(p, d) for p in found]
		assert rel == ['a.MOV', 'b.mp4', os.path.join('site1', 'c.avi'), os.path.join('site1', 'day2', 'd.mkv')]
		assert len(find_input_videos(d)) == 5  # without skip_dirs the output folder is included


def test_empty_and_missing_folder():
	with tempfile.TemporaryDirectory() as d:
		assert find_input_videos(d) == []
	assert find_input_videos(os.path.join(d, 'nope')) == []


def test_order():
	v = [f'{i}.mp4' for i in range(30)]
	assert order_videos(v, 'name') == v
	assert order_videos(v, 'anything else') == v
	a = order_videos(v, 'random', seed=7)
	assert a == order_videos(v, 'random', seed=7)       # reproducible
	assert a != v and sorted(a) == sorted(v)            # shuffled, nothing lost
	assert order_videos(v, 'random', seed=8) != a
	assert v == [f'{i}.mp4' for i in range(30)]         # input not modified


def test_output_subdir():
	with tempfile.TemporaryDirectory() as d:
		assert output_subdir(os.path.join(d, 'a.mp4'), d) == ''
		assert output_subdir(os.path.join(d, 'site1', 'day2', 'a.mp4'), d) == os.path.join('site1', 'day2')
