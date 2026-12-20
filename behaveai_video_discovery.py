# Finding and ordering the input videos for batch classification.
#
# Kept in a module of its own so it can be tested without loading
# BehaveAI_classify_track.py, which reads the whole settings file at import.

import os
import random

VIDEO_EXTENSIONS = ('.mp4', '.avi', '.mov', '.mkv', '.m4v', '.wmv', '.mpg', '.mpeg', '.mts', '.webm')


def find_input_videos(input_folder, skip_dirs=()):
	"""All video files under input_folder, including every subfolder.

	Sorted by relative path so the order is stable. Folders in skip_dirs (and
	everything below them) are ignored, e.g. an output folder that lives inside
	the input folder."""
	skip = {os.path.abspath(d) for d in skip_dirs}
	found = []
	for dirpath, dirnames, filenames in os.walk(input_folder):
		dirnames[:] = sorted(d for d in dirnames if os.path.abspath(os.path.join(dirpath, d)) not in skip)
		for fname in sorted(filenames):
			if fname.lower().endswith(VIDEO_EXTENSIONS):
				found.append(os.path.join(dirpath, fname))
	return sorted(found, key=lambda p: os.path.relpath(p, input_folder).lower())


def order_videos(videos, order='name', seed=0):
	"""Return the videos in processing order.

	order='name' keeps the given (sorted) order. order='random' shuffles; a
	non-zero seed makes the shuffle reproducible, seed 0 draws a new order every
	run. Anything else is treated as 'name'."""
	videos = list(videos)
	if str(order).strip().lower() == 'random':
		rng = random.Random(seed) if seed else random.Random()
		rng.shuffle(videos)
	return videos


def output_subdir(video_path, input_folder):
	"""Subfolder of the input folder that holds the video ('' for the top level).

	Used to mirror the input layout in the output folder, so two videos with the
	same name in different subfolders do not overwrite each other's results."""
	rel = os.path.relpath(os.path.dirname(os.path.abspath(video_path)), os.path.abspath(input_folder))
	return '' if rel == '.' else rel
