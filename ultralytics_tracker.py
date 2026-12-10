#!/usr/bin/env python3
"""
Adapter exposing Ultralytics' built-in trackers (bytetrack, botsort, ocsort, deepocsort,
fasttrack, tracktrack) through the same interface as kalman_tracker.KalmanTracker, so
BehaveAI_classify_track.py and BehaveAI_live.py can swap tracking backends via the
'tracker_type' settings key without further changes ('behaveai' keeps the default
scale-relative Kalman tracker).
"""

import os
import types

import numpy as np


def available_trackers():
	"""Names of ultralytics tracker backends usable with tracker_type (besides 'behaveai')."""
	return ['bytetrack', 'botsort', 'ocsort', 'deepocsort', 'fasttrack', 'tracktrack', 'bytetrax']


class _Dets:
	"""Minimal duck-type of an ultralytics Results boxes object: exposes xywh/conf/cls as
	numpy arrays and supports boolean-mask indexing, which is all the tracker update()
	paths use (see ultralytics/trackers/byte_tracker.py update() docstring - user-supplied
	detections are an anticipated use)."""

	def __init__(self, xywh, conf, cls):
		self.xywh = xywh
		self.conf = conf
		self.cls = cls

	@property
	def xyxy(self):
		# corner-format boxes, needed by BoT-SORT's GMC (masks detection regions out of the
		# background motion estimate); derived from xywh so boolean indexing stays consistent
		x, y, w, h = self.xywh[:, 0], self.xywh[:, 1], self.xywh[:, 2], self.xywh[:, 3]
		return np.stack([x - w / 2, y - h / 2, x + w / 2, y + h / 2], axis=1)

	def __getitem__(self, idx):
		return _Dets(self.xywh[idx], self.conf[idx], self.cls[idx])

	def __len__(self):
		return len(self.xywh)


class UltralyticsTracker:
	"""Drop-in replacement for KalmanTracker. detections passed to update() are the
	extended tuples (cx, cy, scale, x1, y1, x2, y2, conf, cls); returns the same
	detection_index -> track_id dict and maintains a .tracks snapshot compatible with
	the pipelines' motion-vector drawing (tracks[tid]['kf'].statePost as a 4x1 x/y/vx/vy
	array)."""

	def __init__(self, tracker_type='bytetrack', frames_per_step=1):
		import ultralytics
		from ultralytics.utils import YAML, IterableSimpleNamespace

		if tracker_type == 'bytetrax':
			# ByteTraX is vendored in the bytetrax_vendor package (fork ultralytics files with
			# parent-package imports rewritten) since pip ultralytics has no BYTETRAX class
			from bytetrax_vendor import BYTETRAX
			tracker_cls = BYTETRAX
			yaml_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'bytetrax_vendor', 'bytetrax.yaml')
		else:
			from ultralytics.trackers.track import TRACKER_MAP
			if tracker_type not in TRACKER_MAP:
				raise ValueError(f"Unknown tracker_type '{tracker_type}' - expected 'behaveai' or one of {sorted(TRACKER_MAP)}")
			tracker_cls = TRACKER_MAP[tracker_type]
			yaml_path = os.path.join(os.path.dirname(ultralytics.__file__), 'cfg', 'trackers', f'{tracker_type}.yaml')

		cfg = IterableSimpleNamespace(**YAML.load(yaml_path))

		# track_buffer counts update() calls; when frames are skipped an object covers more
		# ground per step but is also lost for more raw frames per step, so scale the buffer
		# to keep the same real-time survival window as the default Kalman tracker config
		cfg.track_buffer = max(1, int(round(cfg.track_buffer * frames_per_step)))

		# ReID encoder device (only used when a custom yaml enables with_reid)
		try:
			import torch
			cfg.device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
		except Exception:
			cfg.device = 'cpu'

		self.tracker_type = tracker_type
		self._trk = tracker_cls(cfg)
		self.tracks = {}

	def update(self, detections, img=None):
		"""detections: list of (cx, cy, scale, x1, y1, x2, y2, conf, cls) in absolute pixels.
		img: optional static BGR frame used for GMC / ReID. Returns dict detection_index -> track_id."""
		if detections:
			xywh = np.array([[(d[3] + d[5]) / 2.0, (d[4] + d[6]) / 2.0,
							  max(d[5] - d[3], 1e-3), max(d[6] - d[4], 1e-3)] for d in detections], dtype=np.float32)
			conf = np.array([d[7] for d in detections], dtype=np.float32)
			cls = np.array([d[8] for d in detections], dtype=np.float32)
		else:
			xywh = np.zeros((0, 4), dtype=np.float32)
			conf = np.zeros((0,), dtype=np.float32)
			cls = np.zeros((0,), dtype=np.float32)

		out = self._trk.update(_Dets(xywh, conf, cls), img=img)

		assignment = {}
		self.tracks = {}
		if out is not None and len(out):
			# rows are [x1, y1, x2, y2, track_id, score, cls, idx] (input is always xywh, never OBB)
			for row in out:
				tid, idx = int(row[4]), int(row[7])
				assignment[idx] = tid
				# guarantee a tracks entry for every assigned id (pipelines drop detections
				# whose tid is missing from tracker.tracks) - velocity backfilled below
				cx, cy = (row[0] + row[2]) / 2.0, (row[1] + row[3]) / 2.0
				self.tracks[tid] = {'kf': types.SimpleNamespace(
					statePost=np.array([[cx], [cy], [0.0], [0.0]], dtype=np.float32))}

			# backfill real positions/velocities from the trackers' own Kalman means
			# (mean layout is [cx, cy, ..., vx, vy, ...] for both the xyah and xywh filters)
			stracks = {int(st.track_id): st for st in getattr(self._trk, 'tracked_stracks', [])
					   if st.is_activated and st.track_id is not None}
			for tid, st in stracks.items():
				if tid in self.tracks and st.mean is not None and len(st.mean) >= 6:
					self.tracks[tid]['kf'].statePost = np.array(
						[[st.mean[0]], [st.mean[1]], [st.mean[4]], [st.mean[5]]], dtype=np.float32)

		return assignment
