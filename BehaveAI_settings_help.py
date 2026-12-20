#!/usr/bin/env python3
"""
Inline help for the BehaveAI Settings Editor.

Purely presentational: a hover tooltip (pure tkinter) and one help text per
settings parameter. Nothing here reads or writes the .ini file.

HELP is keyed by the .ini key name. LABEL_TO_KEY maps the caption shown in
BehaveAI_settings_gui.py to that key, so attach_help() can find the widgets.
"""
import tkinter as tk

INFO_GLYPH = 'ⓘ'  # circled small letter i

HELP = {
	# ---- Model structure ----
	'primary_motion_classes': 'Behaviours the primary detector looks for in the motion image '
		'(the false-colour image built from frame differences). Each class needs a name and a one-character hotkey. '
		'Changing this list changes the model structure, so models must be retrained.',
	'secondary_motion_classes': 'Optional second step: a classifier that sub-divides the crop of each primary motion detection. '
		'Hotkeys must differ from the primary hotkeys. Changing the list requires retraining.',
	'primary_static_classes': 'Objects the primary detector looks for in the ordinary (static) video frame. '
		'Each class needs a name and a one-character hotkey. Changing this list requires retraining.',
	'secondary_static_classes': 'Optional second step: a classifier that sub-divides the crop of each primary static detection. '
		'Hotkeys must differ from the primary hotkeys. Changing the list requires retraining.',
	'ignore_secondary': 'If ticked, detections of this primary class are not passed to a secondary classifier.',
	'motion_blocks_static': 'When static training images are generated, grey out the areas annotated in the motion stream, '
		'so the static model does not see them as background.',
	'static_blocks_motion': 'When motion training images are generated, grey out the areas annotated in the static stream, '
		'so the motion model does not see them as background.',

	# ---- Video paths ----
	'clips_dir': 'Folder holding the video clips used for annotation and training.',
	'input_dir': 'Folder with the videos to process in batch (classify and track).',
	'output_dir': 'Folder where batch processing writes its results.',

	# ---- Motion strategy ----
	'strategy': 'How earlier frames are combined to make the motion image. '
		'sequential: the three previous frames. exponential: running averages of past frames (see the two decay values).',
	'chromatic_tail_only': 'If ticked, the colour channels only show the difference between the time scales '
		'(a coloured trail behind moving objects) instead of the raw frame differences.',
	'expA': 'Exponential strategy only. Weight of the older image in the green channel running average (0-0.99). '
		'Higher values remember further back in time. Large values also lengthen the frame window used per image.',
	'expB': 'Exponential strategy only. Same as the green decay, for the red channel. '
		'Usually set higher than the green value so red covers a longer time span.',
	'lum_weight': 'Weight of the plain grey image in each colour channel of the motion image (0-1). '
		'Higher values keep more of the original scene visible behind the motion colours.',
	'rgb_multipliers': 'Three comma-separated gains (r,g,b) applied to the frame differences. '
		'Higher values make motion colours stronger; values that are too high saturate the image.',
	'frame_skip': 'Number of frames skipped between processed frames. 0 uses every frame. '
		'The motion image spans a longer time window when this is raised, and the tracker adapts its distances.',

	# ---- Training / detection ----
	'box_shape': 'boxes: ordinary axis-aligned boxes. oriented boxes: rotated boxes (YOLO OBB). '
		'oriented boxes with angles: oriented boxes with head/tail disambiguation. '
		'Switching between box and oriented formats changes the training data, so models must be retrained.',
	'val_frequency': 'Fraction (0-1) of newly annotated frames that go to the validation set instead of the training set. '
		'Each frame is assigned at random, so 0.2 gives about 20% validation.',
	'primary_classifier': 'Pretrained YOLO weights used as the starting point when training the primary detector. '
		'The letter is the model size: n is fastest, l is the largest and slowest. '
		'The list switches to -obb weights when oriented boxes are chosen.',
	'primary_epochs': 'Number of training epochs for the primary detector.',
	'secondary_classifier': 'Pretrained YOLO classification weights used as the starting point for secondary classifiers.',
	'secondary_epochs': 'Number of training epochs for each secondary classifier.',
	'use_ncnn': 'Use NCNN versions of the trained models for inference. An NCNN export is created if missing; '
		'if loading fails, the normal PyTorch weights are used. Mainly useful on CPU-only machines.',
	'primary_conf_thresh': 'Minimum confidence (0-1) for a primary detection to be kept. Lower finds more, with more false positives.',
	'secondary_conf_thresh': 'Minimum confidence (0-1) for a secondary classification to be accepted. '
		'Lower values accept more uncertain labels.',
	'dominant_source': 'Which stream wins when a static and a motion detection are found on the same object. '
		'confidence: the higher confidence wins. motion or static: that stream always wins.',

	# ---- Tracking ----
	'match_distance_ratio': 'How far a detection may be from a track\'s predicted position and still be matched to it, '
		'as a multiple of the object\'s body length. Too low breaks tracks; too high swaps identities.',
	'delete_after_missed': 'A track is deleted after more than this many processed frames without a matching detection.',
	'centroid_merge_ratio': 'Two detections from the static and motion streams are merged into one object if their centres '
		'are closer than this multiple of their average body length.',
	'iou_thresh': 'Two detections are also merged into one object if their boxes overlap by more than this fraction (IoU, 0-1).',
	'merge_aware': 'When two tracked objects touch and the detector reports one large merged box, keep both tracks moving '
		'on their predicted paths instead of letting the merged box corrupt them.',
	'process_noise_pos_ratio': 'Kalman filter: expected random change in position per frame, as a fraction of body length. '
		'Higher trusts the motion model less.',
	'process_noise_vel_ratio': 'Kalman filter: expected random change in velocity per frame, as a fraction of body length. '
		'Higher allows quicker changes of speed and direction.',
	'measurement_noise_ratio': 'Kalman filter: expected error of the detected position, as a fraction of body length. '
		'Higher smooths tracks more but follows detections less closely.',

	# ---- Display ----
	'line_thickness': 'Thickness in pixels of the boxes and lines drawn on output videos.',
	'font_size': 'Size of the labels drawn on output videos.',
}

# Caption shown in BehaveAI_settings_gui.py -> .ini key
LABEL_TO_KEY = {
	'Primary motion': 'primary_motion_classes',
	'Secondary motion': 'secondary_motion_classes',
	'Primary static': 'primary_static_classes',
	'Secondary static': 'secondary_static_classes',
	'ignore secondary': 'ignore_secondary',
	'Motion blocks static': 'motion_blocks_static',
	'Static blocks motion': 'static_blocks_motion',
	'Training video clips directory': 'clips_dir',
	'Batch video input directory': 'input_dir',
	'Batch video output directory': 'output_dir',
	'Strategy': 'strategy',
	'Chromatic tail only': 'chromatic_tail_only',
	'Green decay (expA)': 'expA',
	'Red decay (expB)': 'expB',
	'Lum weight': 'lum_weight',
	'RGB multipliers (r,g,b)': 'rgb_multipliers',
	'Frame skip': 'frame_skip',
	'Box shape': 'box_shape',
	'Validation frequency': 'val_frequency',
	'Primary classifier': 'primary_classifier',
	'Primary epochs': 'primary_epochs',
	'Secondary classifier': 'secondary_classifier',
	'Secondary epochs': 'secondary_epochs',
	'use_ncnn': 'use_ncnn',
	'Primary confidence thresh': 'primary_conf_thresh',
	'Secondary confidence thresh': 'secondary_conf_thresh',
	'Dominant source': 'dominant_source',
	'Match distance ratio (x body length)': 'match_distance_ratio',
	'Delete after missed': 'delete_after_missed',
	'Centroid merge ratio (x avg body length)': 'centroid_merge_ratio',
	'IOU thresh (overlap required to merge)': 'iou_thresh',
	'Merge-aware occlusion handling (recommended)': 'merge_aware',
	'Process noise position ratio': 'process_noise_pos_ratio',
	'Process noise velocity ratio': 'process_noise_vel_ratio',
	'Measurement noise ratio': 'measurement_noise_ratio',
	'Line thickness': 'line_thickness',
	'Font size': 'font_size',
}


class Tooltip:
	"""Small borderless popup shown while the pointer rests on a widget."""

	def __init__(self, widget, text, delay=400, wraplength=380):
		self.widget, self.text, self.delay, self.wraplength = widget, text, delay, wraplength
		self._after_id = None
		self._tip = None
		widget.bind('<Enter>', self._schedule, add='+')
		widget.bind('<Leave>', self._hide, add='+')
		widget.bind('<ButtonPress>', self._hide, add='+')

	def _schedule(self, _event=None):
		self._hide()
		self._after_id = self.widget.after(self.delay, self._show)

	def _show(self):
		self._after_id = None
		if self._tip is not None:
			return
		x = self.widget.winfo_rootx() + 16
		y = self.widget.winfo_rooty() + self.widget.winfo_height() + 6
		self._tip = tw = tk.Toplevel(self.widget)
		tw.wm_overrideredirect(True)
		tw.wm_geometry(f'+{x}+{y}')
		tk.Label(tw, text=self.text, justify='left', background='#ffffe0', foreground='#000000',
				 relief='solid', borderwidth=1, wraplength=self.wraplength, padx=6, pady=4).pack()

	def _hide(self, _event=None):
		if self._after_id is not None:
			self.widget.after_cancel(self._after_id)
			self._after_id = None
		if self._tip is not None:
			self._tip.destroy()
			self._tip = None


def attach_help(root):
	"""Walk the widget tree under ``root`` and attach a tooltip to every label or
	checkbutton whose caption is in LABEL_TO_KEY. Label captions get a trailing
	info glyph so users can see that help exists."""
	stack = [root]
	while stack:
		w = stack.pop()
		stack.extend(w.winfo_children())
		try:
			text = w.cget('text')
		except tk.TclError:
			continue
		key = LABEL_TO_KEY.get(text)
		if key is None or key not in HELP:
			continue
		if w.winfo_class() == 'TLabel':
			w.configure(text=f'{text}  {INFO_GLYPH}')
		Tooltip(w, HELP[key])
