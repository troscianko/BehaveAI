# Helpers for the training options in BehaveAI_settings.ini.
#
# Kept in a module of its own (rather than in BehaveAI_classify_track.py) so the
# parsing can be imported and tested: the pipeline script loads the whole
# settings file at import time.

# Arguments the pipeline sets itself. Letting the INI override them would
# silently contradict the dedicated settings (epochs, imgsz, ...) or break the
# folder layout the rest of the code relies on.
RESERVED_TRAIN_ARGS = {
	'model', 'data', 'epochs', 'imgsz', 'project', 'name', 'exist_ok',
	'workers', 'patience', 'resume',
}


def snap_imgsz(value, key='imgsz'):
	"""Round an image size to a multiple of 32 (YOLO requires it), minimum 32."""
	snapped = max(32, int(round(int(value) / 32.0)) * 32)
	if snapped != int(value):
		print(f"{key}={value} is not a multiple of 32; using {snapped}.")
	return snapped


def _coerce(text, default):
	"""Turn an INI string into the type Ultralytics uses for that argument."""
	v = text.strip()
	low = v.lower()
	if low in ('none', 'null', ''):
		return None
	if low in ('true', 'false'):
		return low == 'true'
	if isinstance(default, bool):  # checked before int: bool is a subclass of int
		raise ValueError(f"expected true/false, got '{v}'")
	if isinstance(default, int):
		return int(float(v))
	if isinstance(default, float):
		return float(v)
	if default is None:  # type unknown: best effort
		try:
			return float(v) if ('.' in v or 'e' in low) else int(v)
		except ValueError:
			return v
	return v


def parse_train_overrides(raw, label, known_args=None, problems=None):
	"""Parse 'mosaic=0.0, scale=0.2' into {'mosaic': 0.0, 'scale': 0.2}.

	Returns None when nothing usable is configured (= Ultralytics defaults).
	known_args is a dict of Ultralytics' default training arguments
	(ultralytics.cfg.DEFAULT_CFG_DICT); unknown keys are rejected and values are
	converted to the type of the default. Without it, keys are not checked.
	Every rejected entry is printed and, if `problems` is a list, appended to it.
	"""
	def reject(msg):
		print(f"{label}: {msg}")
		if problems is not None:
			problems.append(msg)

	if not raw or not str(raw).strip():
		return None
	out = {}
	for item in str(raw).split(','):
		item = item.strip()
		if not item:
			continue
		if '=' not in item:
			reject(f"ignoring '{item}' -- expected key=value.")
			continue
		key, text = (s.strip() for s in item.split('=', 1))
		if key in RESERVED_TRAIN_ARGS:
			reject(f"ignoring '{key}' -- it is set by its own setting or by BehaveAI itself.")
			continue
		if known_args is not None and key not in known_args:
			reject(f"ignoring '{key}' -- not an Ultralytics training argument.")
			continue
		default = known_args.get(key) if known_args else None
		try:
			out[key] = _coerce(text, default)
		except ValueError as e:
			reject(f"ignoring '{key}={text}' -- {e}.")
	return out or None


def load_ultralytics_defaults():
	"""Ultralytics' default training arguments, or None if unavailable."""
	try:
		from ultralytics.cfg import DEFAULT_CFG_DICT
		return DEFAULT_CFG_DICT
	except Exception:
		return None
