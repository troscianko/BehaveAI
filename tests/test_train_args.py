from behaveai_train_args import parse_train_overrides, snap_imgsz

KNOWN = {'mosaic': 1.0, 'scale': 0.5, 'close_mosaic': 10, 'cos_lr': False, 'auto_augment': 'randaugment', 'patience': 100, 'imgsz': 640}


def test_empty_means_defaults():
	assert parse_train_overrides('', 'x', KNOWN) is None
	assert parse_train_overrides('  ', 'x', KNOWN) is None


def test_types_follow_defaults():
	out = parse_train_overrides('mosaic=0, scale=0.2, close_mosaic=5.0, cos_lr=true, auto_augment=none', 'x', KNOWN)
	assert out == {'mosaic': 0.0, 'scale': 0.2, 'close_mosaic': 5, 'cos_lr': True, 'auto_augment': None}
	assert isinstance(out['mosaic'], float) and isinstance(out['close_mosaic'], int)


def test_bad_entries_are_rejected_and_reported():
	problems = []
	out = parse_train_overrides('typo=1, imgsz=1280, patience=5, scale, mosaic=abc, scale=0.3', 'x', KNOWN, problems)
	assert out == {'scale': 0.3}
	assert len(problems) == 5


def test_no_ultralytics_keeps_keys_unchecked():
	assert parse_train_overrides('foo=1.5, bar=yes', 'x', None) == {'foo': 1.5, 'bar': 'yes'}


def test_snap_imgsz():
	assert snap_imgsz(640) == 640
	assert snap_imgsz(650) == 640
	assert snap_imgsz(1) == 32
