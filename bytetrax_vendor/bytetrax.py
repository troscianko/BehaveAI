# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""BYTETRAX: TrackTrack association with observation-centric lost-track rebind and amortized camera-motion estimation.

Extends `TRACKTRACK` (HMIoU + confidence + corner-angle cost, iterative mutual-nearest assignment, penalized
low-confidence and loose-NMS recovered buckets, Track-Aware Initialization) with these additions:

- **OCR rebind**: the relaxed still-Lost pass (`lost_match_thr`) scores candidates by IoU with each track's *last
  observed* detection box, warped by camera motion, instead of the drifted Kalman prediction.
- **Amortized GMC**: sparse-flow camera-motion estimation is re-run every `gmc_every` frames while the measured warp
  stays near identity, and every frame once real camera motion is detected.
- **Tracklet merge** (`enable_merge`, on by default; threshold `merge_iou`): absorbs a just-confirmed tracklet into
  a temporally disjoint still-Lost track it overlaps, keeping the original ID instead of fragmenting it.
- **Lost reconnect** (`enable_reconnect`, off by default; threshold `reconnect_dist`): binds still-Lost tracks to
  leftover spawn-eligible detections by centre distance, for closed-population scenes where objects rarely
  enter/leave (e.g. dancers, sports players) and reappear at zero IoU to the drifted prediction. It hurts scenes
  with real entries/exits in dense groups.

All stages are strictly causal (no future frames, no output delay) and geometry/motion-only (no ReID).
"""

from __future__ import annotations

import copy
from typing import ClassVar

import numpy as np

from ultralytics.utils.metrics import bbox_ioa

from ultralytics.utils import LOGGER
from .basetrack import TrackState
from .track_tracker import TRACKTRACK, TTSTrack, _iterative_associate
from .utils.gmc import GMC
from .utils.stracks import multi_gmc


class BXTrack(TTSTrack):
    """TTSTrack that remembers its last matched detection box for observation-centric rebind."""

    def __init__(self, xywh: np.ndarray, score: float, cls):
        """Initialize a BXTrack from a detection box, confidence, and class."""
        super().__init__(xywh, score, cls)
        self.last_obs = self.xyxy
        self.confirmed_at = None

    def _post_update(self, new_track, frame_id: int) -> None:
        """Update a matched track and record the matched detection box."""
        was_new = self.state != TrackState.Tracked
        super()._post_update(new_track, frame_id)
        self.last_obs = new_track.xyxy
        if was_new and self.state == TrackState.Tracked:
            self.confirmed_at = frame_id

    def _post_re_activate(self, new_track, frame_id: int, new_id: bool) -> None:
        """Rebind a lost track and record the matched detection box."""
        super()._post_re_activate(new_track, frame_id, new_id)
        self.last_obs = new_track.xyxy

    @staticmethod
    def multi_gmc(stracks: list[BXTrack], H: np.ndarray) -> None:
        """Warp Kalman states and stored last observations by the camera-motion affine."""
        multi_gmc(stracks, H)
        if stracks:
            corners = np.asarray([st.last_obs for st in stracks]).reshape(-1, 2, 2) @ H[:2, :2].T + H[:2, 2]
            for st, box in zip(stracks, corners.reshape(-1, 4)):
                st.last_obs = box

    def __repr__(self) -> str:
        """Short string representation of the track."""
        return f"BX_{self.track_id}_({self.start_frame}-{self.end_frame})"


class BYTETRAX(TRACKTRACK):
    """TrackTrack with observation-centric lost rebind and amortized GMC.

    Config keys not present in `args` fall back to `_DEFAULTS` below; `cfg/trackers/bytetrax.yaml` only
    lists the core user-facing knobs.
    """

    track_cls = BXTrack

    # Config keys the clean regime may rebind, mapped to the runtime attributes they control
    # (association/spawn knobs only; band thresholds and init-time features are excluded).
    _REGIME_KEYS: ClassVar[dict] = {
        "match_thresh": "match_thr",
        "track_buffer": "max_time_lost",
        "lost_match_thr": "lost_match_thr",
        "penalty_p": "penalty_p",
        "penalty_q": "penalty_q",
        "reduce_step": "reduce_step",
        "conf_weight": "conf_weight",
        "angle_weight": "angle_weight",
        "tai_thr": "tai_thr",
        "new_track_thresh": "new_track_thresh",
        "min_track_len": "min_track_len",
        "relax_thresh": "relax_thresh",
        "relax_thresh_iso": "relax_thresh_iso",
        "relax_unique": "relax_unique",
        "crowd_iou": "crowd_iou",
        "crowd_iou_lost": "crowd_iou_lost",
        "penalty_graded": "penalty_graded",
        "min_track_len_iso": "min_track_len_iso",
        "new_track_adapt": "new_track_adapt",
        "adapt_iso": "adapt_iso",
        "reconnect_dist": "reconnect_dist",
        "merge_iou": "merge_iou",
        "track_high_thresh": "args.track_high_thresh",
        "track_low_thresh": "args.track_low_thresh",
    }

    _DEFAULTS: ClassVar[dict] = {
        "track_high_thresh": 0.6,
        "track_low_thresh": 0.25,
        "new_track_thresh": 0.6,
        "track_buffer": 30,
        "match_thresh": 0.78,
        "lost_match_thr": 0.0,
        "conf_weight": 0.1,
        "angle_weight": 0.05,
        "penalty_p": 0.35,
        "penalty_q": 0.4,
        "reduce_step": 0.05,
        "tai_thr": 0.55,
        "min_track_len": 3,
        "new_track_adapt": 0.7,
        "adapt_iso": True,
        "min_track_len_iso": 2,
        "relax_thresh": 0.9,
        "relax_thresh_iso": 0.95,
        "relax_unique": True,
        "crowd_iou": 0.1,
        "crowd_iou_lost": 0.15,
        "penalty_graded": True,
        # Clean-regime gate: after `clean_warmup` frames, streams whose high-band detections average
        # >= `clean_gate` (with >= `clean_min_allconf` mean over all detections and a high-band share
        # <= `clean_max_hiband`) rebind `clean_overrides` for the rest of the stream. Saturated
        # high-band feeds (e.g. near-1.0 shares) stay on the base recipe. `clean_gate` 0 disables.
        "clean_gate": 0.77,
        "clean_warmup": 50,
        "clean_min_frames": 10,
        "clean_min_dpf": 0.0,
        "clean_min_allconf": 0.60,
        "clean_max_hiband": 0.945,
        "clean_overrides": {"track_high_thresh": 0.5, "track_buffer": 60, "merge_iou": 0.5},
        # Original-ByteTraX ports: `merge_iou` absorbs a just-confirmed tracklet into a temporally disjoint
        # still-Lost track (0 disables); reconnect binds still-Lost tracks to unmatched spawn-eligible detections
        # by centre distance — `reconnect_dist` is the gate in units of the lost box's last-observed width,
        # toggled by `enable_reconnect` (off by default, for a fixed number of objects that do not enter or leave
        # the frame — it hurts scenes with real entries/exits in dense groups). `enable_reconnect: False` also
        # blocks any clean-regime `reconnect_dist` rebind.
        "reconnect_dist": 1.0,
        "enable_reconnect": False,
        # `enable_merge: False` turns merging off entirely (including the clean-regime `merge_iou` rebind).
        "merge_iou": 0.4,
        "enable_merge": True,
        "gmc_method": "sparseOptFlow",
        "gmc_downscale": 4,
        "gmc_every": 2,
        "gmc_motion_thresh": 4.0,
    }

    def __init__(self, args):
        """Initialize BYTETRAX from a tracker config, filling missing keys from `_DEFAULTS`."""
        for k, v in self._DEFAULTS.items():
            if not hasattr(args, k):
                setattr(args, k, v)
        args.with_reid = False  # ByteTraX is geometry/motion-only: no ReID encoder is ever built
        super().__init__(args)
        # Private copy so regime overrides written to `self.args` can't leak through a shared config
        # namespace into other tracker instances built from it.
        self.args = copy.copy(self.args)
        self.gmc = GMC(method=args.gmc_method, downscale=args.gmc_downscale)
        self.gmc_every = max(1, int(args.gmc_every))
        self.gmc_motion_thresh = float(args.gmc_motion_thresh)
        self.relax_thresh = args.relax_thresh
        self.relax_thresh_iso = args.relax_thresh_iso
        self.relax_unique = args.relax_unique
        self.crowd_iou = args.crowd_iou
        self.crowd_iou_lost = args.crowd_iou_lost
        self.penalty_graded = args.penalty_graded
        self.min_track_len_iso = args.min_track_len_iso
        self.new_track_adapt = args.new_track_adapt
        self.adapt_iso = args.adapt_iso
        self.clean_gate = float(args.clean_gate or 0.0)
        self.clean_warmup = max(1, int(args.clean_warmup))
        self.clean_min_frames = max(1, int(args.clean_min_frames))
        self.clean_min_dpf = float(args.clean_min_dpf or 0.0)
        self.clean_min_allconf = float(args.clean_min_allconf or 0.0)
        self.clean_max_hiband = float(args.clean_max_hiband if args.clean_max_hiband is not None else 1.0)
        self.clean_overrides = {}
        for k, v in dict(args.clean_overrides or {}).items():
            if (k == "merge_iou" and not args.enable_merge) or (k == "reconnect_dist" and not args.enable_reconnect):
                continue
            attr = self._REGIME_KEYS.get(k, k)
            if attr in self._REGIME_KEYS.values():
                self.clean_overrides[attr] = v
            else:
                LOGGER.warning(f"clean_overrides key {k!r} is not a rebindable knob, ignored")
        self.reconnect_dist = args.reconnect_dist if args.enable_reconnect else 0.0
        self.merge_iou = args.merge_iou if args.enable_merge else 0.0
        self._rebound = []
        self._hi_sum = 0.0
        self._hi_n = 0
        self._hi_det_n = 0
        self._det_n = 0
        self._sc_sum = 0.0
        self._regime_locked = False
        self._regime_backup = {}
        self._score_ema = None
        self._crowd = None
        self._anchors = []
        self._last_warp = None
        self._last_warp_static = False

    def _associate(self, cost, pool, dets):
        """Tight gate first; leftovers get a second pass on the residual cost out to `relax_thresh`.

        With `crowd_iou` set, non-Tracked rows stay eligible only while the track is isolated under
        `crowd_iou_lost`, and isolated track+detection pairs may match out to `relax_thresh_iso`.
        """
        matches, unmatched_tracks, unmatched_dets = super()._associate(cost, pool, dets)
        relax = self.relax_thresh
        iso_thr = relax
        if self.crowd_iou is not None and self.relax_thresh_iso:
            iso_thr = self.relax_thresh_iso
        if relax <= self.match_thr or not unmatched_tracks or not unmatched_dets:
            return matches, unmatched_tracks, unmatched_dets
        sub = cost[np.ix_(unmatched_tracks, unmatched_dets)]
        if self.crowd_iou is not None:
            track_nbrs, lost_nbrs, det_nbrs = self._crowding(pool, dets)
            lost_rows = [
                i for i, t in enumerate(unmatched_tracks) if pool[t].state != TrackState.Tracked and lost_nbrs[t] > 0
            ]
            sub[lost_rows, :] = np.inf
            if iso_thr > relax:
                iso_t = np.array([track_nbrs[t] == 0 for t in unmatched_tracks])
                iso_d = np.array([det_nbrs[j] <= 1 for j in unmatched_dets])
                iso_pair = iso_t[:, None] & iso_d[None, :]
                sub = np.where(iso_pair | (sub <= relax), sub, np.inf)
            relax = iso_thr
        if self.relax_unique:
            supported = sub < 1.0
            unique = (supported.sum(1, keepdims=True) == 1) & (supported.sum(0, keepdims=True) == 1) & supported
            sub = np.where(unique, sub, np.inf)
        extra, sub_ut, sub_ud = _iterative_associate(sub, relax, self.reduce_step)
        matches = matches + [[unmatched_tracks[i], unmatched_dets[j]] for i, j in extra]
        unmatched_tracks = [unmatched_tracks[i] for i in sub_ut]
        unmatched_dets = [unmatched_dets[j] for j in sub_ud]
        return matches, unmatched_tracks, unmatched_dets

    def _init_candidates(self, all_dets, unmatched_dets, n_high, n_low):
        """Also offer low-band detections, so `new_track_thresh` below `track_high_thresh` can start/confirm tracks."""
        return [all_dets[i] for i in unmatched_dets if i < n_high + n_low]

    def _tai_anchors(self, pool, activated):
        """Stash the TAI anchor list so `_spawn` can test spawn candidates for isolation."""
        self._anchors = super()._tai_anchors(pool, activated) + self._rebound
        return self._anchors

    def _rebind_lost(self, leftover, activated, refind, removed):
        """OCR rebind, then optionally merge fresh tracklets into and reconnect dets to still-Lost tracks.

        `merge_iou` absorbs a just-confirmed tracklet into a temporally disjoint still-Lost track
        (max IoU over predicted and last-observed boxes). `reconnect_dist` binds still-Lost tracks to
        unmatched spawn-eligible detections by centre distance in lost-box-width units. 0 disables each.
        """
        leftover = super()._rebind_lost(leftover, activated, refind, removed)
        self._rebound = []
        if not self.reconnect_dist and not self.merge_iou:
            return leftover
        lost = [t for t in self.lost_stracks if t.state == TrackState.Lost]
        if self.merge_iou > 0 and lost:
            new = [t for t in activated if t.confirmed_at == self.frame_id]
            if new:
                a = np.ascontiguousarray([t.xyxy for t in new], dtype=np.float32)
                b_pred = np.ascontiguousarray([t.xyxy for t in lost], dtype=np.float32)
                b_obs = np.ascontiguousarray([t.last_obs for t in lost], dtype=np.float32)
                iou = np.maximum(bbox_ioa(a, b_pred, iou=True), bbox_ioa(a, b_obs, iou=True))
                cost = 1.0 - iou
                bad = (np.array([y.cls for y in new])[:, None] != np.array([o.cls for o in lost])[None]) | (
                    np.array([o.frame_id for o in lost])[None] >= np.array([y.start_frame for y in new])[:, None]
                )
                cost[bad] = np.inf
                gate = 1.0 - self.merge_iou
                mg, _, _ = _iterative_associate(cost, gate, 0.0)
                for i, j in mg:
                    y, o = new[i], lost[j]
                    o.mean, o.covariance = y.mean.copy(), y.covariance.copy()
                    o.velocity = y.velocity
                    o._post_re_activate(y, self.frame_id, new_id=False)
                    y.mark_removed()
                    activated.remove(y)
                    removed.append(y)
                    refind.append(o)
                    self._rebound.append(o)
        if self.reconnect_dist > 0:
            lost = [t for t in lost if t.state == TrackState.Lost]  # exclude just-merged tracks
            dets = [d for d in leftover if d.score > self._new_track_thresh()]
            if lost and dets:
                a = np.ascontiguousarray([d.xyxy for d in dets], dtype=np.float32)
                b_pred = np.ascontiguousarray([t.xyxy for t in lost], dtype=np.float32)
                b_obs = np.ascontiguousarray([t.last_obs for t in lost], dtype=np.float32)
                c_det = (a[:, :2] + a[:, 2:]) / 2
                c_pred = (b_pred[:, :2] + b_pred[:, 2:]) / 2
                c_obs = (b_obs[:, :2] + b_obs[:, 2:]) / 2
                dist = np.minimum(
                    np.linalg.norm(c_pred[:, None] - c_det[None], axis=2),
                    np.linalg.norm(c_obs[:, None] - c_det[None], axis=2),
                )
                cost = dist / np.maximum(b_obs[:, 2] - b_obs[:, 0], 1e-6)[:, None]
                ratio = ((a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]))[None] / np.maximum(
                    (b_obs[:, 2] - b_obs[:, 0]) * (b_obs[:, 3] - b_obs[:, 1]), 1e-6
                )[:, None]
                bad = (ratio < 0.5) | (ratio > 2.0)  # area(det)/area(last_obs) outside [0.5, 2.0]
                bad |= np.array([o.cls for o in lost])[:, None] != np.array([d.cls for d in dets])[None]
                cost[bad] = np.inf
                rc, _, _ = _iterative_associate(cost, self.reconnect_dist, 0.0)
                hit = {dets[j] for _, j in rc}
                for i, j in rc:
                    lost[i].re_activate(dets[j], self.frame_id, new_id=False)
                    refind.append(lost[i])
                    self._rebound.append(lost[i])
                leftover = [d for d in leftover if d not in hit]
        return leftover

    def _crowding(self, pool, dets):
        """Track-vs-track and det-vs-track neighbour counts, memoized per frame and det list.

        Returns `(track_nbrs, lost_nbrs, det_nbrs)`: counts of tracks with IoU above `crowd_iou` (and
        `crowd_iou_lost` for the lost-row rule, falling back to `crowd_iou`) from one IoU matrix.
        """
        if self._crowd is None or self._crowd["fid"] != self.frame_id:
            self._crowd = {"fid": self.frame_id, "track_nbrs": None, "det_nbrs": {}}
        if self._crowd["track_nbrs"] is None:
            t = np.ascontiguousarray([x.xyxy for x in pool], dtype=np.float32)
            iou = bbox_ioa(t, t, iou=True) if len(t) else np.zeros((0, 0), dtype=np.float32)
            np.fill_diagonal(iou, 0.0)
            self._crowd["track_nbrs"] = (iou > self.crowd_iou).sum(1)
            lost_thr = self.crowd_iou_lost if self.crowd_iou_lost is not None else self.crowd_iou
            self._crowd["lost_nbrs"] = (iou > lost_thr).sum(1)
            self._crowd["pool_boxes"] = t
        key = id(dets)
        if key not in self._crowd["det_nbrs"]:
            t = self._crowd["pool_boxes"]
            n = (
                (
                    bbox_ioa(np.ascontiguousarray([d.xyxy for d in dets], dtype=np.float32), t, iou=True)
                    > self.crowd_iou
                ).sum(1)
                if len(dets) and len(t)
                else np.zeros(len(dets), dtype=np.int64)
            )
            self._crowd["det_nbrs"][key] = n
        return self._crowd["track_nbrs"], self._crowd["lost_nbrs"], self._crowd["det_nbrs"][key]

    def _low_penalty(self, pool, dets_low):
        """Scale the low-band penalty linearly from `penalty_p` at `track_low_thresh` down to 0 at `track_high_thresh`.

        With `crowd_iou` set, grading applies only to isolated detections (at most one neighbouring track).
        """
        if not self.penalty_graded:
            return self.penalty_p
        hi, lo = self.args.track_high_thresh, self.args.track_low_thresh
        scores = np.array([d.score for d in dets_low], dtype=np.float32)
        graded = self.penalty_p * (hi - scores) / (hi - lo)
        if self.crowd_iou is not None:
            _, _, det_nbrs = self._crowding(pool, dets_low)
            graded = np.where(det_nbrs <= 1, graded, self.penalty_p)
        return graded

    def _spawn(self, det):
        """Confirm isolated starts after `min_track_len_iso` hits; veto crowded adapt-born starts.

        Isolated candidates (no anchor within `crowd_iou`) confirm after `min_track_len_iso` hits instead of
        `min_track_len`. With `adapt_iso`, non-isolated candidates below the un-adapted `new_track_thresh` are
        vetoed (return False).
        """
        if self.crowd_iou is not None and (self.min_track_len_iso or self.adapt_iso):
            isolated = (
                not self._anchors
                or not (
                    bbox_ioa(
                        np.asarray(det.xyxy, dtype=np.float32)[None],
                        np.ascontiguousarray([a.xyxy for a in self._anchors], dtype=np.float32),
                        iou=True,
                    )
                    > self.crowd_iou
                ).any()
            )
            if isolated and self.min_track_len_iso:
                det.min_track_len = self.min_track_len_iso
            elif self.adapt_iso and not isolated and det.score < self.new_track_thresh:
                return False
        super()._spawn(det)
        return True

    def _frame_stats(self, scores):
        """EMA of the mean score above `track_low_thresh`, plus the high-band regime statistic.

        The clean-regime gate tracks the running mean of per-frame mean score among detections at
        or above `track_high_thresh`; once `clean_warmup` frames elapsed with at least
        `clean_min_frames` high-band frames seen, the regime locks: on "clean" (mean >=
        `clean_gate` and mean dets/frame >= `clean_min_dpf`) the knobs listed in
        `clean_overrides` are rebound for the rest of the stream, on "default" nothing changes.
        """
        if self.new_track_adapt:
            above = scores[scores > self.args.track_low_thresh]
            if len(above):
                m = float(above.mean())
                self._score_ema = m if self._score_ema is None else 0.95 * self._score_ema + 0.05 * m
        if not self.clean_gate or self._regime_locked or not self.clean_overrides:
            return
        self._det_n += len(scores)
        self._sc_sum += float(scores.sum())
        hi = scores[scores >= self.args.track_high_thresh]
        self._hi_det_n += len(hi)
        if len(hi):
            self._hi_sum += float(hi.mean())
            self._hi_n += 1
        if self.frame_id >= self.clean_warmup and self._hi_n >= self.clean_min_frames:
            self._regime_locked = True
            if (
                self._hi_sum / self._hi_n >= self.clean_gate
                and self._det_n / self.frame_id >= self.clean_min_dpf
                and self._sc_sum / max(1, self._det_n) >= self.clean_min_allconf
                and self._hi_det_n / max(1, self._det_n) <= self.clean_max_hiband
            ):
                for attr, val in self.clean_overrides.items():
                    target, name = (self.args, attr[5:]) if attr.startswith("args.") else (self, attr)
                    self._regime_backup[attr] = getattr(target, name)
                    setattr(target, name, val)
                LOGGER.info(f"clean regime locked (hi-conf mean {self._hi_sum / self._hi_n:.3f})")

    def _new_track_thresh(self):
        """Cap TAI initiation at `new_track_adapt` x the running mean detection score."""
        if self.new_track_adapt and self._score_ema is not None:
            return min(self.new_track_thresh, self.new_track_adapt * self._score_ema)
        return self.new_track_thresh

    def _lost_cost(self, tracks: list[BXTrack], dets: list[BXTrack]) -> np.ndarray:
        """Observation-centric rebind cost: IoU distance to each track's last observed (camera-warped) box."""
        boxes_a = np.ascontiguousarray([t.last_obs for t in tracks], dtype=np.float32)
        boxes_b = np.ascontiguousarray([d.xyxy for d in dets], dtype=np.float32)
        iou_sim = bbox_ioa(boxes_a, boxes_b, iou=True)
        return np.where(iou_sim > 0, 1.0 - iou_sim, 1.0).astype(np.float32)

    def _apply_gmc(self, img: np.ndarray, detections: list, pools: list[list[BXTrack]]) -> None:
        """Warp `pools` by the current camera affine, re-estimating it every `gmc_every` frames while the camera is static.

        Reuse is gated on the last measured warp being near identity: static-camera stretches skip re-estimation,
        but once camera motion is measured every frame gets a fresh warp.
        """
        if self._last_warp is None or not self._last_warp_static or (self.frame_id - 1) % self.gmc_every == 0:
            try:
                warp = self.gmc.apply(img, [det.xyxy for det in detections])
            except Exception as e:
                LOGGER.warning(f"GMC failed, falling back to identity: {e}")
                warp = np.eye(2, 3)
            a = np.asarray(warp, dtype=np.float64)
            deviation = np.hypot(a[0, 2], a[1, 2]) + np.abs(a[:2, :2] - np.eye(2)).max() * max(img.shape[:2])
            self._last_warp_static = bool(deviation < self.gmc_motion_thresh)
            self._last_warp = warp
        for pool in pools:
            BXTrack.multi_gmc(pool, self._last_warp)

    def reset(self) -> None:
        """Clear all tracker state including the cached GMC warp and the locked regime."""
        super().reset()
        for attr, val in self._regime_backup.items():
            target, name = (self.args, attr[5:]) if attr.startswith("args.") else (self, attr)
            setattr(target, name, val)
        self._regime_backup = {}
        self._hi_sum = 0.0
        self._hi_n = 0
        self._hi_det_n = 0
        self._det_n = 0
        self._sc_sum = 0.0
        self._regime_locked = False
        self._score_ema = None
        self._crowd = None
        self._anchors = []
        self._rebound = []
        self._last_warp = None
        self._last_warp_static = False
