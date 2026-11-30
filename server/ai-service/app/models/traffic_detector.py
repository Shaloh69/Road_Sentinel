from ultralytics import YOLO
import cv2
import math
import time
import numpy as np
from typing import List, Dict, Any, Optional
from collections import deque
import statistics
import logging

logger = logging.getLogger(__name__)


class TrafficDetector:
    """
    YOLOv8-based traffic detector for vehicle detection and classification
    """

    # Vehicle class mappings (COCO dataset) - used for fallback model
    COCO_VEHICLE_CLASSES = {
        2: 'car',
        3: 'motorcycle',
        5: 'bus',
        7: 'truck',
        1: 'bicycle'
    }

    # Per-camera IoU tracker: {camera_id: {track_id: {bbox, time, class}}}
    # Tracks are pruned after TRACK_TTL seconds without a match.
    TRACK_TTL  = 2.0    # seconds before a track is dropped

    # ── Stationary vehicles and counting once (2026-11-28) ────────────────────
    # A parked car is detected in every frame ("car 83% - 0.2 km/h") and was
    # counted, boxed and lit the sign like traffic. A track whose median speed
    # is below STATIONARY_KMH is flagged 'stationary'; it clears only once the
    # median reaches MOVING_KMH, so jitter around the threshold cannot flicker.
    STATIONARY_KMH = 3.0
    MOVING_KMH     = 6.0
    # A parked car's detection drops out now and then (occlusion, a confidence
    # dip). With the 2 s TTL its track died and it came back as a NEW vehicle,
    # i.e. counted again. Stationary tracks are kept this long instead, and
    # across such a gap they are matched by IoU only (their box does not move),
    # never by the nearest-centre fallback.
    STATIONARY_TTL = 30.0

    # ── Confirmed vehicles (2026-11-29) ───────────────────────────────────────
    # The model boxes fixed roadside objects (the concrete barrier on the
    # bottom-left shoulder as "truck 0.63" / "motorcycle 0.55", see
    # docs/TRAINING.md), and every box was counted and drawn from its FIRST
    # frame, before anything about it was known. Night of 2026-11-28: 70% of
    # counted "vehicles" were a single row with no speed, many at the same few
    # pixels. A track is CONFIRMED, and only then counted, drawn and posted,
    # once it has been seen in CONFIRM_FRAMES frames, has a measured speed
    # (when the camera is calibrated at all), and its centre has travelled
    # CONFIRM_TRAVEL of its box's short side from where it was first seen. A
    # phantom drifts in place (5-6 px on ~100 px boxes, measured); a passing
    # vehicle crosses its own size within a second. Once confirmed, a track
    # stays confirmed.
    CONFIRM_FRAMES = 3
    CONFIRM_TRAVEL = 0.25
    # ...and never less than this many pixels: a quarter of a SMALL box is a
    # few px, inside jitter (CAM-A's recurring 26x17 phantom moved 4.5 px
    # between frames; the barrier drifted 5-6 px). A tyre on the road
    # confirmed without this floor.
    CONFIRM_MIN_PX = 12
    # ...within this long of first being seen, and never after the track was
    # once flagged stationary. Replayed, real vehicles confirmed 0.3-2.2 s in.
    # A long-parked car or phantom can still "travel" when a passing vehicle's
    # box is matched into its track: four such tracks (alive 33-144 s)
    # confirmed with readings of 107-110 km/h, and would have been counted.
    CONFIRM_WITHIN = 4.0
    # Speed alone does NOT confirm: tried (median >= 15 km/h), it confirmed a
    # house — box jitter on a large box briefly read past 15 km/h.

    # Why so many real vehicles were single sightings with no speed: the
    # model scores a real car at night around the threshold (median 0.36 on
    # the night clip, docs/TRAINING.md), so it crossed 0.5 in one frame,
    # dropped below, crossed again — every crossing a new one-frame track.
    # Clear, sharp cars in the 2026-11-28 recordings were tracked for exactly
    # one frame. As in ByteTrack, boxes down to TRACK_CONF are detected too,
    # but they may only EXTEND a track a confident box started; alone they
    # are discarded, so they can never add a vehicle or a phantom.
    TRACK_CONF = 0.30

    # ── Speed-estimation guards ───────────────────────────────────────────────
    # Raised from 0.25. A loose IoU lets a NEW vehicle appearing near where an
    # old one was inherit that track, and the "distance moved" then measured is
    # the gap between two different vehicles. That was producing readings like
    # "Car at 187 km/h" on a barangay road.
    IOU_THRESH = 0.35

    # A vehicle's bounding box cannot double or halve between consecutive
    # frames. When it does, the match is almost certainly an identity switch,
    # so the pair is unusable for speed even if the IoU passed.
    MAX_SIZE_RATIO = 1.8

    # dt here is the interval between frames ARRIVING at the AI service, not
    # between captures. Adaptive sampling, network jitter and GPU queueing all
    # stretch it, and speed divides by it — so a small dt inflates the result.
    # Samples outside this band are discarded rather than trusted.
    MIN_DT = 0.08       # below this, timing noise dominates the measurement
    MAX_DT = 1.50       # above this, association across the gap is unreliable

    # Speed is measured against the track's position about this long ago, not
    # the previous frame. At the 15 fps the server-side ingest analyses
    # (2026-11-28), consecutive frames are 67 ms apart — under MIN_DT, so every
    # pair was rejected — and a vehicle moves only a few pixels per frame, where
    # box jitter dominates. At the old 1-4 fps the previous frame is already
    # older than this, so behaviour there is unchanged.
    SPEED_BASELINE = 0.30

    # No speed samples from a box actually cut off by the frame border (the
    # `_cut` flag: within EDGE_MARGIN px of ANY side), on either end of the
    # pair. While a vehicle leaves the frame its box shrinks from one side and
    # the box centre slides with that edge, which reads as extra motion: live
    # on 2026-11-30, boxes at Camera A's bottom-left read ~50 km/h for vehicles
    # measured at ~10 km/h further up. The track keeps the speed it was
    # measured at while fully in view.
    # NOT the wider `_edge` band (bottom 8%, for direction): a big vehicle close
    # to the camera sits in that band almost all the time, so using it left
    # such vehicles with no speed, hence never confirmed, hence never boxed
    # (replay of Camera A, 2026-11-30).
    SPEED_SKIP_EDGE = True

    # Nothing on this road travels faster than this. A sample above it is
    # evidence the estimate is wrong, not evidence of a very fast vehicle.
    MAX_PLAUSIBLE_KMH = 120.0

    # Report a speed only after this many usable samples, and report the MEDIAN
    # of the recent window rather than the latest reading. One bad frame pair
    # can no longer become a "critical speeding" incident on its own — which is
    # exactly how the bogus incidents were being generated.
    SPEED_WINDOW      = 7
    # 2, not 3: at the ~1-4 fps the AI actually gets per camera, a vehicle is
    # in view for only a handful of analysed frames, and 3 pairs were almost
    # never reached (2026-11-17: 3 of 300 detections had a speed).
    MIN_SPEED_SAMPLES = 2

    def __init__(self, model_path: str, device: str = 'cuda', confidence: float = 0.75):
        self.device = device
        self.confidence = confidence
        self.is_custom_model = False
        self._trackers: Dict[str, Dict[str, dict]] = {}  # per-camera tracking state
        self._next_id: Dict[str, int] = {}
        # Track ids restart at 0 with the process; the start time makes the
        # vehicle_id written to the DB unique across AI restarts.
        self._epoch = int(time.time())

        # Per-camera homography cache: camera_id -> (raw_points_dict, 3x3 matrix).
        # Recomputed only when the stored calibration for that camera changes,
        # so a normal detect() call is just a cache lookup, not a re-solve.
        self._homography_cache: Dict[str, tuple] = {}

        try:
            # Load YOLOv8 model
            self.model = YOLO(model_path)
            self.model.to(device)

            # Check if custom model (not COCO-based)
            model_classes = self.model.names
            if model_classes and 0 in model_classes:
                # Check if class 0 is a vehicle type (custom model)
                first_class = model_classes[0].lower()
                if first_class in ['car', 'vehicle', 'truck', 'motorcycle', 'bus', 'bike']:
                    self.is_custom_model = True
                    logger.info(f"Custom vehicle model detected with classes: {model_classes}")

            logger.info(f"Traffic model loaded successfully on {device}")
        except Exception as e:
            logger.error(f"Failed to load traffic model: {e}")
            # Fallback to pretrained YOLO model
            logger.info("Loading pretrained YOLOv8n model as fallback...")
            self.model = YOLO('yolov8n.pt')
            self.model.to(device)
            self.is_custom_model = False

    # ── IoU tracker helpers ───────────────────────────────────────────────────

    @staticmethod
    def _iou(a: dict, b: dict) -> float:
        ax1, ay1 = a['x'], a['y']
        ax2, ay2 = ax1 + a['width'], ay1 + a['height']
        bx1, by1 = b['x'], b['y']
        bx2, by2 = bx1 + b['width'], by1 + b['height']
        ix1, iy1 = max(ax1, bx1), max(ay1, by1)
        ix2, iy2 = min(ax2, bx2), min(ay2, by2)
        if ix2 <= ix1 or iy2 <= iy1:
            return 0.0
        inter = (ix2 - ix1) * (iy2 - iy1)
        union = a['width'] * a['height'] + b['width'] * b['height'] - inter
        return inter / union if union > 0 else 0.0

    @staticmethod
    def _center_speed(prev_bbox: dict, curr_bbox: dict,
                      dt: float, ppm: float) -> Optional[float]:
        if dt <= 0 or ppm <= 0:
            return None
        pcx = prev_bbox['x'] + prev_bbox['width']  / 2
        pcy = prev_bbox['y'] + prev_bbox['height'] / 2
        ccx = curr_bbox['x'] + curr_bbox['width']  / 2
        ccy = curr_bbox['y'] + curr_bbox['height'] / 2
        px_dist = math.sqrt((ccx - pcx) ** 2 + (ccy - pcy) ** 2)
        return round((px_dist / ppm / dt) * 3.6, 1)  # km/h

    def _plausible_pair(self, prev_bbox: dict, curr_bbox: dict, dt: float) -> bool:
        """Reject frame pairs that cannot describe one vehicle moving."""
        if not (self.MIN_DT <= dt <= self.MAX_DT):
            return False

        prev_area = max(prev_bbox['width'] * prev_bbox['height'], 1e-6)
        curr_area = max(curr_bbox['width'] * curr_bbox['height'], 1e-6)
        ratio = max(prev_area / curr_area, curr_area / prev_area)

        return ratio <= self.MAX_SIZE_RATIO

    def _smoothed_speed(self, track: dict, sample: Optional[float]) -> Optional[float]:
        """Add a sample to the track's window and return a trustworthy speed.

        Returns None until enough samples have accumulated, so a vehicle is
        never assigned a speed from a single frame pair. The median is used
        rather than the mean because one wild outlier — the usual failure mode
        here — moves a mean a long way and a median hardly at all.
        """
        if sample is None or not (0.0 <= sample <= self.MAX_PLAUSIBLE_KMH):
            return None

        window = track.setdefault('speeds', deque(maxlen=self.SPEED_WINDOW))
        window.append(sample)

        if len(window) < self.MIN_SPEED_SAMPLES:
            return None

        return round(statistics.median(window), 1)

    # Showing a speed and ACTING on it are separate. A speed is shown after
    # MIN_SPEED_SAMPLES (2), but a speeding incident — which lights SLOW DOWN —
    # needs a "stable" speed: >= STABLE_SAMPLES samples all within
    # STABLE_SPREAD of their median. Measured on a road clip at 2 fps, the
    # nearest-centre matching took coverage from 4% to 33% but also produced a
    # 92 km/h reading (two same-class vehicles linked); a single mismatch is one
    # wild sample beside sane ones, which this rejects.
    STABLE_SAMPLES = 3
    STABLE_SPREAD  = 0.25

    def _speed_stable(self, track: dict) -> bool:
        window = track.get('speeds') or []
        if len(window) < self.STABLE_SAMPLES:
            return False
        med = statistics.median(window)
        return med > 0 and all(abs(v - med) <= self.STABLE_SPREAD * med for v in window)

    # ── Direction (approaching vs leaving) ────────────────────────────────────
    # Each camera faces OUTWARD from the blind curve, so one car driving
    # through is seen by BOTH: approaching camera B, then leaving past camera A
    # seconds later. Without direction, that single car looked like vehicles
    # on both approaches at once and lit both signs VEHICLE INCOMING (reported
    # 2026-11-03). A vehicle driving toward an outward-facing camera grows in
    # the frame; one driving away shrinks. Compared against the box height when
    # the track was first seen, so one jittery frame cannot flip it.
    APPROACH_GROWTH = 1.15   # height >= 115% of first sighting -> approaching
    LEAVE_SHRINK    = 0.87   # height <= 87% of first sighting  -> leaving
    # A box touching the frame edge shows only part of the vehicle, so its size
    # says nothing about distance. Checked on a real Camera B clip: vehicles
    # passing UNDER the camera from behind (i.e. leaving) enter at the bottom
    # edge and their visible part grows, and were labelled "approaching" — one
    # even showed its red tail light. Edge boxes are therefore never used,
    # neither as the first sighting nor as a comparison.
    EDGE_MARGIN = 4          # px, top/left/right
    # The bottom edge needs far more: it is where vehicles emerge from under the
    # camera, and a 4 px margin still let one through (box bottom at 473 of 480
    # px, rear still out of frame) labelled "approaching" one second before the
    # same vehicle was correctly "leaving". An approaching car has already shown
    # its growth from far away before it gets this low, so nothing is lost.
    EDGE_MARGIN_BOTTOM = 0.08   # fraction of frame height

    # Second cue, steadier than size: where the box BOTTOM moves. With these
    # outward-facing cameras a vehicle driving away climbs the frame and one
    # coming closer descends. Size alone mislabelled two vehicles that were
    # visibly leaving (tail lights, number plate) as "approaching" — a turning
    # car's box changes shape.
    MOVE_FRAC = 0.04         # bottom moved >= 4% of frame height

    def _note_direction(self, track: dict, det: dict) -> None:
        """Label a track 'leaving' / 'approaching' from its full-view history.

        Asymmetric on purpose. Only 'leaving' changes behaviour (Node and the
        speeding check skip those vehicles); 'approaching' is treated like
        unknown. A false 'leaving' would hide a real oncoming car, so it needs
        an unambiguous signal: moved up OR shrank, and NOT moving down.
        """
        if det.get('_edge'):
            return
        b = det['bbox']
        curr_h, curr_bottom = b['height'], b['y'] + b['height']
        if not track.get('first_h'):
            track['first_h'] = curr_h            # first FULLY visible sighting
            track['first_bottom'] = curr_bottom
            return
        if curr_h <= 0:
            return
        ratio = curr_h / track['first_h']
        moved = (curr_bottom - track['first_bottom']) / max(det.get('_fh', 480), 1)
        down, up = moved >= self.MOVE_FRAC, moved <= -self.MOVE_FRAC

        if (up or ratio <= self.LEAVE_SHRINK) and not down:
            track['direction'] = 'leaving'
        elif down and ratio >= 1.0:
            track['direction'] = 'approaching'
        if track.get('direction'):
            det['direction'] = track['direction']

    # Nearest-centre fallback for matching. Overlap (IoU) alone fails at the
    # ~1 fps the AI gets per camera: a passing vehicle moves further than its own
    # width between analysed frames, so consecutive boxes barely overlap, every
    # frame started a new track, and no speed was ever measured (2026-11-17).
    MATCH_DIST_FACTOR = 1.5   # max centre jump, in multiples of the larger box side
    CLASS_FREE_DT     = 0.5   # s: below this gap, a class change may still match

    def _match_track(self, det: dict, tracks: dict, matched: set,
                     now: Optional[float] = None):
        """Best existing track for det: highest IoU above IOU_THRESH, else the
        nearest track centre within MATCH_DIST_FACTOR box sizes, of plausible
        size and the same class."""
        best_id, best_iou = None, self.IOU_THRESH
        for tid, track in tracks.items():
            if tid in matched:
                continue
            iou = self._iou(det['bbox'], track['bbox'])
            if iou > best_iou:
                best_iou, best_id = iou, tid
        if best_id:
            return best_id

        b = det['bbox']
        cx, cy = b['x'] + b['width'] / 2, b['y'] + b['height'] / 2
        best_d = None
        for tid, track in tracks.items():
            if tid in matched:
                continue
            # Same class required across a real gap, where two vehicles could
            # be confused. Not between near-consecutive frames: at night the
            # model flips one vehicle between car/truck/motorcycle frame to
            # frame, and each flip started a NEW track — one car became 3-4
            # short tracks, too short for a speed (night recordings, 2026-11-28).
            if (track.get('class') != det.get('class')
                    and (now is None or now - track['time'] > self.CLASS_FREE_DT)):
                continue
            if now is not None and now - track['time'] > self.TRACK_TTL:
                continue  # a stationary track kept past the normal TTL
            t = track['bbox']
            pa = max(t['width'] * t['height'], 1e-6)
            ca = max(b['width'] * b['height'], 1e-6)
            if max(pa / ca, ca / pa) > self.MAX_SIZE_RATIO:
                continue
            d = math.hypot(cx - (t['x'] + t['width'] / 2), cy - (t['y'] + t['height'] / 2))
            limit = self.MATCH_DIST_FACTOR * max(t['width'], t['height'], b['width'], b['height'])
            if d <= limit and (best_d is None or d < best_d):
                best_d, best_id = d, tid
        return best_id

    def _speed_ref(self, track: dict, now: float, det: dict):
        """(time, bbox) to measure speed against: the newest history entry at
        least SPEED_BASELINE old, else the oldest one; None if there is none,
        or if `det` is cut off by the frame edge (SPEED_SKIP_EDGE)."""
        if self.SPEED_SKIP_EDGE and det.get('_cut'):
            return None
        hist = track.get('hist')
        if not hist:
            return None
        ref = hist[0]
        for t, b in hist:
            if now - t >= self.SPEED_BASELINE:
                ref = (t, b)
            else:
                break
        return ref

    def _remember(self, track: dict, now: float, det: dict) -> None:
        """History is only a speed reference, so edge-cut boxes stay out of it
        (SPEED_SKIP_EDGE)."""
        if self.SPEED_SKIP_EDGE and det.get('_cut'):
            return
        track.setdefault('hist', deque(maxlen=48)).append((now, det['bbox']))

    def _prune(self, tracks: dict, now: float) -> None:
        for tid in [tid for tid, t in tracks.items()
                    if now - t['time'] > (self.STATIONARY_TTL if t.get('stationary')
                                          else self.TRACK_TTL)]:
            del tracks[tid]

    def _note_motion(self, track: dict, det: dict, can_speed: bool) -> None:
        """Attach the vehicle id, speed, stationary and confirmed flags to det."""
        window = track.get('speeds') or []
        if len(window) >= self.MIN_SPEED_SAMPLES:
            med = statistics.median(window)
            if med < self.STATIONARY_KMH:
                track['stationary'] = True
                track['was_stationary'] = True   # see CONFIRM_WITHIN
            elif med >= self.MOVING_KMH:
                track['stationary'] = False
            # Speed belongs to the vehicle, not the frame: a frame whose own
            # pair was rejected (dt out of band, box jump) still carries the
            # track's speed instead of none.
            det.setdefault('speed', round(med, 1))
        if not track.get('confirmed'):
            track['confirmed'] = self._confirmable(track, det, can_speed)
        det['vehicle_id'] = track['vid']
        det['stationary'] = bool(track.get('stationary'))
        det['confirmed'] = bool(track['confirmed'])

    def _confirmable(self, track: dict, det: dict, can_speed: bool) -> bool:
        """See CONFIRM_FRAMES: seen enough, has a speed, and really travelled."""
        if track.get('seen', 1) < self.CONFIRM_FRAMES or track.get('was_stationary'):
            return False
        if track['time'] - track.get('born', track['time']) > self.CONFIRM_WITHIN:
            return False
        if can_speed and len(track.get('speeds') or []) < self.MIN_SPEED_SAMPLES:
            return False
        fx, fy, first_side = track['first_c']
        cx, cy = self._bbox_center(det['bbox'])
        # The box's SHORT side, first sighting or now, whichever is smaller:
        # a car approaching from far away (small box whose centre moves slowly
        # while it grows) is not held back by its later, bigger size.
        side = max(min(first_side, det['bbox']['width'], det['bbox']['height']), 1)
        return math.hypot(cx - fx, cy - fy) >= max(self.CONFIRM_TRAVEL * side,
                                                    self.CONFIRM_MIN_PX)

    def _new_track(self, camera_id: str, tracks: dict, det: dict, now: float) -> None:
        n = self._next_id.get(camera_id, 0)
        self._next_id[camera_id] = n + 1
        b = det['bbox']
        cx, cy = self._bbox_center(b)
        tracks[str(n)] = {'bbox': b, 'time': now, 'class': det['class'],
                          'vid': f"{camera_id}-{self._epoch}-{n}",
                          'seen': 1, 'born': now, 'first_c': (cx, cy, min(b['width'], b['height']))}
        self._remember(tracks[str(n)], now, det)
        self._note_direction(tracks[str(n)], det)  # records first full sighting
        det['vehicle_id'] = tracks[str(n)]['vid']
        det['stationary'] = False
        det['confirmed'] = False
        det['new_vehicle'] = True

    def _update_tracks(self, camera_id: str, detections: list, ppm: float,
                       now: Optional[float] = None) -> None:
        """Match detections to existing tracks; attach speed; prune stale tracks.

        `now` is the frame's CAPTURE time when the Pi sends one. Using arrival
        time folded 100-400 ms of network jitter into every dt, and so into
        every speed."""
        now    = now or time.time()
        tracks = self._trackers.setdefault(camera_id, {})

        self._prune(tracks, now)

        matched: set[str] = set()
        for det in detections:
            best_id = self._match_track(det, tracks, matched, now)

            if best_id and now <= tracks[best_id]['time']:
                # Older than what this track already holds (two frames were in
                # flight and arrived out of order): skip, keep the newer state.
                matched.add(best_id)
                self._note_motion(tracks[best_id], det, ppm > 0)
                continue
            if best_id:
                track = tracks[best_id]
                ref = self._speed_ref(track, now, det)
                ref_t, ref_b = ref or (now, det['bbox'])
                dt    = now - ref_t
                if ref and self._plausible_pair(ref_b, det['bbox'], dt):
                    smoothed = self._smoothed_speed(
                        track, self._center_speed(ref_b, det['bbox'], dt, ppm))
                    if smoothed is not None:
                        det['speed'] = smoothed
                        det['speed_stable'] = self._speed_stable(track)
                self._note_direction(track, det)
                track['seen'] = track.get('seen', 1) + 1
                self._note_motion(track, det, ppm > 0)
                track['bbox'] = det['bbox']
                track['time'] = now
                self._remember(track, now, det)
                matched.add(best_id)
            elif det.get('_low'):
                det['_drop'] = True   # see TRACK_CONF: may only extend a track
            else:
                self._new_track(camera_id, tracks, det, now)

    # ── Homography (perspective-corrected) speed ──────────────────────────────
    # Raw pixel-distance speed (_update_tracks above) is systematically wrong
    # depending on where in frame a vehicle is tracked: perspective distortion
    # means a vehicle far from the camera covers fewer pixels per real meter
    # than one close to the camera. When a camera has been calibrated (4 image
    # points mapped to their real-world road-plane coordinates via the
    # Cameras page Calibration Tool — same convention as
    # inference/camera_calibration.py's calibrate_perspective()), transform
    # tracked points into real-world meters first, then measure distance there.

    def _get_homography_matrix(self, camera_id: str, homography_points: dict):
        """Return a cached (or freshly solved) 3x3 perspective transform, or
        None if homography_points is missing/malformed."""
        image_points = homography_points.get('image_points')
        real_points  = homography_points.get('real_points')
        if not image_points or not real_points or len(image_points) != 4 or len(real_points) != 4:
            logger.warning(f"[{camera_id}] homography_points must have exactly 4 "
                            f"image_points and 4 real_points — ignoring")
            return None

        cached = self._homography_cache.get(camera_id)
        if cached and cached[0] == homography_points:
            return cached[1]

        # A crossed outline (corners clicked out of order, like CAM-A-001's
        # saved one on 2026-11-29) still solves, but maps the road inside out:
        # one car read 19 km/h through it and 9 km/h through the same corners
        # in order. Refuse it; detect() then falls back to pixels_per_meter.
        # Cached as None so the warning is logged once, not every frame.
        if not self._convex_quad(image_points):
            logger.warning(f"[{camera_id}] calibration outline is crossed (corners out of "
                           f"order) — ignoring it, using pixels_per_meter. Redo it on "
                           f"the Cameras page.")
            self._homography_cache[camera_id] = (homography_points, None)
            return None

        try:
            src = np.array(image_points, dtype=np.float32)
            dst = np.array(real_points, dtype=np.float32)
            matrix = cv2.getPerspectiveTransform(src, dst)
        except Exception as exc:
            logger.error(f"[{camera_id}] Failed to solve homography: {exc}")
            return None

        self._homography_cache[camera_id] = (homography_points, matrix)
        logger.info(f"[{camera_id}] Homography (re)computed from calibration points")
        return matrix

    @staticmethod
    def _convex_quad(points) -> bool:
        """True if the 4 points, in order, outline a convex quadrilateral:
        every turn has the same sign. Same rule as the Calibration Tool."""
        turns = []
        for i in range(4):
            (ax, ay), (bx, by), (cx, cy) = points[i], points[(i + 1) % 4], points[(i + 2) % 4]
            turns.append((bx - ax) * (cy - by) - (by - ay) * (cx - bx))
        return all(t > 0 for t in turns) or all(t < 0 for t in turns)

    @staticmethod
    def _bbox_center(bbox: dict) -> tuple:
        return (bbox['x'] + bbox['width'] / 2, bbox['y'] + bbox['height'] / 2)

    @staticmethod
    def _transform_point(matrix: np.ndarray, point: tuple) -> tuple:
        """Map an (x, y) image-pixel point to real-world (x, y) meters."""
        pt = np.array([[[point[0], point[1]]]], dtype=np.float32)
        out = cv2.perspectiveTransform(pt, matrix)
        return float(out[0][0][0]), float(out[0][0][1])

    @staticmethod
    def _bbox_ground(bbox: dict) -> tuple:
        """Bottom-centre: where the vehicle meets the road."""
        return (bbox['x'] + bbox['width'] / 2, bbox['y'] + bbox['height'])

    def _homography_speed(self, matrix: np.ndarray, prev_bbox: dict,
                           curr_bbox: dict, dt: float) -> Optional[float]:
        # The homography maps the ROAD plane, so it is applied to the point
        # where the vehicle touches the road, not the box centre. A far
        # vehicle's centre sits well above the road and projects far beyond
        # the calibrated area, where a few pixels of jitter are metres: Camera A
        # read 82-89 km/h at the far end after its outline was fixed
        # (2026-11-30), while the same tracks end to end were 5-30 km/h.
        if dt <= 0:
            return None
        prev_real = self._transform_point(matrix, self._bbox_ground(prev_bbox))
        curr_real = self._transform_point(matrix, self._bbox_ground(curr_bbox))
        distance_m = math.sqrt(
            (curr_real[0] - prev_real[0]) ** 2 + (curr_real[1] - prev_real[1]) ** 2
        )
        return round((distance_m / dt) * 3.6, 1)  # km/h

    def _update_tracks_homography(self, camera_id: str, detections: list,
                                   matrix: np.ndarray, now: Optional[float] = None) -> None:
        """Same matching/track-lifecycle logic as _update_tracks, but speed
        is computed from homography-transformed (real-world meter) coordinates
        instead of raw pixel distance / pixels_per_meter."""
        now    = now or time.time()
        tracks = self._trackers.setdefault(camera_id, {})

        self._prune(tracks, now)

        matched: set[str] = set()
        for det in detections:
            best_id = self._match_track(det, tracks, matched, now)

            if best_id and now <= tracks[best_id]['time']:
                # Older than what this track already holds (two frames were in
                # flight and arrived out of order): skip, keep the newer state.
                matched.add(best_id)
                self._note_motion(tracks[best_id], det, True)
                continue
            if best_id:
                track = tracks[best_id]
                ref = self._speed_ref(track, now, det)
                ref_t, ref_b = ref or (now, det['bbox'])
                dt    = now - ref_t
                if ref and self._plausible_pair(ref_b, det['bbox'], dt):
                    smoothed = self._smoothed_speed(
                        track,
                        self._homography_speed(matrix, ref_b, det['bbox'], dt))
                    if smoothed is not None:
                        det['speed'] = smoothed
                        det['speed_stable'] = self._speed_stable(track)
                        det['speed_source'] = 'homography'
                self._note_direction(track, det)
                track['seen'] = track.get('seen', 1) + 1
                self._note_motion(track, det, True)
                track['bbox'] = det['bbox']
                track['time'] = now
                self._remember(track, now, det)
                matched.add(best_id)
            elif det.get('_low'):
                det['_drop'] = True   # see TRACK_CONF: may only extend a track
            else:
                self._new_track(camera_id, tracks, det, now)

    def detect(self, image_bytes: bytes, confidence: float = None,
               camera_id: str = "default", pixels_per_meter: float = 0.0,
               homography_points: Optional[dict] = None,
               captured_at: Optional[float] = None) -> List[Dict[str, Any]]:
        """
        Detect vehicles in image. Speed is attached to each detection as
        'speed' (km/h) when either calibration is available:
          - homography_points (preferred, perspective-corrected): a dict with
            'image_points' and 'real_points', each 4 [x, y] pairs — see
            _get_homography_matrix() above.
          - pixels_per_meter > 0 (fallback, simpler): raw pixel-distance / ppm.
        """
        try:
            # Use provided confidence or default
            conf_threshold = confidence if confidence is not None else self.confidence

            # Decode image
            nparr = np.frombuffer(image_bytes, np.uint8)
            image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

            if image is None:
                logger.error("Failed to decode image")
                return []

            # Run inference - filter by COCO vehicle classes only for fallback model
            if self.is_custom_model:
                # Custom model: detect all classes (model is trained for vehicles)
                results = self.model.predict(
                    source=image,
                    conf=min(conf_threshold, self.TRACK_CONF),
                    iou=0.45,
                    # One box per vehicle: NMS across classes, not within each.
                    # Per-class NMS kept a "car" AND a "truck" box on the same
                    # vehicle when the model scored both (reported 2026-11-28).
                    agnostic_nms=True,
                    verbose=False
                )
            else:
                # COCO model: filter to vehicle classes only
                results = self.model.predict(
                    source=image,
                    conf=min(conf_threshold, self.TRACK_CONF),
                    iou=0.45,
                    classes=list(self.COCO_VEHICLE_CLASSES.keys()),
                    agnostic_nms=True,
                    verbose=False
                )

            detections = []

            # Process results
            if len(results) > 0:
                result = results[0]
                boxes = result.boxes

                for box in boxes:
                    # Get box coordinates
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()

                    # Get class and confidence
                    cls = int(box.cls[0].cpu().numpy())
                    conf = float(box.conf[0].cpu().numpy())

                    # Map class to vehicle type
                    if self.is_custom_model:
                        # Use model's class names directly
                        vehicle_type = self.model.names.get(cls, 'unknown')
                    else:
                        # Use COCO mapping
                        vehicle_type = self.COCO_VEHICLE_CLASSES.get(cls, 'unknown')

                    detection = {
                        'class': vehicle_type,
                        'confidence': round(conf, 3),
                        'bbox': {
                            'x': int(x1),
                            'y': int(y1),
                            'width': int(x2 - x1),
                            'height': int(y2 - y1)
                        }
                    }

                    detection['_low'] = conf < conf_threshold
                    detections.append(detection)

            logger.debug(f"Detected {len(detections)} vehicles")

            # Speed estimation via per-camera IoU tracker — homography (if
            # calibrated) takes priority over the simpler pixels_per_meter estimate.
            # Confident boxes claim tracks first (the matcher is greedy).
            detections.sort(key=lambda d: d['confidence'], reverse=True)
            if detections:
                # Flag boxes cut off by the frame edge; _note_direction ignores
                # them (see EDGE_MARGIN). Internal only, removed before return.
                fh, fw = image.shape[:2]
                m = self.EDGE_MARGIN
                for d in detections:
                    b = d['bbox']
                    d['_fh'] = fh
                    d['_edge'] = (b['x'] <= m or b['y'] <= m or
                                  b['x'] + b['width'] >= fw - m or
                                  b['y'] + b['height'] >= fh * (1 - self.EDGE_MARGIN_BOTTOM))
                    d['_cut'] = (b['x'] <= m or b['y'] <= m or      # SPEED_SKIP_EDGE
                                 b['x'] + b['width'] >= fw - m or
                                 b['y'] + b['height'] >= fh - m)

                matrix = (
                    self._get_homography_matrix(camera_id, homography_points)
                    if homography_points else None
                )
                if matrix is not None:
                    self._update_tracks_homography(camera_id, detections, matrix, captured_at)
                else:
                    # Runs even with pixels_per_meter == 0: speed then stays
                    # None (_center_speed returns None), but the tracker still
                    # supplies direction, which the signs need regardless.
                    self._update_tracks(camera_id, detections, pixels_per_meter, captured_at)

                for d in detections:
                    d.pop('_edge', None)
                    d.pop('_cut', None)
                    d.pop('_fh', None)

            # Unmatched low-confidence boxes (TRACK_CONF) are not detections.
            detections = [d for d in detections if not d.pop('_drop', False)]
            for d in detections:
                d.pop('_low', None)
            return detections

        except Exception as e:
            logger.error(f"Detection error: {e}", exc_info=True)
            return []

    def estimate_speed(
        self,
        prev_detection: Dict[str, Any],
        curr_detection: Dict[str, Any],
        time_delta: float,
        pixels_per_meter: float
    ) -> float:
        """
        Estimate vehicle speed based on movement between frames

        Args:
            prev_detection: Previous frame detection
            curr_detection: Current frame detection
            time_delta: Time between frames (seconds)
            pixels_per_meter: Camera calibration parameter

        Returns:
            Speed in km/h
        """
        try:
            # Get center points of bounding boxes
            prev_bbox = prev_detection['bbox']
            curr_bbox = curr_detection['bbox']

            prev_center_x = prev_bbox['x'] + prev_bbox['width'] / 2
            prev_center_y = prev_bbox['y'] + prev_bbox['height'] / 2

            curr_center_x = curr_bbox['x'] + curr_bbox['width'] / 2
            curr_center_y = curr_bbox['y'] + curr_bbox['height'] / 2

            # Calculate pixel distance
            pixel_distance = np.sqrt(
                (curr_center_x - prev_center_x) ** 2 +
                (curr_center_y - prev_center_y) ** 2
            )

            # Convert to meters
            distance_meters = pixel_distance / pixels_per_meter

            # Calculate speed (m/s)
            speed_mps = distance_meters / time_delta

            # Convert to km/h
            speed_kmh = speed_mps * 3.6

            return round(speed_kmh, 2)

        except Exception as e:
            logger.error(f"Speed estimation error: {e}")
            return 0.0
