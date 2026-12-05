"""Multi-hand, 3D-orientation, and kinematic feature extraction over temporal landmark windows."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .hand_detector import DetectedHand
from .landmark_features import WRIST, LandmarkValidationError, extract_landmark_features


class TemporalSequenceError(ValueError):
    """Raised when temporal sequence timestamps or frames violate structural invariants."""


@dataclass(frozen=True, slots=True)
class TemporalFrameSample:
    """One timestamped observation carrying 0, 1, or 2 detected hands."""

    timestamp_ms: float
    frame_width: int
    frame_height: int
    hands: tuple[DetectedHand, ...] = ()

    @property
    def aspect_ratio(self) -> float:
        return float(self.frame_width) / float(max(1, self.frame_height))


@dataclass(frozen=True, slots=True)
class _SlotState:
    present: bool
    wrist_iso: np.ndarray  # (2,) isotropic height-scaled coords
    palm_normal: tuple[float, float, float]
    extensions: tuple[float, float, float, float, float]
    palm_size: float


def _empty_slot() -> _SlotState:
    return _SlotState(
        present=False,
        wrist_iso=np.zeros(2, dtype=np.float32),
        palm_normal=(0.0, 0.0, 0.0),
        extensions=(0.0, 0.0, 0.0, 0.0, 0.0),
        palm_size=0.0,
    )


def _extract_slot(hand: DetectedHand, aspect_ratio: float) -> _SlotState:
    try:
        feats = extract_landmark_features(
            hand.landmarks,
            handedness=hand.handedness or "Right",
            aspect_ratio=aspect_ratio,
        )
    except LandmarkValidationError:
        return _empty_slot()
    ext = feats.finger_extension
    wrist_x = float(hand.landmarks[WRIST, 0]) * aspect_ratio
    wrist_y = float(hand.landmarks[WRIST, 1])
    return _SlotState(
        present=True,
        wrist_iso=np.array([wrist_x, wrist_y], dtype=np.float32),
        palm_normal=feats.palm_normal,
        extensions=(ext["thumb"], ext["index"], ext["middle"], ext["ring"], ext["pinky"]),
        palm_size=feats.palm_size,
    )


def _assign_hand_slots(sample: TemporalFrameSample) -> tuple[_SlotState, _SlotState]:
    """Assign up to two hands into canonical primary/secondary slots."""
    if not sample.hands:
        return _empty_slot(), _empty_slot()

    right_slot: _SlotState | None = None
    left_slot: _SlotState | None = None
    unlabeled: list[_SlotState] = []

    for h in sample.hands[:2]:
        slot = _extract_slot(h, sample.aspect_ratio)
        if not slot.present:
            continue
        label = (h.handedness or "").lower()
        if label.startswith("r") and right_slot is None:
            right_slot = slot
        elif label.startswith("l") and left_slot is None:
            left_slot = slot
        else:
            unlabeled.append(slot)

    primary = right_slot or left_slot or (unlabeled.pop(0) if unlabeled else _empty_slot())
    secondary = (
        left_slot
        if (right_slot is not None and left_slot is not None)
        else (unlabeled.pop(0) if unlabeled else _empty_slot())
    )
    return primary, secondary


@dataclass(frozen=True, slots=True)
class TemporalWindowFeatures:
    """Aggregated dual-hand kinematic, palm-orientation, and dropout descriptors."""

    frame_count: int
    valid_hand_frames: int
    two_hand_frames: int
    dropout_fraction: float
    duration_ms: float
    max_step_gap_ms: float
    primary_net_displacement: tuple[float, float]
    primary_speed_rms: float
    primary_x_reversals: int
    primary_y_reversals: int
    primary_palm_normal_mean: tuple[float, float, float]
    secondary_palm_normal_mean: tuple[float, float, float]
    inter_hand_dist_mean: float
    inter_hand_dist_min: float
    inter_hand_dist_std: float
    feature_vector: np.ndarray  # Fixed 30-dim kinematic vector

    @property
    def valid_hand_fraction(self) -> float:
        return float(self.valid_hand_frames / max(1, self.frame_count))

    @property
    def two_hand_fraction(self) -> float:
        return float(self.two_hand_frames / max(1, self.frame_count))

    @property
    def motion_magnitude(self) -> float:
        dx, dy = self.primary_net_displacement
        return float(np.hypot(dx, dy))

    def summary(self) -> dict:
        return {
            "frameCount": self.frame_count,
            "validHandFrames": self.valid_hand_frames,
            "twoHandFrames": self.two_hand_frames,
            "validHandFraction": round(self.valid_hand_fraction, 4),
            "twoHandFraction": round(self.two_hand_fraction, 4),
            "dropoutFraction": round(self.dropout_fraction, 4),
            "durationMs": round(self.duration_ms, 2),
            "maxStepGapMs": round(self.max_step_gap_ms, 2),
            "primaryNetDisplacement": [
                round(self.primary_net_displacement[0], 4),
                round(self.primary_net_displacement[1], 4),
            ],
            "motionMagnitude": round(self.motion_magnitude, 4),
            "primarySpeedRms": round(self.primary_speed_rms, 4),
            "xReversals": self.primary_x_reversals,
            "yReversals": self.primary_y_reversals,
            "primaryPalmNormalMean": [round(v, 4) for v in self.primary_palm_normal_mean],
            "secondaryPalmNormalMean": [round(v, 4) for v in self.secondary_palm_normal_mean],
            "interHandDistanceMean": round(self.inter_hand_dist_mean, 4),
        }


def _count_sign_reversals(deltas: np.ndarray, noise_floor: float = 0.015) -> int:
    if len(deltas) < 2:
        return 0
    filtered = [float(d) for d in deltas if abs(float(d)) >= noise_floor]
    if len(filtered) < 2:
        return 0
    reversals = 0
    prev_sign = 1 if filtered[0] > 0 else -1
    for val in filtered[1:]:
        cur_sign = 1 if val > 0 else -1
        if cur_sign != prev_sign:
            reversals += 1
            prev_sign = cur_sign
    return reversals


def extract_window_kinematics(
    samples: Sequence[TemporalFrameSample],
    *,
    max_gap_ms: float = 1500.0,
) -> TemporalWindowFeatures:
    """Validate chronological timestamps and extract dual-hand temporal window descriptors."""
    if not samples:
        raise TemporalSequenceError("Temporal window is empty.")

    timestamps: list[float] = []
    for idx, s in enumerate(samples):
        ts = float(s.timestamp_ms)
        if not np.isfinite(ts) or ts < 0.0:
            raise TemporalSequenceError(f"Invalid timestamp at frame {idx}: {s.timestamp_ms!r}")
        if timestamps and ts <= timestamps[-1]:
            raise TemporalSequenceError(
                f"Timestamps must be strictly increasing (frame {idx}: {ts} <= {timestamps[-1]})."
            )
        timestamps.append(ts)

    step_gaps = [timestamps[i] - timestamps[i - 1] for i in range(1, len(timestamps))]
    max_step_gap = float(max(step_gaps)) if step_gaps else 0.0
    if max_step_gap > max_gap_ms:
        raise TemporalSequenceError(
            f"Temporal sequence interrupted by {max_step_gap:.1f}ms gap (limit {max_gap_ms:.1f}ms)."
        )

    duration_ms = float(timestamps[-1] - timestamps[0]) if len(timestamps) > 1 else 0.0

    slot1_list: list[_SlotState] = []
    slot2_list: list[_SlotState] = []
    for s in samples:
        s1, s2 = _assign_hand_slots(s)
        slot1_list.append(s1)
        slot2_list.append(s2)

    valid_idx = [i for i, s1 in enumerate(slot1_list) if s1.present]
    two_hand_frames = sum(1 for s1, s2 in zip(slot1_list, slot2_list) if s1.present and s2.present)
    dropout_fraction = float(1.0 - len(valid_idx) / len(samples))

    if len(valid_idx) >= 2:
        wrists = np.stack([slot1_list[i].wrist_iso for i in valid_idx], axis=0)
        v_times = np.array([timestamps[i] for i in valid_idx], dtype=np.float64)
        mean_palm = float(np.mean([slot1_list[i].palm_size for i in valid_idx])) or 1.0
        deltas = np.diff(wrists, axis=0) / max(mean_palm, 1e-4)
        dt_sec = np.maximum(np.diff(v_times) / 1000.0, 1e-3)
        velocities = deltas / dt_sec[:, None]
        speeds = np.linalg.norm(velocities, axis=1)
        speed_rms = float(np.sqrt(np.mean(np.square(speeds))))
        net_disp = (wrists[-1] - wrists[0]) / max(mean_palm, 1e-4)
        net_dx, net_dy = float(net_disp[0]), float(net_disp[1])
        x_rev = _count_sign_reversals(deltas[:, 0])
        y_rev = _count_sign_reversals(deltas[:, 1])
    else:
        speed_rms = 0.0
        net_dx, net_dy = 0.0, 0.0
        x_rev, y_rev = 0, 0

    if valid_idx:
        p1_normals = np.array([slot1_list[i].palm_normal for i in valid_idx], dtype=np.float32)
        p1_norm_mean = tuple(float(x) for x in np.mean(p1_normals, axis=0))
        ext_mean = np.mean([slot1_list[i].extensions for i in valid_idx], axis=0)
        ext_std = np.std([slot1_list[i].extensions for i in valid_idx], axis=0)
    else:
        p1_norm_mean = (0.0, 0.0, 0.0)
        ext_mean = np.zeros(5, dtype=np.float32)
        ext_std = np.zeros(5, dtype=np.float32)

    valid_idx2 = [i for i, s2 in enumerate(slot2_list) if s2.present]
    if valid_idx2:
        p2_normals = np.array([slot2_list[i].palm_normal for i in valid_idx2], dtype=np.float32)
        p2_norm_mean = tuple(float(x) for x in np.mean(p2_normals, axis=0))
    else:
        p2_norm_mean = (0.0, 0.0, 0.0)

    both_idx = [i for i, (s1, s2) in enumerate(zip(slot1_list, slot2_list)) if s1.present and s2.present]
    if both_idx:
        dists = [
            float(np.linalg.norm(slot1_list[i].wrist_iso - slot2_list[i].wrist_iso))
            / max((slot1_list[i].palm_size + slot2_list[i].palm_size) * 0.5, 1e-4)
            for i in both_idx
        ]
        ih_mean = float(np.mean(dists))
        ih_min = float(np.min(dists))
        ih_std = float(np.std(dists))
    else:
        ih_mean, ih_min, ih_std = 0.0, 0.0, 0.0

    vec = np.array(
        [
            float(len(valid_idx)) / len(samples),
            float(two_hand_frames) / len(samples),
            dropout_fraction,
            duration_ms / 1000.0,
            net_dx,
            net_dy,
            float(np.hypot(net_dx, net_dy)),
            speed_rms,
            float(x_rev),
            float(y_rev),
            p1_norm_mean[0],
            p1_norm_mean[1],
            p1_norm_mean[2],
            p2_norm_mean[0],
            p2_norm_mean[1],
            p2_norm_mean[2],
            ih_mean,
            ih_min,
            ih_std,
            float(len(valid_idx2)) / len(samples),
            *[float(v) for v in ext_mean],
            *[float(v) for v in ext_std],
        ],
        dtype=np.float32,
    )

    return TemporalWindowFeatures(
        frame_count=len(samples),
        valid_hand_frames=len(valid_idx),
        two_hand_frames=two_hand_frames,
        dropout_fraction=dropout_fraction,
        duration_ms=duration_ms,
        max_step_gap_ms=max_step_gap,
        primary_net_displacement=(net_dx, net_dy),
        primary_speed_rms=speed_rms,
        primary_x_reversals=x_rev,
        primary_y_reversals=y_rev,
        primary_palm_normal_mean=(p1_norm_mean[0], p1_norm_mean[1], p1_norm_mean[2]),
        secondary_palm_normal_mean=(p2_norm_mean[0], p2_norm_mean[1], p2_norm_mean[2]),
        inter_hand_dist_mean=ih_mean,
        inter_hand_dist_min=ih_min,
        inter_hand_dist_std=ih_std,
        feature_vector=vec,
    )
