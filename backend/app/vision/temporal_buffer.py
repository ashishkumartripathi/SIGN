"""Bounded per-session temporal frame ring buffer for dynamic gesture inference."""

from __future__ import annotations

import math
import threading
from collections import OrderedDict, deque
from dataclasses import dataclass

from .temporal_features import TemporalFrameSample, TemporalSequenceError


@dataclass(frozen=True, slots=True)
class TemporalBufferConfig:
    """Configuration for sliding landmark sequences (default 16-24 frame target band)."""

    window_size: int = 20
    min_frames: int = 8
    max_age_ms: float = 2500.0
    max_gap_ms: float = 900.0

    def __post_init__(self) -> None:
        if not 8 <= self.window_size <= 64:
            raise ValueError("window_size must be between 8 and 64 frames.")
        if not 2 <= self.min_frames <= self.window_size:
            raise ValueError("min_frames must be between 2 and window_size.")


class TemporalFrameBuffer:
    """Thread-safe ring buffer maintaining chronological, freshness-bounded frame history."""

    def __init__(self, config: TemporalBufferConfig | None = None) -> None:
        self.config = config or TemporalBufferConfig()
        self._frames: deque[TemporalFrameSample] = deque(maxlen=self.config.window_size)
        self._lock = threading.Lock()

    def clear(self) -> None:
        with self._lock:
            self._frames.clear()

    def append(self, sample: TemporalFrameSample) -> tuple[TemporalFrameSample, ...]:
        """Append one frame, evicting stale entries and resetting cleanly on large gaps."""
        ts = float(sample.timestamp_ms)
        if not math.isfinite(ts) or ts < 0.0:
            raise TemporalSequenceError(f"Invalid frame timestamp: {sample.timestamp_ms!r}")

        with self._lock:
            if self._frames:
                last_ts = self._frames[-1].timestamp_ms
                if ts <= last_ts:
                    raise TemporalSequenceError(
                        f"Out-of-order or duplicate timestamp {ts} <= {last_ts}."
                    )
                if (ts - last_ts) > self.config.max_gap_ms:
                    # Sequence interrupted by a long pause; start a clean window.
                    self._frames.clear()

            self._frames.append(sample)
            cutoff = ts - self.config.max_age_ms
            while len(self._frames) > 1 and self._frames[0].timestamp_ms < cutoff:
                self._frames.popleft()
            return tuple(self._frames)

    def snapshot(self) -> tuple[TemporalFrameSample, ...]:
        with self._lock:
            return tuple(self._frames)


class SessionBufferStore:
    """LRU-bounded map of session_id -> TemporalFrameBuffer to cap server RAM."""

    def __init__(
        self,
        *,
        max_sessions: int = 64,
        config: TemporalBufferConfig | None = None,
    ) -> None:
        self._max_sessions = max_sessions
        self._config = config or TemporalBufferConfig()
        self._sessions: OrderedDict[str, TemporalFrameBuffer] = OrderedDict()
        self._lock = threading.Lock()

    def append(
        self,
        session_id: str,
        sample: TemporalFrameSample,
        *,
        window_size: int | None = None,
    ) -> tuple[TemporalFrameSample, ...]:
        with self._lock:
            buf = self._sessions.get(session_id)
            if buf is None or (window_size is not None and buf.config.window_size != window_size):
                cfg = TemporalBufferConfig(
                    window_size=window_size or self._config.window_size,
                    min_frames=min(
                        self._config.min_frames, window_size or self._config.window_size
                    ),
                    max_age_ms=self._config.max_age_ms,
                    max_gap_ms=self._config.max_gap_ms,
                )
                buf = TemporalFrameBuffer(cfg)
                self._sessions[session_id] = buf
            self._sessions.move_to_end(session_id)
            while len(self._sessions) > self._max_sessions:
                self._sessions.popitem(last=False)
        return buf.append(sample)

    def clear_session(self, session_id: str) -> None:
        with self._lock:
            buf = self._sessions.pop(session_id, None)
        if buf is not None:
            buf.clear()

    def active_session_count(self) -> int:
        with self._lock:
            return len(self._sessions)
