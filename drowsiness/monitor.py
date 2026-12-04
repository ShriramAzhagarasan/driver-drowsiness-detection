"""Turn per-frame eye-closure probabilities into a driver state.

Two complementary signals:
  * Closure episodes. Eyes shut for `alarm_after_s` (default 1.5 s) fire the
    alarm. An episode only ends after the eyes have looked open for
    `open_reset_s` in a row, so a single misclassified frame (the model is
    ~95% accurate per frame) cannot restart the timer. Normal blinks
    (100-400 ms) end long before the alarm threshold.
  * PERCLOS, the percentage of time the eyes were closed over a sliding
    window (a standard fatigue measure). Thresholds mirror the original
    TARP prototype: >85% open = awake, 65-85% = drowsy, <65% = sleeping.

The audible alarm sounds only while the eyes are actually closed: once the
driver opens their eyes it stops within `open_reset_s`, even if PERCLOS is
still high (that shows as a silent "Drowsy" warning instead).

Losing the face *during* a closure (the head dropping forward as the driver
nods off) keeps the closure running. Losing it with eyes open (checking a
mirror, leaving the seat) does not raise an alarm.

Everything is time-based rather than frame-based, so behaviour does not
change with camera FPS.
"""
from collections import deque
from dataclasses import dataclass
from enum import Enum
from typing import Optional


class State(str, Enum):
    WARMING_UP = "Warming up"
    NO_FACE = "Face not detected"
    AWAKE = "Awake"
    DROWSY = "Drowsy"
    SLEEPING = "Sleeping"


@dataclass
class Reading:
    state: State
    perclos: float          # fraction of window with eyes closed, 0-1
    closed_for: float       # seconds of the current closure episode
    alarm: bool


class DrowsinessMonitor:
    def __init__(self, window_s=10.0, drowsy_perclos=0.15, sleeping_perclos=0.35,
                 alarm_after_s=1.5, closed_threshold=0.5, min_window_s=5.0,
                 open_reset_s=0.3, no_face_grace_s=1.0, head_drop_max_s=10.0):
        self.window_s = window_s
        self.drowsy_perclos = drowsy_perclos
        self.sleeping_perclos = sleeping_perclos
        self.alarm_after_s = alarm_after_s
        self.closed_threshold = closed_threshold
        self.min_window_s = min_window_s
        self.open_reset_s = open_reset_s
        self.no_face_grace_s = no_face_grace_s
        self.head_drop_max_s = head_drop_max_s
        self._samples = deque()                 # (timestamp, closed: bool)
        self._closed_since: Optional[float] = None
        self._last_closed: Optional[float] = None  # last frame that looked closed
        self._open_since: Optional[float] = None
        self._last_seen: Optional[float] = None  # last frame with a face
        self._start: Optional[float] = None

    def update(self, t: float, p_closed: Optional[float]) -> Reading:
        """t: timestamp in seconds. p_closed: probability eyes are closed,
        or None when no face/eyes were found in this frame."""
        if self._start is None:
            self._start = t

        if p_closed is None:
            return self._no_face(t)

        self._last_seen = t
        if p_closed >= self.closed_threshold:
            self._open_since = None
            if self._closed_since is None:
                self._closed_since = t
            self._last_closed = t
            self._samples.append((t, True))
        else:
            self._samples.append((t, False))
            if self._open_since is None:
                self._open_since = t
            if t - self._open_since >= self.open_reset_s:
                self._closed_since = None   # eyes reliably open again: episode over
        return self._reading(t)

    def _no_face(self, t: float) -> Reading:
        closing = self._closed_since is not None   # episode still running
        if closing and t - self._closed_since <= self.head_drop_max_s:
            # Eyes were closing when the face vanished: most likely the head
            # dropped forward. Keep counting it as a closure.
            self._last_closed = t
            self._samples.append((t, True))
            return self._reading(t)
        if self._last_seen is not None and t - self._last_seen <= self.no_face_grace_s:
            return self._reading(t)          # brief detection dropout: hold state
        self._closed_since = self._open_since = None
        return Reading(State.NO_FACE, self._perclos(t), 0.0, False)

    def _perclos(self, t: float) -> float:
        while self._samples and self._samples[0][0] < t - self.window_s:
            self._samples.popleft()
        if not self._samples:
            return 0.0
        return sum(c for _, c in self._samples) / len(self._samples)

    def _reading(self, t: float) -> Reading:
        perclos = self._perclos(t)
        in_closure = self._closed_since is not None
        # measured up to the last *closed* frame, so the open-confirmation
        # period never pushes a short closure over the alarm threshold
        closed_for = self._last_closed - self._closed_since if in_closure else 0.0
        judged = t - self._start >= self.min_window_s

        alarm = closed_for >= self.alarm_after_s or (
            judged and perclos >= self.sleeping_perclos and in_closure)
        if alarm:
            state = State.SLEEPING
        elif not judged:
            state = State.WARMING_UP
        elif perclos >= self.drowsy_perclos:
            state = State.DROWSY              # includes "just woke up, PERCLOS still high"
        else:
            state = State.AWAKE
        return Reading(state, perclos, closed_for, alarm)
