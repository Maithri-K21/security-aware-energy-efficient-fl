"""Track temporary per-device blocks using monotonic deadlines."""

import threading
import time


class TemporaryDeviceBlocklist:
    def __init__(self, duration_seconds=60.0, clock=time.monotonic):
        if duration_seconds <= 0:
            raise ValueError("Block duration must be positive.")
        self._duration_seconds = float(duration_seconds)
        self._clock = clock
        self._blocked_until = {}
        self._lock = threading.Lock()

    def block(self, device_id):
        if not isinstance(device_id, str) or not device_id.strip():
            raise ValueError("Device ID must be a non-empty string.")
        with self._lock:
            self._blocked_until[device_id] = (
                self._clock() + self._duration_seconds
            )

    def is_blocked(self, device_id):
        if not isinstance(device_id, str) or not device_id.strip():
            return False
        with self._lock:
            deadline = self._blocked_until.get(device_id)
            if deadline is None:
                return False
            if self._clock() >= deadline:
                del self._blocked_until[device_id]
                return False
            return True
