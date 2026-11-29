import threading

HIGH = 2
NORMAL = 1

HIGH_PREFIXES = (
    "Error:",
    "Command finished",
    "Task complete",
    "Turn aborted",
    "Approval needed",
)


def classify_priority(text):
    """Return HIGH for outcome/critical events, NORMAL otherwise."""
    for prefix in HIGH_PREFIXES:
        if text.startswith(prefix):
            return HIGH
    return NORMAL


class PriorityBuffer:
    """1-slot priority buffer so HIGH-priority outcomes aren't dropped while speaking."""

    def __init__(self):
        self._lock = threading.Lock()
        self._busy = False
        self._pending = None  # (priority, text)

    def acquire_or_buffer(self, text):
        """Return text to play immediately, or None if busy (buffering HIGH events)."""
        prio = classify_priority(text)
        with self._lock:
            if not self._busy:
                self._busy = True
                return text
            if prio >= HIGH:
                self._pending = (prio, text)
            return None

    def release_and_pop(self):
        """Return next buffered text if any (staying busy), else release and return None."""
        with self._lock:
            if self._pending is not None:
                _, next_text = self._pending
                self._pending = None
                return next_text
            self._busy = False
            return None
