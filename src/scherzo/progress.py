"""TTY-gated stderr progress bar for the synchronous audio render."""

from __future__ import annotations

import sys
from typing import TextIO

_WIDTH = 24


class ProgressBar:
    """Determinate done/total bar with percent.

    TTY-gated: silent unless stderr is interactive, so piped logs stay clean.
    The render loop drives it inline via ``update`` (matching ``on_progress``).
    """

    def __init__(
        self, total: int, *, stream: TextIO | None = None, enabled: bool | None = None
    ) -> None:
        self._total = total
        self._stream = stream if stream is not None else sys.stderr
        self._enabled = self._stream.isatty() if enabled is None else enabled
        self._started = False
        self._finished = False

    def update(self, done: int, total: int) -> None:
        """Rewrite the bar in place; the 100% update ends the line."""
        if not self._enabled or total <= 0:
            return
        percent = 100 * done // total
        filled = _WIDTH * done // total
        self._stream.write(
            f"\r[{'█' * filled}{'─' * (_WIDTH - filled)}] {done}/{total} ({percent}%)"
        )
        self._stream.flush()
        self._started = True
        if done >= total:
            self._stream.write("\n")
            self._finished = True

    def close(self) -> None:
        """End a partial bar when the loop never reached 100%."""
        if self._enabled and self._started and not self._finished:
            self._stream.write("\n")
        self._finished = True
