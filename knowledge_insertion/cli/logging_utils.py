from __future__ import annotations

import atexit
import builtins
import sys
from datetime import datetime
from pathlib import Path

_ORIGINAL_PRINT = builtins.print


class _TimestampedPrintLogger:
    def __init__(self, log_file: str, echo_to_console: bool):
        self.path = Path(log_file)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._stream = self.path.open("a", encoding="utf-8", buffering=1)
        self._original_print = _ORIGINAL_PRINT
        self._echo_to_console = echo_to_console

    def install(self) -> None:
        def _logged_print(*args, **kwargs):
            target = kwargs.get("file")
            if target not in (None, sys.stdout, sys.stderr):
                if self._echo_to_console:
                    self._original_print(*args, **kwargs)
                return

            if self._echo_to_console:
                self._original_print(*args, **kwargs)

            sep = kwargs.get("sep", " ")
            end = kwargs.get("end", "\n")
            text = sep.join(str(arg) for arg in args) + end
            self._stream.write(self._timestamp_lines(text))
            if kwargs.get("flush", False):
                self._stream.flush()

        builtins.print = _logged_print

    def close(self) -> None:
        self._stream.close()

    def _timestamp_lines(self, text: str) -> str:
        chunks = text.splitlines(keepends=True)
        if not chunks:
            chunks = [text]
        lines = []
        for chunk in chunks:
            timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            lines.append(f"[{timestamp}] {chunk}")
        return "".join(lines)


def configure_print_logging(log_file: str | None) -> None:
    if not log_file:
        return
    logger = _TimestampedPrintLogger(log_file, echo_to_console=False)
    logger.install()
    atexit.register(logger.close)


def print_console_and_log(*args, **kwargs) -> None:
    if builtins.print is not _ORIGINAL_PRINT:
        console_kwargs = dict(kwargs)
        target = console_kwargs.get("file")
        if target in (None, sys.stdout, sys.stderr):
            console_kwargs["file"] = sys.__stdout__
        _ORIGINAL_PRINT(*args, **console_kwargs)
    builtins.print(*args, **kwargs)
