"""Logging setup for kinopt.local: a file log plus a colored console log with an elapsed-time clock."""

import logging
import os
import re
from datetime import datetime
from logging.handlers import RotatingFileHandler

from kinopt.local.config import constants
from kinopt.local.utils.iodata import format_duration

# NOTE: This module is a near-duplicate of config/logconf.py.
# The two are not trivially merged: they take LOG_DIR from different places, config/logconf.py
# defines its own format_duration, and it has an extra `mp_file_logging` parameter not present here.
# TODO: Unify into a shared base in a future refactor. (Technical debt)

# Color mapping for console output
LOG_COLORS = {
    "DEBUG": "\033[92m",  # Green
    "INFO": "\033[94m",  # Blue
    "WARNING": "\033[93m",  # Yellow
    "ERROR": "\033[91m",  # Red
    "CRITICAL": "\033[95m",  # Magenta
    "ELAPSED": "\033[96m",  # Cyan (right-aligned clock)
    "ENDC": "\033[0m",  # Reset
}


class ColoredFormatter(logging.Formatter):
    """Console formatter that colors each part of the record and right-aligns the elapsed time.

    Args:
        fmt (str | None): Passed to ``logging.Formatter``; not used by ``format``, which builds its own layout.
        datefmt (str | None): Date format for the timestamp.
        width (int): Column at which the elapsed-time clock is right-aligned (visible characters).
    """

    def __init__(self, fmt=None, datefmt=None, width=200):
        super().__init__(fmt, datefmt)
        self.start_time = datetime.now()
        self.width = width

    def format(self, record):
        """Format a record as ``time - name - level - message`` with ANSI colors, padded to ``width``.

        Args:
            record (logging.LogRecord): The record to format.

        Returns:
            str: The colored line followed by the time elapsed since the formatter was created.
        """
        elapsed = (datetime.now() - self.start_time).total_seconds()
        elapsed_str = f"{LOG_COLORS['ELAPSED']}⏱ {format_duration(elapsed)}{LOG_COLORS['ENDC']}"

        # Compose colored parts
        color = LOG_COLORS.get(record.levelname, LOG_COLORS["INFO"])
        time_str = f"{LOG_COLORS['DEBUG']}{self.formatTime(record)}{LOG_COLORS['ENDC']}"
        name_str = f"{LOG_COLORS['WARNING']}{record.name}{LOG_COLORS['ENDC']}"
        level_str = f"{color}{record.levelname}{LOG_COLORS['ENDC']}"
        msg_str = f"{color}{record.getMessage()}{LOG_COLORS['ENDC']}"

        raw_msg = f"{time_str} - {name_str} - {level_str} - {msg_str}"
        no_ansi_len = len(self.remove_ansi(raw_msg))
        padding = max(0, self.width - no_ansi_len)
        return f"{raw_msg}{' ' * padding}{elapsed_str}"

    @staticmethod
    def remove_ansi(s):
        """Return ``s`` with ANSI escape sequences removed.

        Args:
            s (str): Text that may contain ANSI escape sequences.

        Returns:
            str: The text without escape sequences.
        """
        ansi_escape = re.compile(r'\x1B\[[0-?]*[ -/]*[@-~]')
        return ansi_escape.sub('', s)


DEFAULT_LOGGER_NAME = "kinopt"


def setup_logger(
        name=DEFAULT_LOGGER_NAME,
        log_file=None,
        level=logging.DEBUG,
        log_dir=None,
        rotate=True,
        max_bytes=2 * 1024 * 1024,
        backup_count=5,
        console_level=None,
):
    """Create or reset a logger that writes to a log file and to the console.

    Existing handlers of the logger are removed. The file handler records all messages at ``level``;
    the console handler shows INFO and above with ``ColoredFormatter``.

    Args:
        name (str): Logger name; also the log file name prefix.
        log_file (str | None): Log file path. Defaults to ``<log_dir>/<name>_<YYYYMMDD>.log``.
        level (int): Logger level.
        log_dir (str | Path | None): Directory for the default log file; created if missing. Defaults to
            ``LOG_DIR`` from config.toml.
        rotate (bool): Use a ``RotatingFileHandler`` instead of a plain ``FileHandler``.
        max_bytes (int): Size at which the log file is rotated.
        backup_count (int): Number of rotated files to keep.
        console_level (int | str | None): Lowest level shown on the console; default the environment variable
            ``KINOPT_CONSOLE_LEVEL`` (set by ``kinopt.api.run(quiet=True)``, inherited by worker processes), else INFO.

    Returns:
        logging.Logger: The configured logger.
    """
    if log_dir is None:
        # The run's log folder (set by kinopt.api.run, inherited by worker processes), else config.toml's.
        log_dir = os.environ.get("KINOPT_LOG_DIR")
    if log_dir is None:
        try:
            log_dir = constants.LOG_DIR
        except FileNotFoundError:  # library use without a config.toml: console only
            log_dir = None
    if log_dir is not None and not os.path.exists(log_dir):
        os.makedirs(log_dir)

    if log_file is None and log_dir is not None:
        timestamp = datetime.now().strftime("%Y%m%d")
        log_file = os.path.join(log_dir, f"{name}_{timestamp}.log")

    logger = logging.getLogger(name)
    logger.setLevel(level)

    if logger.hasHandlers():
        logger.handlers.clear()

    if log_file is not None:
        if rotate:
            file_handler = RotatingFileHandler(log_file, maxBytes=max_bytes, backupCount=backup_count)
        else:
            file_handler = logging.FileHandler(log_file)
        file_format = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
        file_handler.setFormatter(file_format)
        logger.addHandler(file_handler)

    stream_handler = logging.StreamHandler()
    stream_format = ColoredFormatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    stream_handler.setFormatter(stream_format)
    if console_level is None:
        console_level = os.environ.get("KINOPT_CONSOLE_LEVEL", logging.INFO)
    stream_handler.setLevel(console_level)
    logger.addHandler(stream_handler)

    return logger


class LazyLogger:
    """Logger that is set up on first use, so that importing a module creates no log folder or file.

    It forwards every attribute to the logger returned by ``setup_logger(**kwargs)``, called once per instance.
    A logger that already has handlers (set up by another module) is reused instead of being set up again.

    Args:
        **kwargs (Any): Arguments for ``setup_logger``; ``name`` should be given explicitly.
    """

    def __init__(self, **kwargs):
        self._kwargs = kwargs
        self._logger = None

    def __getattr__(self, attr):
        if self._logger is None:
            existing = logging.getLogger(self._kwargs.get("name", DEFAULT_LOGGER_NAME))
            self._logger = existing if existing.handlers else setup_logger(**self._kwargs)
        return getattr(self._logger, attr)
