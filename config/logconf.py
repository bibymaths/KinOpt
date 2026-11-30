"""Logger setup shared by KinOpt modules.

Provides `setup_logger`, which writes plain records to a log file and colored records with an elapsed-time clock
to the console. The default log folder is `paths.logs_dir` from `config.toml` (default `results/logs`), resolved
against the project root. If the configuration cannot be loaded, `results/logs` in the folder that contains the
`config` package is used.
"""
import inspect
import logging
import os
import re
from datetime import datetime
from logging.handlers import RotatingFileHandler
from pathlib import Path

try:
    from config_loader import load

    _CFG = load("local", "kinopt")
    _ROOT = Path(_CFG.get("_root", Path(__file__).resolve().parents[1]))
    _PATHS = _CFG.get("_paths", {}) or {}
    LOG_DIR = _ROOT / _PATHS.get("logs_dir", "results/logs")
except Exception:
    LOG_DIR = Path(__file__).resolve().parents[1] / "results/logs"


def format_duration(seconds):
    """Format elapsed seconds as a short duration string.

    Args:
        seconds (float): Elapsed time in seconds; truncated to an integer.

    Returns:
        str: `"<s>s"`, `"<m>m <s>s"` or `"<h>h <m>m <s>s"`, depending on the duration.
    """
    seconds = int(seconds)
    hours, remainder = divmod(seconds, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours:
        return f"{hours}h {minutes}m {secs}s"
    if minutes:
        return f"{minutes}m {secs}s"
    return f"{secs}s"

# ANSI color codes for console output, by log level.
LOG_COLORS = {
    "DEBUG": "\033[92m",  # Green
    "INFO": "\033[94m",  # Blue
    "WARNING": "\033[93m",  # Yellow
    "ERROR": "\033[91m",  # Red
    "CRITICAL": "\033[95m",  # Magenta
    "ELAPSED": "\033[96m",  # Cyan (right-aligned clock)
    "ENDC": "\033[0m",  # Reset
}

class TqdmToLogger:
    """File-like object that forwards text written to it (for example by tqdm) to a logger.

    Args:
        logger (logging.Logger): Logger that receives the messages.
        level (int): Log level used for each message.
    """

    def __init__(self, logger, level=logging.INFO):
        self.logger = logger
        self.level = level
    def write(self, message):
        """Log a message after stripping whitespace; empty messages are dropped.

        Args:
            message (str): Text to log.
        """
        message = message.strip()
        if message:
            self.logger.log(self.level, message)
    def flush(self):
        """Do nothing; present so the object can be used as a stream."""
        pass

class ColoredFormatter(logging.Formatter):
    """Console formatter with ANSI colors and a right-aligned elapsed-time clock.

    Each record is rendered as `time - name - level - message`, colored by level, padded to `width` visible
    characters, and followed by the time elapsed since the formatter was created (for example `1m 5s`).
    The `fmt` string is passed to `logging.Formatter` but `format` builds its own layout.

    Args:
        fmt (str | None): Format string passed to `logging.Formatter`.
        datefmt (str | None): Date format used for the timestamp.
        width (int): Visible width that the message is padded to before the clock.
    """

    def __init__(self, fmt=None, datefmt=None, width=200):
        super().__init__(fmt, datefmt)
        self.start_time = datetime.now()
        self.width = width

    def format(self, record):
        """Format a record with colors, padding and the elapsed-time clock.

        Args:
            record (logging.LogRecord): Record to format.

        Returns:
            str: The colored log line.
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
        """Remove ANSI escape codes from a string.

        Args:
            s (str): Text that may contain ANSI escape codes.

        Returns:
            str: The text without escape codes.
        """
        ansi_escape = re.compile(r'\x1B\[[0-?]*[ -/]*[@-~]')
        return ansi_escape.sub('', s)


DEFAULT_LOGGER_NAME = "kinopt"


def setup_logger(
        name=None,
        log_file=None,
        level=logging.DEBUG,
        log_dir=LOG_DIR,
        rotate=True,
        max_bytes=2 * 1024 * 1024,
        backup_count=5,
        mp_file_logging="main_only", # off | main_only | per_process
):
    """Create or reset a logger with a file handler and a colored console handler.

    Existing handlers on the logger are removed and propagation to the root logger is turned off, so calling
    this again for the same name does not duplicate output. The console handler always logs at INFO and above.

    Args:
        name (str | None): Logger name. If None, the calling module's `__name__` is used.
        log_file (str | None): Log file path. If None, `<log_dir>/<name>_<YYYYMMDD>.log` is used.
        level (int): Level of the logger and of the file handler.
        log_dir (str | Path | None): Folder for log files; created if missing. If None, the module default is used.
        rotate (bool): Use a size-based `RotatingFileHandler`. Applies only in the main process; workers get a
            plain `FileHandler`.
        max_bytes (int): Maximum size of a rotating log file in bytes.
        backup_count (int): Number of rotated log files to keep.
        mp_file_logging (str): File logging in multiprocessing workers: `off` (no file logging in any process),
            `main_only` (only the main process writes a file) or `per_process` (each worker writes
            `<log_file base>.pid<PID><ext>`).

    Returns:
        logging.Logger: The configured logger.
    """
    if log_dir is None:
        log_dir = LOG_DIR

    if not os.path.exists(log_dir):
        os.makedirs(log_dir)

    if name is None:
        frame = inspect.stack()[1]
        module = inspect.getmodule(frame[0])
        name = module.__name__ if module else DEFAULT_LOGGER_NAME

    if log_file is None:
        timestamp = datetime.now().strftime("%Y%m%d")
        log_file = os.path.join(log_dir, f"{name}_{timestamp}.log")

    logger = logging.getLogger(name)
    logger.setLevel(level)

    # Handlers are cleared and re-added below, so repeated setup does not duplicate output.
    if logger.hasHandlers():
        logger.handlers.clear()

    # Any process other than "MainProcess" is treated as a multiprocessing worker.
    is_worker = False
    try:
        import multiprocessing as mp
        is_worker = (mp.current_process().name != "MainProcess")
    except Exception:
        is_worker = False

    enable_file = True
    if mp_file_logging == "off":
        enable_file = False
    elif mp_file_logging == "main_only" and is_worker:
        enable_file = False
    elif mp_file_logging == "per_process" and is_worker:
        enable_file = True

    if enable_file:
        if mp_file_logging == "per_process" and is_worker:
            pid = os.getpid()
            base, ext = os.path.splitext(log_file)
            log_file_use = f"{base}.pid{pid}{ext}"
        else:
            log_file_use = log_file

        # Avoid RotatingFileHandler across processes on NFS.
        # Keep rotation ONLY in the main process.
        if rotate and (not is_worker):
            file_handler = RotatingFileHandler(
                log_file_use, maxBytes=max_bytes, backupCount=backup_count
            )
        else:
            file_handler = logging.FileHandler(log_file_use)

        file_format = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
        file_handler.setFormatter(file_format)
        file_handler.setLevel(level)
        logger.addHandler(file_handler)

    stream_handler = logging.StreamHandler()
    stream_format = ColoredFormatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    stream_handler.setFormatter(stream_format)
    stream_handler.setLevel(logging.INFO)
    logger.addHandler(stream_handler)

    # Prevent double logging via root handlers.
    logger.propagate = False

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
