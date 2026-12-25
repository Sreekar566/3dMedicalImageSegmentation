"""
Structured Logging Configuration Engine for 3dMedicalImageSegmentation.
Provides production-ready structured JSON log formatting for cloud log aggregators
(Azure Log Analytics, AWS CloudWatch, Datadog), human-readable text formatting,
contextual logging with safe serialization, and configurable stream/file handlers.
"""

from __future__ import annotations

import contextvars
import datetime
import json
import logging
import logging.handlers
import re
import sys
import types
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator, Optional, Sequence, Set, Tuple

# Ensure 'medical_segmentation' module namespace is resolvable
if "medical_segmentation" not in sys.modules:
    med_pkg = types.ModuleType("medical_segmentation")
    med_pkg.__path__ = [str(Path(__file__).resolve().parent)]
    sys.modules["medical_segmentation"] = med_pkg

__all__ = [
    "ContextFilter",
    "DEFAULT_BACKUP_COUNT",
    "DEFAULT_DATE_FORMAT",
    "DEFAULT_MAX_BYTES",
    "DEFAULT_TEXT_FORMAT",
    "SensitiveDataFilter",
    "StandardTextFormatter",
    "StructuredJsonFormatter",
    "clear_log_context",
    "configure_logging",
    "get_log_context",
    "get_logger",
    "log_context",
    "redact_sensitive_text",
]

DEFAULT_TEXT_FORMAT = "%(asctime)s [%(levelname)s] [%(name)s]: %(message)s"
DEFAULT_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"
DEFAULT_MAX_BYTES = 10 * 1024 * 1024  # 10 MiB per log file before rotation
DEFAULT_BACKUP_COUNT = 5

_LOG_CONTEXT: contextvars.ContextVar[Dict[str, Any]] = contextvars.ContextVar(
    "medseg_log_context",
    default={},
)

_SENSITIVE_PATTERNS: Tuple[Tuple[re.Pattern[str], str], ...] = (
    # Credentials embedded in database or HTTP URLs (e.g. postgresql+psycopg2://user:secret@host)
    (re.compile(r"([a-zA-Z][a-zA-Z0-9+.-]*://[^:/\s]+:)([^@/\s]+)(@)"), r"\1***\3"),
    # Azure Storage connection string secrets and key-value passwords
    (re.compile(r"(?i)(AccountKey|SharedAccessSignature|SasToken|Password|Pwd)\s*=\s*([^;\s\"']+)"), r"\1=***"),
    # Query-string SAS signatures and access tokens
    (re.compile(r"(?i)([?&](?:sig|sv|password|pwd|access_token|token)=)([^&\s\"']+)"), r"\1***"),
)

_STANDARD_LOG_RECORD_ATTRS: Set[str] = {
    "args",
    "asctime",
    "created",
    "exc_info",
    "exc_text",
    "filename",
    "funcName",
    "levelname",
    "levelno",
    "lineno",
    "message",
    "module",
    "msecs",
    "msg",
    "name",
    "pathname",
    "process",
    "processName",
    "relativeCreated",
    "stack_info",
    "taskName",
    "thread",
    "threadName",
}


def _safe_json_serializer(obj: Any) -> Any:
    """Fallback JSON serializer for domain objects, timestamps, Paths, and tensors."""
    if isinstance(obj, (datetime.datetime, datetime.date)):
        return obj.isoformat()
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, set):
        return sorted(list(obj), key=str)

    # Check numpy types without hard dependency
    obj_type = type(obj).__name__
    if "int" in obj_type and hasattr(obj, "item"):
        try:
            return int(obj.item())
        except Exception:
            pass
    if "float" in obj_type and hasattr(obj, "item"):
        try:
            return float(obj.item())
        except Exception:
            pass
    if "ndarray" in obj_type:
        if getattr(obj, "size", 0) <= 20:
            try:
                return obj.tolist()
            except Exception:
                pass
        return f"<ndarray shape={getattr(obj, 'shape', None)} dtype={getattr(obj, 'dtype', None)}>"

    # Check PyTorch device/tensor
    if "device" in obj_type:
        return str(obj)
    if "Tensor" in obj_type:
        return f"<Tensor shape={tuple(obj.shape)} dtype={obj.dtype}>"

    # Objects with dict
    if hasattr(obj, "__dict__"):
        try:
            attrs = {k: str(v) for k, v in vars(obj).items() if not k.startswith("_")}
            if attrs:
                return attrs
        except Exception:
            pass

    return str(obj)


def redact_sensitive_text(text: str) -> str:
    """Mask database passwords, Azure Storage keys, and SAS tokens in log text."""
    sanitized = text
    for pattern, replacement in _SENSITIVE_PATTERNS:
        sanitized = pattern.sub(replacement, sanitized)
    return sanitized


def get_log_context() -> Dict[str, Any]:
    """Return a shallow copy of the current correlation logging context."""
    return dict(_LOG_CONTEXT.get())


def clear_log_context() -> None:
    """Clear all fields in the current correlation logging context."""
    _LOG_CONTEXT.set({})


@contextmanager
def log_context(**fields: Any) -> Iterator[Dict[str, Any]]:
    """
    Bind contextual attributes (e.g., correlation_id, study_uid, modality) to all
    logs emitted within the context block, restoring the previous context on exit.
    """
    current = _LOG_CONTEXT.get()
    merged = {**current, **{k: v for k, v in fields.items() if v is not None}}
    token = _LOG_CONTEXT.set(merged)
    try:
        yield dict(merged)
    finally:
        _LOG_CONTEXT.reset(token)


def _extract_extra_fields(record: logging.LogRecord) -> Dict[str, Any]:
    """Extract custom contextual attributes attached to a LogRecord."""
    return {
        key: val
        for key, val in record.__dict__.items()
        if key not in _STANDARD_LOG_RECORD_ATTRS and not key.startswith("_")
    }


class ContextFilter(logging.Filter):
    """Inject active correlation context variables onto outgoing LogRecords."""

    def filter(self, record: logging.LogRecord) -> bool:
        ctx = _LOG_CONTEXT.get()
        for key, val in ctx.items():
            if key not in _STANDARD_LOG_RECORD_ATTRS and not key.startswith("_") and not hasattr(record, key):
                setattr(record, key, val)
        return True


class SensitiveDataFilter(logging.Filter):
    """Redact credentials, storage keys, and SAS signatures from LogRecords."""

    def filter(self, record: logging.LogRecord) -> bool:
        if record.args:
            try:
                formatted = record.getMessage()
            except Exception:
                # Fall back to redacting raw msg/args when %-interpolation fails
                if isinstance(record.msg, str):
                    record.msg = redact_sensitive_text(record.msg)
                if isinstance(record.args, tuple):
                    record.args = tuple(
                        redact_sensitive_text(arg) if isinstance(arg, str) else arg
                        for arg in record.args
                    )
                elif isinstance(record.args, dict):
                    record.args = {
                        k: redact_sensitive_text(v) if isinstance(v, str) else v
                        for k, v in record.args.items()
                    }
            else:
                record.msg = redact_sensitive_text(formatted)
                record.args = ()
        elif isinstance(record.msg, str):
            record.msg = redact_sensitive_text(record.msg)
        for key, val in _extract_extra_fields(record).items():
            if isinstance(val, str):
                setattr(record, key, redact_sensitive_text(val))
        return True


class StructuredJsonFormatter(logging.Formatter):
    """
    Format LogRecords as single-line JSON objects for automated log ingestion.
    Serializes timestamp (UTC ISO-8601), log level, logger name, message,
    callsite info (module, function, line), PID/thread, custom contextual attributes,
    and structured exception details.
    """

    def __init__(self, ensure_ascii: bool = False):
        super().__init__()
        self.ensure_ascii = ensure_ascii

    def format(self, record: logging.LogRecord) -> str:
        """Format the specified record as a single JSON line."""
        try:
            message = record.getMessage()
        except Exception:
            message = str(record.msg)
        message = redact_sensitive_text(message)

        created_utc = datetime.datetime.fromtimestamp(record.created, tz=datetime.timezone.utc)
        iso_timestamp = created_utc.strftime("%Y-%m-%dT%H:%M:%S.%fZ")

        entry: Dict[str, Any] = {
            "timestamp": iso_timestamp,
            "level": record.levelname,
            "logger": record.name,
            "message": message,
            "module": record.module,
            "function": record.funcName,
            "line": record.lineno,
            "process": record.process,
            "thread": record.threadName,
        }

        # Extract extra contextual fields
        extra_fields = {
            k: redact_sensitive_text(v) if isinstance(v, str) else v
            for k, v in _extract_extra_fields(record).items()
        }

        if extra_fields:
            entry["extra"] = extra_fields

        # Format exception traceback if present
        if record.exc_info:
            exc_type, exc_val, _ = record.exc_info
            entry["exception"] = {
                "type": getattr(exc_type, "__name__", "Exception") if exc_type else "Exception",
                "message": redact_sensitive_text(str(exc_val)) if exc_val else "",
                "traceback": redact_sensitive_text(self.formatException(record.exc_info)),
            }

        if record.stack_info:
            entry["stack_info"] = redact_sensitive_text(self.formatStack(record.stack_info))

        return json.dumps(entry, default=_safe_json_serializer, ensure_ascii=self.ensure_ascii)


class StandardTextFormatter(logging.Formatter):
    """
    Human-readable console text formatter with timestamp, level, logger name,
    message, and optional formatted extra attributes.
    """

    def __init__(
        self,
        fmt: str = DEFAULT_TEXT_FORMAT,
        datefmt: str = DEFAULT_DATE_FORMAT,
    ):
        super().__init__(fmt=fmt, datefmt=datefmt)

    def format(self, record: logging.LogRecord) -> str:
        """Format the specified record as readable text."""
        base_formatted = redact_sensitive_text(super().format(record))
        extra_fields = _extract_extra_fields(record)

        if extra_fields:
            extra_tokens = [
                f"{k}={redact_sensitive_text(v) if isinstance(v, str) else v}"
                for k, v in sorted(extra_fields.items(), key=lambda x: str(x[0]))
            ]
            return f"{base_formatted} [{', '.join(extra_tokens)}]"

        return base_formatted


def _validate_non_negative_int(value: Any, name: str) -> int:
    """Validate non-negative integer parameters while rejecting booleans."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer, got {type(value).__name__}.")
    if value < 0:
        raise ValueError(f"{name} must be a non-negative integer, got {value}.")
    return value


def _attach_handler(
    logger: logging.Logger,
    handler: logging.Handler,
    numeric_level: int,
    formatter: logging.Formatter,
    filters: Sequence[logging.Filter],
) -> None:
    """Configure level, formatter, and filters on a handler and attach it to logger."""
    handler.setLevel(numeric_level)
    handler.setFormatter(formatter)
    for log_filter in filters:
        handler.addFilter(log_filter)
    logger.addHandler(handler)


def configure_logging(
    level: str | int = "INFO",
    log_format: str = "text",
    log_file: Optional[Path | str] = None,
    root_logger_name: Optional[str] = None,
    force: bool = True,
    max_bytes: int = DEFAULT_MAX_BYTES,
    backup_count: int = DEFAULT_BACKUP_COUNT,
) -> logging.Logger:
    """
    Configure application and root logging handlers, levels, filters, and formatters.

    Args:
        level: Logging verbosity level (e.g. 'DEBUG', 'INFO', 'WARNING', 'ERROR').
        log_format: Output format ('text' for human-readable console, 'json' for structured lines).
        log_file: Optional path to append log entries on the local filesystem.
        root_logger_name: Target logger name. None configures the root logger.
        force: If True, removes all existing handlers before attaching new ones.
        max_bytes: Maximum size in bytes before log file rotation (0 disables rotation).
        backup_count: Number of rotated backup files to retain.

    Returns:
        Configured logging.Logger instance.
    """
    validated_max_bytes = _validate_non_negative_int(max_bytes, "max_bytes")
    validated_backup_count = _validate_non_negative_int(backup_count, "backup_count")

    # 1. Resolve numeric log level
    if isinstance(level, str):
        level_upper = level.upper().strip()
        if level_upper == "WARN":
            level_upper = "WARNING"
        numeric_level = getattr(logging, level_upper, logging.INFO)
    else:
        numeric_level = int(level)

    # 2. Select formatter and shared filters
    format_clean = str(log_format).lower().strip()
    if format_clean == "json":
        formatter: logging.Formatter = StructuredJsonFormatter()
    else:
        formatter = StandardTextFormatter()
    filters: Tuple[logging.Filter, ...] = (ContextFilter(), SensitiveDataFilter())

    # 3. Determine target logger
    logger = logging.getLogger(root_logger_name) if root_logger_name else logging.getLogger()

    # 4. Clear existing handlers if force is set
    if force:
        for handler in list(logger.handlers):
            logger.removeHandler(handler)
            try:
                handler.close()
            except Exception:
                pass

    logger.setLevel(numeric_level)

    # 5. Attach stdout stream handler
    _attach_handler(logger, logging.StreamHandler(sys.stdout), numeric_level, formatter, filters)

    # 6. Attach optional file handler (rotating when max_bytes > 0)
    if log_file:
        file_path = Path(log_file)
        try:
            file_path.parent.mkdir(parents=True, exist_ok=True)
            if validated_max_bytes > 0:
                file_handler: logging.Handler = logging.handlers.RotatingFileHandler(
                    str(file_path),
                    maxBytes=validated_max_bytes,
                    backupCount=validated_backup_count,
                    encoding="utf-8",
                )
            else:
                file_handler = logging.FileHandler(str(file_path), encoding="utf-8")
            _attach_handler(logger, file_handler, numeric_level, formatter, filters)
        except Exception as exc:
            logger.warning("Failed to initialize file logging at '%s': %s", file_path, exc)

    return logger


def get_logger(name: str = "3dMedicalImageSegmentation") -> logging.Logger:
    """Obtain a logger instance by name."""
    return logging.getLogger(name)
