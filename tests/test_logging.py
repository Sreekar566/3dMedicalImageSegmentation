"""
Unit and integration tests for Structured JSON Logging, StandardTextFormatter,
configure_logging handler orchestration, and CLI logging arguments.
"""

from __future__ import annotations

import datetime
import json
import logging
import logging.handlers
import sys
from pathlib import Path
from typing import Any, Dict
from unittest.mock import patch

import numpy as np
import pytest
import SimpleITK as sitk
import torch
from pydantic import ValidationError

from medical_segmentation.config import PipelineConfig
from medical_segmentation.logging_config import (
    ContextFilter,
    SensitiveDataFilter,
    StandardTextFormatter,
    StructuredJsonFormatter,
    _safe_json_serializer,
    clear_log_context,
    configure_logging,
    get_log_context,
    get_logger,
    log_context,
    redact_sensitive_text,
)
from medical_segmentation.main import main, parse_args


def test_structured_json_formatter_basic() -> None:
    """Verify that StructuredJsonFormatter emits valid JSON containing standard fields."""
    formatter = StructuredJsonFormatter()
    record = logging.LogRecord(
        name="test_logger",
        level=logging.INFO,
        pathname=__file__,
        lineno=42,
        msg="Processing volumetric DICOM scan %s",
        args=("series_001",),
        exc_info=None,
    )

    output = formatter.format(record)
    data = json.loads(output)

    assert data["level"] == "INFO"
    assert data["logger"] == "test_logger"
    assert data["message"] == "Processing volumetric DICOM scan series_001"
    assert data["line"] == 42
    assert "timestamp" in data
    assert data["timestamp"].endswith("Z")
    assert "process" in data
    assert "thread" in data
    assert "module" in data
    assert "function" in data
    assert "extra" not in data
    assert "exception" not in data


def test_structured_json_formatter_with_extra_context() -> None:
    """Verify that custom contextual attributes in extra are included in JSON output."""
    formatter = StructuredJsonFormatter()
    record = logging.LogRecord(
        name="medseg.pipeline",
        level=logging.WARNING,
        pathname=__file__,
        lineno=100,
        msg="Anatomical reorientation applied",
        args=(),
        exc_info=None,
    )
    record.study_uid = "1.2.840.113619"
    record.orientation = "RAS"
    record.voxel_spacing = (1.5, 1.5, 2.0)

    output = formatter.format(record)
    data = json.loads(output)

    assert data["level"] == "WARNING"
    assert "extra" in data
    assert data["extra"]["study_uid"] == "1.2.840.113619"
    assert data["extra"]["orientation"] == "RAS"
    assert data["extra"]["voxel_spacing"] == [1.5, 1.5, 2.0]


def test_structured_json_formatter_with_exception() -> None:
    """Verify that exception tracebacks are captured in a structured exception object."""
    formatter = StructuredJsonFormatter()
    try:
        raise ValueError("Invalid slice dimensions: expected 3D, got 2D")
    except ValueError:
        exc_info = sys.exc_info()

    record = logging.LogRecord(
        name="medseg.error",
        level=logging.ERROR,
        pathname=__file__,
        lineno=120,
        msg="Segmentation pipeline failed",
        args=(),
        exc_info=exc_info,
    )

    output = formatter.format(record)
    # Output must be a single line of valid JSON
    assert "\n" not in output
    data = json.loads(output)

    assert data["level"] == "ERROR"
    assert "exception" in data
    assert data["exception"]["type"] == "ValueError"
    assert "Invalid slice dimensions" in data["exception"]["message"]
    assert "Traceback" in data["exception"]["traceback"]


def test_structured_json_safe_serializer_edge_cases(tmp_path: Path) -> None:
    """Verify _safe_json_serializer handles non-standard types safely."""
    now = datetime.datetime.now(datetime.timezone.utc)
    assert _safe_json_serializer(now) == now.isoformat()

    p = tmp_path / "volume.nii"
    assert _safe_json_serializer(p) == str(p)

    s = {"b", "a"}
    assert _safe_json_serializer(s) == ["a", "b"]

    class MockObject:
        def __init__(self) -> None:
            self.alpha = "one"
            self.beta = 2

    mock_obj = MockObject()
    serialized = _safe_json_serializer(mock_obj)
    assert isinstance(serialized, dict)
    assert serialized["alpha"] == "one"

    class UnserializableObject:
        def __str__(self) -> str:
            return "unserializable_custom_str"

    assert _safe_json_serializer(UnserializableObject()) == "unserializable_custom_str"


def test_standard_text_formatter_with_and_without_extra() -> None:
    """Verify StandardTextFormatter produces human-readable output and appends extra fields."""
    formatter = StandardTextFormatter()

    # Without extra
    record = logging.LogRecord(
        name="test_text",
        level=logging.INFO,
        pathname=__file__,
        lineno=10,
        msg="Simple text message",
        args=(),
        exc_info=None,
    )
    formatted = formatter.format(record)
    assert "[INFO] [test_text]: Simple text message" in formatted
    assert "[" not in formatted.split("]: ")[1]

    # With extra
    record.patient_id = "PATIENT_999"
    record.duration_sec = 3.14
    formatted_extra = formatter.format(record)
    assert "Simple text message [duration_sec=3.14, patient_id=PATIENT_999]" in formatted_extra


def test_configure_logging_stream_handler(capsys: pytest.CaptureFixture) -> None:
    """Verify configure_logging attaches stdout stream handler with specified format."""
    logger_name = "test_stream_config_logger"
    logger = configure_logging(
        level="DEBUG",
        log_format="json",
        root_logger_name=logger_name,
        force=True,
    )

    logger.debug("Debug probe message", extra={"metric": 42})
    captured = capsys.readouterr().out
    assert captured.strip() != ""

    parsed = json.loads(captured.strip())
    assert parsed["level"] == "DEBUG"
    assert parsed["message"] == "Debug probe message"
    assert parsed["extra"]["metric"] == 42


def test_configure_logging_file_handler(tmp_path: Path) -> None:
    """Verify configure_logging creates log directory and writes entries to file."""
    log_file = tmp_path / "subfolder" / "pipeline.log"
    logger_name = "test_file_config_logger"

    logger = configure_logging(
        level="INFO",
        log_format="text",
        log_file=log_file,
        root_logger_name=logger_name,
        force=True,
    )

    logger.info("File persistence test entry")

    # Flush handlers
    for h in logger.handlers:
        h.flush()

    assert log_file.exists()
    content = log_file.read_text(encoding="utf-8")
    assert "[INFO] [test_file_config_logger]: File persistence test entry" in content


def test_configure_logging_log_levels() -> None:
    """Verify configure_logging accepts string names, WARN alias, and integers."""
    logger = configure_logging(level="WARN", root_logger_name="test_warn_logger")
    assert logger.level == logging.WARNING

    logger_int = configure_logging(level=logging.ERROR, root_logger_name="test_int_logger")
    assert logger_int.level == logging.ERROR


def test_get_logger() -> None:
    """Verify get_logger returns logger with requested name."""
    log = get_logger("custom.component")
    assert log.name == "custom.component"


def test_pipeline_config_logging_fields(tmp_path: Path) -> None:
    """Verify PipelineConfig validates log_format and log_file."""
    # Default values
    cfg = PipelineConfig()
    assert cfg.log_format == "text"
    assert cfg.log_file is None

    # Custom valid values
    log_path = tmp_path / "logs" / "run.log"
    cfg_custom = PipelineConfig(log_format="JSON", log_file=str(log_path))
    assert cfg_custom.log_format == "json"
    assert cfg_custom.log_file == log_path

    # Invalid log_format
    with pytest.raises(ValueError, match="Invalid log_format 'xml'"):
        PipelineConfig(log_format="xml")

    # Invalid type
    with pytest.raises(ValidationError):
        PipelineConfig(log_format=123)  # type: ignore[arg-type]


def test_cli_parse_args_logging_options(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Verify parse_args supports --log-format, --log-level, and --log-file."""
    log_dest = tmp_path / "app.log"
    monkeypatch.setattr(
        "sys.argv",
        [
            "main.py",
            "--local-input",
            str(tmp_path / "scan.nii"),
            "--log-format",
            "json",
            "--log-level",
            "DEBUG",
            "--log-file",
            str(log_dest),
        ],
    )
    args = parse_args()
    assert args.log_format == "json"
    assert args.log_level == "DEBUG"
    assert args.log_file == log_dest


def test_cli_main_reconfigures_logging(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Verify main() entrypoint triggers configure_logging with CLI-specified options."""
    log_dest = tmp_path / "cli_run.log"
    monkeypatch.setattr(
        "sys.argv",
        [
            "main.py",
            "--check-health",
            "--log-format",
            "json",
            "--log-level",
            "DEBUG",
            "--log-file",
            str(log_dest),
        ],
    )

    with pytest.raises(SystemExit) as exc_info:
        main()

    assert exc_info.value.code == 0
    assert log_dest.exists()
    content = log_dest.read_text(encoding="utf-8")
    assert content.strip() != ""
    first_line = content.strip().splitlines()[0]
    parsed_record = json.loads(first_line)
    assert "timestamp" in parsed_record
    assert parsed_record["level"] in ("INFO", "DEBUG")


def test_safe_json_serializer_numpy_and_torch_types() -> None:
    """Verify _safe_json_serializer correctly serializes numpy scalars, arrays, torch tensors, and devices."""
    # Numpy scalars
    assert _safe_json_serializer(np.int32(42)) == 42
    assert _safe_json_serializer(np.int64(100)) == 100
    assert _safe_json_serializer(np.float32(3.14)) == pytest.approx(3.14, rel=1e-3)
    assert _safe_json_serializer(np.float64(2.718)) == pytest.approx(2.718, rel=1e-3)

    # Numpy arrays: small array (<= 20 elements) converts to list
    small_arr = np.array([1, 2, 3, 4])
    assert _safe_json_serializer(small_arr) == [1, 2, 3, 4]

    # Numpy arrays: large array (> 20 elements) converts to descriptor string
    large_arr = np.zeros((5, 5))
    serialized_large = _safe_json_serializer(large_arr)
    assert "<ndarray shape=(5, 5) dtype=float64>" in serialized_large

    # PyTorch device and tensor
    device = torch.device("cpu")
    assert _safe_json_serializer(device) == "cpu"

    tensor = torch.zeros((1, 2, 3), dtype=torch.float32)
    serialized_tensor = _safe_json_serializer(tensor)
    assert "<Tensor shape=(1, 2, 3) dtype=torch.float32>" == serialized_tensor

    # Fallback when item() raises an exception
    class int_scalar:
        def item(self):
            raise RuntimeError("item error")

        def __str__(self):
            return "fallback_scalar_str"

    assert _safe_json_serializer(int_scalar()) == "fallback_scalar_str"


def test_structured_json_formatter_stack_info_and_message_exception() -> None:
    """Verify StructuredJsonFormatter handles stack_info and formatting errors in record.msg."""
    formatter = StructuredJsonFormatter()

    # Stack info handling
    record_stack = logging.LogRecord(
        name="test_stack",
        level=logging.ERROR,
        pathname=__file__,
        lineno=50,
        msg="Stack dump test",
        args=(),
        exc_info=None,
    )
    record_stack.stack_info = "Traceback (most recent call last):\n  File 'test.py', line 1"
    output_stack = formatter.format(record_stack)
    data_stack = json.loads(output_stack)
    assert "stack_info" in data_stack
    assert "Traceback" in data_stack["stack_info"]

    # Formatting error in getMessage()
    record_bad_args = logging.LogRecord(
        name="test_bad_msg",
        level=logging.WARNING,
        pathname=__file__,
        lineno=60,
        msg="Expected %d integers but got %d",
        args=("only_one",),  # Type/count mismatch causes record.getMessage() to raise
        exc_info=None,
    )
    output_bad_args = formatter.format(record_bad_args)
    data_bad_args = json.loads(output_bad_args)
    assert data_bad_args["message"] == "Expected %d integers but got %d"


def test_configure_logging_error_resilience(tmp_path: Path) -> None:
    """Verify configure_logging gracefully handles handler close failures and unwritable file logs."""
    logger_name = "test_resilience_logger"
    logger = logging.getLogger(logger_name)

    # 1. Existing handler that fails on close()
    class BrokenHandler(logging.Handler):
        def close(self) -> None:
            raise RuntimeError("Close failed")

    broken_h = BrokenHandler()
    logger.addHandler(broken_h)

    # force=True should remove and attempt to close handlers without failing
    reconfigured = configure_logging(
        level="INFO",
        log_format="text",
        root_logger_name=logger_name,
        force=True,
    )
    assert reconfigured.name == logger_name

    # 2. File handler initialization failure (e.g. uncreatable path)
    with patch("pathlib.Path.mkdir", side_effect=PermissionError("Permission denied")):
        resilient_logger = configure_logging(
            level="INFO",
            log_format="text",
            log_file=tmp_path / "forbidden" / "test.log",
            root_logger_name="test_file_fail_logger",
            force=True,
        )
        assert resilient_logger.name == "test_file_fail_logger"


def test_safe_json_serializer_exception_fallbacks() -> None:
    """Verify _safe_json_serializer falls back gracefully when item(), tolist(), or __dict__ str() raise."""
    # 1. Custom float-like type with item() raising an exception
    class broken_float_scalar:
        def item(self) -> float:
            raise RuntimeError("float item failure")

        def __str__(self) -> str:
            return "broken_float_fallback"

    assert _safe_json_serializer(broken_float_scalar()) == "broken_float_fallback"

    # 2. Custom ndarray-like type with size <= 20 and tolist() raising an exception
    class broken_ndarray:
        size = 5
        shape = (5,)
        dtype = np.float32

        def tolist(self) -> list:
            raise RuntimeError("tolist conversion failure")

    serialized_nd = _safe_json_serializer(broken_ndarray())
    assert "<ndarray shape=(5,) dtype=" in serialized_nd

    # 3. Object with __dict__ containing an unstringable attribute
    class UnstringableValue:
        def __str__(self) -> str:
            raise RuntimeError("cannot stringify value")

    class ContainerWithBadAttr:
        def __init__(self) -> None:
            self.bad_field = UnstringableValue()

        def __str__(self) -> str:
            return "container_fallback_str"

    assert _safe_json_serializer(ContainerWithBadAttr()) == "container_fallback_str"


def test_logging_config_namespace_registration_bootstrap() -> None:
    """Verify logging_config.py bootstraps 'medical_segmentation' into sys.modules when absent."""
    import runpy
    import sys
    saved = sys.modules.pop("medical_segmentation", None)
    try:
        assert "medical_segmentation" not in sys.modules
        log_path = Path(__file__).resolve().parent.parent / "logging_config.py"
        runpy.run_path(str(log_path))
        assert "medical_segmentation" in sys.modules
    finally:
        if saved is not None:
            sys.modules["medical_segmentation"] = saved


def test_safe_json_serializer_empty_dict_fallback() -> None:
    """Verify _safe_json_serializer falls back to str(obj) when vars(obj) contains only private attrs or is empty."""
    class OnlyPrivateAttrs:
        def __init__(self) -> None:
            self._secret = "hidden"

        def __str__(self) -> str:
            return "only_private_fallback"

    assert _safe_json_serializer(OnlyPrivateAttrs()) == "only_private_fallback"

    class EmptyClass:
        def __str__(self) -> str:
            return "empty_class_fallback"

    assert _safe_json_serializer(EmptyClass()) == "empty_class_fallback"

    class SlottedClass:
        __slots__ = ("val",)

        def __init__(self, val: str) -> None:
            self.val = val

        def __str__(self) -> str:
            return f"slotted_{self.val}"

    assert _safe_json_serializer(SlottedClass("test")) == "slotted_test"


def test_configure_logging_force_false_preserves_handlers() -> None:
    """Verify configure_logging(force=False) preserves existing logger handlers."""
    custom_logger_name = "test_force_false_logger"
    logger = logging.getLogger(custom_logger_name)
    dummy_handler = logging.StreamHandler()
    logger.addHandler(dummy_handler)
    initial_count = len(logger.handlers)

    configure_logging(level="INFO", force=False, root_logger_name=custom_logger_name)
    assert dummy_handler in logger.handlers
    assert len(logger.handlers) > initial_count


def test_log_context_nesting_and_restoration() -> None:
    """Verify log_context supports nested scopes, ignores None values, and restores on exit/error."""
    clear_log_context()
    assert get_log_context() == {}

    with log_context(correlation_id="run-123", modality="CT", optional_tag=None) as outer:
        assert outer == {"correlation_id": "run-123", "modality": "CT"}
        assert get_log_context() == {"correlation_id": "run-123", "modality": "CT"}

        with pytest.raises(RuntimeError, match="boom"):
            with log_context(study_uid="1.2.3", modality="MRI"):
                assert get_log_context() == {
                    "correlation_id": "run-123",
                    "modality": "MRI",
                    "study_uid": "1.2.3",
                }
                raise RuntimeError("boom")

        # Inner overrides and exceptions must not leak into outer scope
        assert get_log_context() == {"correlation_id": "run-123", "modality": "CT"}

    assert get_log_context() == {}


def test_context_filter_injects_context_without_overwriting_extra(capsys: pytest.CaptureFixture) -> None:
    """Verify ContextFilter attaches active context to JSON and text logs while respecting explicit extra."""
    clear_log_context()
    logger = configure_logging(
        level="INFO",
        log_format="json",
        root_logger_name="test_context_json_logger",
        force=True,
    )

    with log_context(correlation_id="corr-abc", study_uid="study-001"):
        logger.info("Executing step", extra={"study_uid": "explicit-override"})

    out = capsys.readouterr().out.strip()
    payload = json.loads(out)
    assert payload["extra"]["correlation_id"] == "corr-abc"
    assert payload["extra"]["study_uid"] == "explicit-override"

    # Also verify StandardTextFormatter displays bound context
    text_logger = configure_logging(
        level="INFO",
        log_format="text",
        root_logger_name="test_context_text_logger",
        force=True,
    )
    with log_context(correlation_id="corr-xyz"):
        text_logger.info("Text context probe")

    text_out = capsys.readouterr().out.strip()
    assert "correlation_id=corr-xyz" in text_out


def test_sensitive_data_redaction_and_filter(capsys: pytest.CaptureFixture) -> None:
    """Verify credentials in DB URLs, Azure connection strings, SAS URLs, and tracebacks are redacted."""
    db_url = "postgresql+psycopg2://meduser:SuperSecret123!@db.postgres.azure.com:5432/medical_imaging"
    assert "SuperSecret123!" not in redact_sensitive_text(db_url)
    assert "postgresql+psycopg2://meduser:***@db.postgres.azure.com:5432/medical_imaging" == redact_sensitive_text(db_url)

    conn_str = "DefaultEndpointsProtocol=https;AccountName=acct;AccountKey=rawSecretKey==;SharedAccessSignature=sv=2023&sig=abc"
    redacted_conn = redact_sensitive_text(conn_str)
    assert "rawSecretKey==" not in redacted_conn
    assert "AccountKey=***" in redacted_conn
    assert "SharedAccessSignature=***" in redacted_conn

    sas_url = "https://acct.blob.core.windows.net/in/vol.nii.gz?sv=2023-01-01&sig=SecretSigToken"
    redacted_sas = redact_sensitive_text(sas_url)
    assert "SecretSigToken" not in redacted_sas
    assert "sig=***" in redacted_sas

    # End-to-end JSON logging with tuple args, dict args, extra fields, and exception traceback
    json_logger = configure_logging(
        level="INFO",
        log_format="json",
        root_logger_name="test_redaction_json_logger",
        force=True,
    )
    json_logger.info("Connecting to %s", db_url, extra={"endpoint": sas_url})
    json_logger.info("Mapping %(url)s", {"url": db_url})
    try:
        raise RuntimeError(f"Failed connecting with {conn_str}")
    except RuntimeError:
        json_logger.error("Connection failure", exc_info=True)

    lines = [json.loads(line) for line in capsys.readouterr().out.strip().splitlines()]
    assert len(lines) == 3
    assert "SuperSecret123!" not in lines[0]["message"]
    assert "SecretSigToken" not in lines[0]["extra"]["endpoint"]
    assert "SuperSecret123!" not in lines[1]["message"]
    assert "rawSecretKey==" not in lines[2]["exception"]["message"]
    assert "rawSecretKey==" not in lines[2]["exception"]["traceback"]

    # Standalone filter unit check for ContextFilter and SensitiveDataFilter
    ctx_filter = ContextFilter()
    sec_filter = SensitiveDataFilter()
    rec = logging.LogRecord(
        name="standalone",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg="Token AccountKey=secret123",
        args=(),
        exc_info=None,
    )
    with log_context(correlation_id="c-1"):
        assert ctx_filter.filter(rec) is True
    assert sec_filter.filter(rec) is True
    assert getattr(rec, "correlation_id") == "c-1"
    assert "secret123" not in rec.msg


def test_configure_logging_rotating_and_non_rotating_file_handlers(tmp_path: Path) -> None:
    """Verify configure_logging uses RotatingFileHandler by default and FileHandler when max_bytes=0."""
    rotating_path = tmp_path / "logs" / "rotating.log"
    rot_logger = configure_logging(
        level="INFO",
        log_format="text",
        log_file=rotating_path,
        root_logger_name="test_rotating_logger",
        force=True,
        max_bytes=160,
        backup_count=2,
    )

    rot_handlers = [h for h in rot_logger.handlers if isinstance(h, logging.handlers.RotatingFileHandler)]
    assert len(rot_handlers) == 1

    for idx in range(15):
        rot_logger.info("Volumetric pipeline event number %02d with payload padding", idx)
    for h in rot_logger.handlers:
        h.close()

    assert rotating_path.exists()
    assert (tmp_path / "logs" / "rotating.log.1").exists()

    # Non-rotating fallback when max_bytes=0
    plain_path = tmp_path / "logs" / "plain.log"
    plain_logger = configure_logging(
        level="INFO",
        log_format="text",
        log_file=plain_path,
        root_logger_name="test_plain_file_logger",
        force=True,
        max_bytes=0,
        backup_count=0,
    )
    plain_handlers = [
        h
        for h in plain_logger.handlers
        if type(h) is logging.FileHandler
    ]
    assert len(plain_handlers) == 1
    for h in plain_logger.handlers:
        h.close()


def test_configure_logging_and_config_rotation_validation() -> None:
    """Verify configure_logging and PipelineConfig reject negative or boolean rotation settings."""
    with pytest.raises(ValueError, match="non-negative integer"):
        configure_logging(root_logger_name="test_bad_bytes", max_bytes=-1)
    with pytest.raises(TypeError, match="must be an integer"):
        configure_logging(root_logger_name="test_bool_bytes", max_bytes=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="non-negative integer"):
        configure_logging(root_logger_name="test_bad_backup", backup_count=-2)

    cfg = PipelineConfig(log_max_bytes=2048, log_backup_count=3)
    assert cfg.log_max_bytes == 2048
    assert cfg.log_backup_count == 3

    with pytest.raises(ValidationError):
        PipelineConfig(log_max_bytes=True)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        PipelineConfig(log_backup_count=-1)


def test_orchestrator_run_binds_correlation_context(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    """Verify PipelineOrchestrator.run binds correlation_id, modality, and orientation in logs."""
    from medical_segmentation.pipeline.orchestrator import PipelineOrchestrator

    vol_path = tmp_path / "ctx_scan.nii.gz"
    sitk_img = sitk.GetImageFromArray(np.zeros((32, 32, 32), dtype=np.float32))
    sitk.WriteImage(sitk_img, str(vol_path))

    orch_logger = configure_logging(
        level="INFO",
        log_format="json",
        root_logger_name="medical_segmentation.pipeline.orchestrator",
        force=True,
    )
    prev_propagate = orch_logger.propagate
    orch_logger.propagate = False
    try:
        capsys.readouterr()

        cfg = PipelineConfig(work_dir=tmp_path / "work")
        cfg.inference.target_spacing = None
        cfg.inference.roi_size = (32, 32, 32)

        with PipelineOrchestrator(config=cfg) as orchestrator:
            orchestrator.run(local_input=vol_path, modality="CT", orientation="RAS", dry_run=True)

        lines = [json.loads(line) for line in capsys.readouterr().out.strip().splitlines()]
        assert len(lines) > 0
        assert all("correlation_id" in entry.get("extra", {}) for entry in lines)
        assert lines[0]["extra"]["modality"] == "CT"
        assert lines[0]["extra"]["orientation"] == "RAS"
        assert any(entry.get("extra", {}).get("study_uid") == "ctx_scan" for entry in lines)
        assert get_log_context() == {}
    finally:
        orch_logger.propagate = prev_propagate
        for h in list(orch_logger.handlers):
            orch_logger.removeHandler(h)
            h.close()


def test_sensitive_data_filter_preserves_percent_format_args(capsys: pytest.CaptureFixture) -> None:
    """Verify SensitiveDataFilter interpolates %-format args before redacting to avoid TypeError and stderr leaks."""
    text_logger = configure_logging(
        level="ERROR",
        log_format="text",
        root_logger_name="test_redaction_percent_text",
        force=True,
    )
    text_logger.error("Auth failed: Password=%s", "SuperSecret123")
    text_logger.error(
        "DB URL: postgresql+psycopg2://%s:%s@%s:5432/med",
        "admin",
        "SuperSecret456",
        "db.example.com",
    )
    text_logger.error("SAS URL: %s?sv=2023&sig=%s", "https://acct.blob.core.windows.net/c/b", "SecretSig789")
    text_logger.error("Failed: %s", RuntimeError("AccountKey=RawErrKey=="))

    captured = capsys.readouterr()
    assert captured.err == ""
    assert "SuperSecret123" not in captured.out
    assert "SuperSecret456" not in captured.out
    assert "SecretSig789" not in captured.out
    assert "RawErrKey==" not in captured.out
    assert "Auth failed: Password=***" in captured.out
    assert "DB URL: postgresql+psycopg2://admin:***@db.example.com:5432/med" in captured.out
    assert "sig=***" in captured.out
    assert "AccountKey=***" in captured.out

    # JSON logger retains non-secret interpolated args and clears dict args
    json_logger = configure_logging(
        level="ERROR",
        log_format="json",
        root_logger_name="test_redaction_percent_json",
        force=True,
    )
    json_logger.error(
        "DB URL: postgresql+psycopg2://%s:%s@%s:5432/med",
        "admin",
        "JsonSecret1",
        "db.example.com",
    )
    json_logger.error(
        "User=%(user)s Password=%(pw)s",
        {"user": "alice", "pw": "JsonSecret2"},
    )
    json_logger.error("100%% complete with AccountKey=%s", "JsonSecret3")

    captured_json = capsys.readouterr()
    assert captured_json.err == ""
    lines = [json.loads(line) for line in captured_json.out.strip().splitlines()]
    assert lines[0]["message"] == "DB URL: postgresql+psycopg2://admin:***@db.example.com:5432/med"
    assert lines[1]["message"] == "User=alice Password=***"
    assert lines[2]["message"] == "100% complete with AccountKey=***"


def test_sensitive_data_filter_idempotent_and_malformed_args_fallback() -> None:
    """Verify filter is idempotent across handlers and falls back cleanly on malformed format args."""
    sec_filter = SensitiveDataFilter()

    # 1. Valid record filtered twice (simulating multiple handlers) with literal '%' after interpolation
    valid_rec = logging.LogRecord(
        name="multi",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg="Progress 100%% Password=%s",
        args=("TopSecret",),
        exc_info=None,
    )
    assert sec_filter.filter(valid_rec) is True
    assert valid_rec.msg == "Progress 100% Password=***"
    assert valid_rec.args == ()
    assert sec_filter.filter(valid_rec) is True
    assert valid_rec.msg == "Progress 100% Password=***"
    assert valid_rec.getMessage() == "Progress 100% Password=***"

    # 2. Dict record clears args after interpolation
    dict_rec = logging.LogRecord(
        name="dict_ok",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg="Password=%(pw)s host=%(host)s",
        args=None,
        exc_info=None,
    )
    dict_rec.args = {"pw": "DictSecret", "host": "db.local"}
    assert sec_filter.filter(dict_rec) is True
    assert dict_rec.msg == "Password=*** host=db.local"
    assert dict_rec.args == ()

    # 3. Malformed tuple args trigger fallback redaction
    bad_tuple_rec = logging.LogRecord(
        name="bad_tuple",
        level=logging.WARNING,
        pathname=__file__,
        lineno=1,
        msg="Count=%d token=AccountKey=InlineSecret",
        args=("postgresql://u:TupleSecret@h/db", "extra"),
        exc_info=None,
    )
    assert sec_filter.filter(bad_tuple_rec) is True
    assert "InlineSecret" not in bad_tuple_rec.msg
    assert "TupleSecret" not in bad_tuple_rec.args[0]

    # 4. Malformed dict args trigger fallback redaction
    bad_dict_rec = logging.LogRecord(
        name="bad_dict",
        level=logging.WARNING,
        pathname=__file__,
        lineno=1,
        msg="Count=%(missing)d Password=InlineDictSecret",
        args=None,
        exc_info=None,
    )
    bad_dict_rec.args = {"url": "postgresql://u:DictFallbackSecret@h/db"}
    assert sec_filter.filter(bad_dict_rec) is True
    assert "InlineDictSecret" not in bad_dict_rec.msg
    assert "DictFallbackSecret" not in bad_dict_rec.args["url"]

    # 5. Non-string msg with no args leaves msg intact and still redacts string extras
    non_str_rec = logging.LogRecord(
        name="non_str",
        level=logging.ERROR,
        pathname=__file__,
        lineno=1,
        msg=RuntimeError("unformatted error"),
        args=(),
        exc_info=None,
    )
    non_str_rec.token = "AccountKey=ExtraSecretValue"
    assert sec_filter.filter(non_str_rec) is True
    assert isinstance(non_str_rec.msg, RuntimeError)
    assert non_str_rec.token == "AccountKey=***"

    # 6. Non-string msg with malformed non-tuple/non-dict args falls back safely
    weird_rec = logging.LogRecord(
        name="weird",
        level=logging.WARNING,
        pathname=__file__,
        lineno=1,
        msg=12345,
        args=None,
        exc_info=None,
    )
    weird_rec.args = 999  # bypass LogRecord.__init__ tuple wrapping
    weird_rec.endpoint = "https://acct.blob.core.windows.net/c/b?sig=WeirdSigSecret"
    assert sec_filter.filter(weird_rec) is True
    assert weird_rec.msg == 12345
    assert weird_rec.args == 999
    assert weird_rec.endpoint == "https://acct.blob.core.windows.net/c/b?sig=***"

