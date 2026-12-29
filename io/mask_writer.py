"""
Volumetric Segmentation Mask Serialization and NIfTI Export Engine.
Preserves exact physical coordinate geometry (origin, spacing, direction matrix)
from reference SimpleITK images or VolumetricMetadata dataclasses.
"""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional, Sequence, Tuple

import numpy as np
import SimpleITK as sitk

if TYPE_CHECKING:
    from medical_segmentation.io.dicom_loader import VolumetricMetadata

logger = logging.getLogger(__name__)

_MAX_UINT16_LABEL = int(np.iinfo(np.uint16).max)

__all__ = [
    "VolumetricMaskWriter",
    "save_mask_as_nifti",
]


def _validate_path_string(value: Any, name: str) -> str:
    """Validate that a path-like value is a str or Path without null bytes and return stripped text."""
    if not isinstance(value, (str, Path)):
        raise TypeError(f"{name} must be a string or Path, got {type(value).__name__}.")
    raw_str = str(value)
    if "\x00" in raw_str:
        raise ValueError(f"{name} cannot contain null bytes.")
    return raw_str.strip()


def _validate_output_path(output_path: Optional[Path | str]) -> Path:
    """Validate and resolve an explicit output file path."""
    if output_path is None:
        raise ValueError("output_path must be specified.")
    cleaned = _validate_path_string(output_path, "output_path")
    if not cleaned:
        raise ValueError("output_path must be specified.")
    return Path(cleaned).resolve()


def _resolve_contained_filename(output_dir: Path, filename: str) -> Path:
    """
    Validate a single filename and resolve its path strictly inside output_dir.

    Rejects path separators, relative traversal tokens, absolute paths, null bytes,
    and symlinks resolving outside output_dir.
    """
    if "\x00" in filename:
        raise ValueError("filename cannot contain null bytes.")
    cleaned = filename.strip()
    if (
        not cleaned
        or cleaned in (".", "..")
        or "/" in cleaned
        or "\\" in cleaned
        or Path(cleaned).is_absolute()
    ):
        raise ValueError(
            f"Unsafe or invalid mask filename '{filename}'. "
            "Must be a single filename without directory separators or traversal segments."
        )

    resolved_dir = output_dir.resolve()
    resolved_target = (resolved_dir / cleaned).resolve()
    if resolved_target.parent != resolved_dir:
        raise ValueError(
            f"Resolved output path for filename '{filename}' escapes output directory '{resolved_dir}'."
        )
    return resolved_target


def _validate_numeric_triplet(
    values: Any,
    name: str,
    *,
    strictly_positive: bool = False,
) -> Tuple[float, float, float]:
    """Validate a 3-element numeric sequence (rejecting booleans and non-finite values)."""
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence) or len(values) != 3:
        raise ValueError(f"reference {name} must contain exactly 3 values, got {values!r}.")
    result = []
    for item in values:
        if isinstance(item, bool) or not isinstance(item, (int, float, np.integer, np.floating)):
            raise ValueError(f"reference {name} must contain numeric values, got {values!r}.")
        val = float(item)
        if not math.isfinite(val):
            raise ValueError(f"reference {name} values must be finite, got {values!r}.")
        if strictly_positive and val <= 0.0:
            raise ValueError(f"reference {name} values must be strictly positive, got {values!r}.")
        result.append(val)
    return (result[0], result[1], result[2])


def _extract_reference_geometry(
    ref: sitk.Image | VolumetricMetadata,
) -> Tuple[Tuple[int, int, int], Tuple[float, float, float], Tuple[float, float, float], Tuple[float, ...]]:
    """Extract and validate (expected_zyx_shape, spacing, origin, direction) from a reference object."""
    if isinstance(ref, sitk.Image):
        ref_size = ref.GetSize()  # (X, Y, Z)
        expected_shape = (int(ref_size[2]), int(ref_size[1]), int(ref_size[0]))  # (Z, Y, X)
        spacing = tuple(float(s) for s in ref.GetSpacing())
        origin = tuple(float(o) for o in ref.GetOrigin())
        direction = tuple(float(d) for d in ref.GetDirection())
        return expected_shape, (spacing[0], spacing[1], spacing[2]), (origin[0], origin[1], origin[2]), direction

    if hasattr(ref, "dimensions") and hasattr(ref, "spacing") and hasattr(ref, "origin"):
        ref_dims = ref.dimensions  # (X, Y, Z)
        if isinstance(ref_dims, (str, bytes)) or not isinstance(ref_dims, Sequence) or len(ref_dims) != 3:
            raise ValueError(f"reference dimensions must contain exactly 3 values, got {ref_dims!r}.")
        if any(isinstance(d, bool) or not isinstance(d, (int, np.integer)) for d in ref_dims):
            raise ValueError(f"reference dimensions must contain integer values, got {ref_dims!r}.")
        expected_shape = (int(ref_dims[2]), int(ref_dims[1]), int(ref_dims[0]))  # (Z, Y, X)
        spacing = _validate_numeric_triplet(ref.spacing, "spacing", strictly_positive=True)
        origin = _validate_numeric_triplet(ref.origin, "origin")
        raw_direction = getattr(ref, "direction", ())
        direction = tuple(raw_direction) if raw_direction else ()
        return expected_shape, spacing, origin, direction

    raise TypeError(
        f"reference_image must be a SimpleITK Image or VolumetricMetadata, got {type(ref).__name__}."
    )


def _select_mask_dtype(mask_array: np.ndarray) -> type[np.uint8] | type[np.uint16]:
    """Validate discrete integer/boolean mask values and select a lossless unsigned dtype."""
    if not (
        np.issubdtype(mask_array.dtype, np.integer)
        or np.issubdtype(mask_array.dtype, np.bool_)
    ):
        raise TypeError(
            f"mask_array must have an integer or boolean dtype, got {mask_array.dtype}."
        )
    if mask_array.size == 0:
        return np.uint8

    min_label = int(np.min(mask_array))
    if min_label < 0:
        raise ValueError(f"mask_array labels must be non-negative, got minimum value {min_label}.")
    max_label = int(np.max(mask_array))
    if max_label > _MAX_UINT16_LABEL:
        raise ValueError(
            f"mask_array label {max_label} exceeds maximum supported uint16 value ({_MAX_UINT16_LABEL})."
        )
    return np.uint16 if max_label > 255 else np.uint8


def save_mask_as_nifti(
    mask_array: np.ndarray,
    reference_image: Optional[sitk.Image | VolumetricMetadata] = None,
    output_path: Optional[Path | str] = None,
    *,
    reference: Optional[sitk.Image | VolumetricMetadata] = None,
) -> Path:
    """
    Save a 3D segmentation mask (NumPy array) to a compressed NIfTI (.nii.gz) file,
    preserving the exact physical coordinate system (origin, spacing, direction matrix)
    of the reference SimpleITK image or VolumetricMetadata.

    Args:
        mask_array: Binary or multi-class integer NumPy array of shape (Z, Y, X).
        reference_image: Reference sitk.Image or VolumetricMetadata containing spatial geometry.
        output_path: Destination path for the .nii.gz file.
        reference: Keyword-only alias for reference_image.

    Returns:
        The resolved Path to the written NIfTI file.
    """
    ref = reference if reference is not None else reference_image
    if ref is None:
        raise TypeError("reference_image must be a SimpleITK Image or VolumetricMetadata, got None.")

    if not isinstance(mask_array, np.ndarray):
        raise TypeError(f"mask_array must be a numpy ndarray, got {type(mask_array).__name__}.")
    if mask_array.ndim != 3:
        raise ValueError(f"mask_array must be 3-dimensional (Z, Y, X), got {mask_array.ndim} dimensions.")

    expected_shape, spacing, origin, direction = _extract_reference_geometry(ref)

    if mask_array.shape != expected_shape:
        raise ValueError(
            f"mask_array shape {mask_array.shape} does not match reference image shape {expected_shape}."
        )

    resolved_output = _validate_output_path(output_path)
    mask_dtype = _select_mask_dtype(mask_array)

    resolved_output.parent.mkdir(parents=True, exist_ok=True)

    mask_sitk = sitk.GetImageFromArray(mask_array.astype(mask_dtype))
    mask_sitk.SetSpacing(spacing)
    mask_sitk.SetOrigin(origin)
    if direction and len(direction) == 9:
        mask_sitk.SetDirection(direction)

    logger.info("Writing 3D segmentation mask to: %s", resolved_output)
    sitk.WriteImage(mask_sitk, str(resolved_output), True)  # True = compression enabled
    return resolved_output


class VolumetricMaskWriter:
    """
    Dedicated serialization engine for 3D volumetric segmentation masks.
    Encapsulates staging output directory management and coordinate system preservation.
    """

    def __init__(self, default_output_dir: Optional[Path | str] = None):
        if default_output_dir is not None:
            cleaned_dir = _validate_path_string(default_output_dir, "default_output_dir")
            if not cleaned_dir:
                raise ValueError("default_output_dir cannot be an empty path.")
            self.default_output_dir: Optional[Path] = Path(cleaned_dir).resolve()
            self.default_output_dir.mkdir(parents=True, exist_ok=True)
        else:
            self.default_output_dir = None

    def write_mask(
        self,
        mask_array: np.ndarray,
        reference: sitk.Image | VolumetricMetadata,
        output_path: Optional[Path | str] = None,
        filename: Optional[str] = None,
    ) -> Path:
        """
        Save a 3D segmentation mask preserving reference geometry.

        Args:
            mask_array: 3D integer label map array (Z, Y, X).
            reference: Reference sitk.Image or VolumetricMetadata.
            output_path: Explicit target destination file path.
            filename: Target file name inside default_output_dir (or full path when
                      default_output_dir is None).

        Returns:
            Resolved Path to saved NIfTI mask.
        """
        clean_output = (
            _validate_path_string(output_path, "output_path") if output_path is not None else ""
        )
        if filename is not None and not isinstance(filename, str):
            raise TypeError(f"filename must be a string, got {type(filename).__name__}.")
        clean_filename = filename.strip() if filename is not None else ""

        if clean_output:
            target_path = Path(clean_output).resolve()
        elif self.default_output_dir is not None and clean_filename:
            target_path = _resolve_contained_filename(self.default_output_dir, clean_filename)
        elif clean_filename:
            if "\x00" in clean_filename:
                raise ValueError("filename cannot contain null bytes.")
            target_path = Path(clean_filename).resolve()
        else:
            raise ValueError("Either output_path or filename (with default_output_dir) must be specified.")

        return save_mask_as_nifti(
            mask_array=mask_array,
            reference=reference,
            output_path=target_path,
        )
