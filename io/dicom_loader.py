"""
DICOM Series and 3D Volumetric Loader with SimpleITK Spatial Orientation Fix.
Extracts clinical metadata via pydicom and standardizes spatial coordinates via sitk.DICOMOrient.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pydicom
import SimpleITK as sitk

from medical_segmentation.config import validate_orientation_code
from medical_segmentation.io.mask_writer import save_mask_as_nifti

logger = logging.getLogger(__name__)

_NULL_STRING_TOKENS: frozenset[str] = frozenset({"none", "null"})

_ORIENTATION_CHAR_TO_PLANE_AXIS: Dict[str, Tuple[str, int]] = {
    "S": ("axial", 2),
    "I": ("axial", 2),
    "A": ("coronal", 1),
    "P": ("coronal", 1),
    "R": ("sagittal", 0),
    "L": ("sagittal", 0),
}
_AXIS_INDEX_TO_PLANE: Tuple[str, ...] = ("sagittal", "coronal", "axial")

_EXTRA_DICOM_TAGS: Tuple[str, ...] = (
    "SliceThickness",
    "SpacingBetweenSlices",
    "PixelSpacing",
    "PatientSex",
    "PatientAge",
    "StudyDate",
    "SeriesDate",
    "StudyDescription",
    "SeriesDescription",
    "Manufacturer",
)


__all__ = [
    "DicomVolumeLoader",
    "VolumetricMetadata",
    "extract_pydicom_metadata",
    "extract_volume_file_metadata",
    "orient_and_populate_geometry",
    "resolve_dicom_series_files",
    "safe_parse_float",
    "safe_parse_str",
    "save_mask_as_nifti",
    "sitk_to_numpy",
]


def _unwrap_dicom_scalar(value: Any) -> Any:
    """
    Unwrap the leading element from non-string sequences (e.g., pydicom MultiValue)
    and normalize None or boolean values to None.
    """
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (list, tuple, Sequence)) and not isinstance(value, (str, bytes)):
        if len(value) == 0:
            return None
        value = value[0]
        if value is None or isinstance(value, bool):
            return None
    return value


def _coerce_finite_float(value: Any, default: Optional[float]) -> Optional[float]:
    """Convert value to a finite float, returning default if conversion fails or value is non-finite."""
    try:
        val = float(value)
        return val if math.isfinite(val) else default
    except (ValueError, TypeError):
        return default


def _validate_finite_number(
    value: Any,
    subject: str,
    *,
    plural: bool = False,
    raw_context: Any = None,
) -> float:
    """Validate that value is a non-boolean finite numeric value and return it as float."""
    if isinstance(value, bool):
        noun = "boolean values" if plural else "a boolean value"
        raise TypeError(f"{subject} cannot be {noun}.")
    try:
        numeric = float(value)
    except (ValueError, TypeError) as exc:
        noun = "valid numbers" if plural else "a valid number"
        raise ValueError(f"{subject} must be {noun}: {exc}") from exc
    if not math.isfinite(numeric):
        noun = "finite numbers" if plural else "a finite number"
        display = value if raw_context is None else raw_context
        raise ValueError(f"{subject} must be {noun}, got {display}.")
    return numeric


def _pad_xyz_tuple(
    values: Any,
    defaults: Tuple[float, float, float],
) -> Tuple[float, float, float]:
    """Normalize an optional 3D coordinate/spacing sequence to a 3-element float tuple."""
    raw = tuple(values) if values else ()
    padded = (raw + defaults)[:3]
    return (float(padded[0]), float(padded[1]), float(padded[2]))


def safe_parse_float(value: Any, default: Optional[float] = None) -> Optional[float]:
    """
    Safely parse a DICOM header value into a float.
    Handles None, empty strings, lists, tuples, pydicom MultiValue,
    backslash-delimited strings, booleans, non-finite values (NaN/Inf),
    and conversion exceptions.
    """
    scalar = _unwrap_dicom_scalar(value)
    if scalar is None:
        return default
    if isinstance(scalar, (int, float)):
        return _coerce_finite_float(scalar, default)
    if isinstance(scalar, (str, bytes)):
        clean = (
            scalar.decode("utf-8", errors="ignore") if isinstance(scalar, bytes) else scalar
        ).strip()
        if not clean or clean.lower() in _NULL_STRING_TOKENS:
            return default
        if "\\" in clean:
            clean = clean.split("\\")[0].strip()
        return _coerce_finite_float(clean, default)
    return _coerce_finite_float(scalar, default)


def safe_parse_str(value: Any, default: str = "") -> str:
    """
    Safely parse a DICOM header value into a clean string.
    Normalizes None, 'None', empty strings, whitespace, and MultiValue sequences to default or clean string.
    """
    scalar = _unwrap_dicom_scalar(value)
    if scalar is None:
        return default
    clean = str(scalar).strip()
    if not clean or clean.lower() in _NULL_STRING_TOKENS:
        return default
    return clean


@dataclass
class VolumetricMetadata:
    """Standardized physical geometry and DICOM clinical metadata for a 3D medical volume."""

    patient_id: str = "UNKNOWN"
    study_instance_uid: str = ""
    series_instance_uid: str = ""
    modality: str = "CT"
    body_part: str = "UNKNOWN"
    dimensions: Tuple[int, int, int] = (0, 0, 0)  # (X, Y, Z) in voxels
    spacing: Tuple[float, float, float] = (1.0, 1.0, 1.0)  # (dx, dy, dz) in mm
    origin: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    direction: Tuple[float, ...] = ()
    spatial_orientation: str = "RAS"
    rescale_intercept: float = 0.0
    rescale_slope: float = 1.0
    window_center: Optional[float] = None
    window_width: Optional[float] = None
    extra_tags: Dict[str, Any] = field(default_factory=dict)

    @property
    def voxel_volume_mm3(self) -> float:
        """Physical volume of a single voxel in mm³."""
        if len(self.spacing) >= 3:
            return float(self.spacing[0] * self.spacing[1] * self.spacing[2])
        return 1.0

    @property
    def pixel_area_slice_mm2(self) -> float:
        """Physical cross-sectional area of a single slice pixel (X-Y in voxel space) in mm²."""
        if len(self.spacing) >= 2:
            return float(self.spacing[0] * self.spacing[1])
        return 1.0

    @property
    def pixel_area_axial_mm2(self) -> float:
        """Backward-compatible alias for pixel_area_slice_mm2."""
        return self.pixel_area_slice_mm2

    def resolve_slice_plane(self) -> Tuple[str, int]:
        """
        Determine the anatomical slice plane ('axial', 'coronal', or 'sagittal')
        and corresponding physical axis index (2, 1, or 0) from spatial orientation
        or the 3x3 direction cosine matrix.
        """
        orient = self.spatial_orientation.upper() if self.spatial_orientation else ""
        if len(orient) == 3:
            resolved = _ORIENTATION_CHAR_TO_PLANE_AXIS.get(orient[2])
            if resolved is not None:
                return resolved

        if len(self.direction) == 9:
            dominant_axis = max((0, 1, 2), key=lambda idx: abs(self.direction[idx * 3 + 2]))
            return _AXIS_INDEX_TO_PLANE[dominant_axis], dominant_axis

        return "axial", 2

    def get_slice_plane_and_position(self, slice_index: float | int) -> Tuple[str, float]:
        """
        Determine the anatomical slice plane ('axial', 'coronal', or 'sagittal')
        and physical slice position in millimeters along the slice normal axis.

        Args:
            slice_index: Continuous or discrete slice index (z) along the volume's third dimension.

        Returns:
            Tuple of (plane_name, slice_position_mm).
        """
        sz = _validate_finite_number(slice_index, "slice_index")
        pt = self.continuous_index_to_physical_point((0.0, 0.0, sz))
        plane, axis_idx = self.resolve_slice_plane()
        return plane, pt[axis_idx]

    def continuous_index_to_physical_point(
        self,
        continuous_index: Tuple[float, float, float] | Sequence[float],
    ) -> Tuple[float, float, float]:
        """
        Transform continuous voxel index (X, Y, Z) to physical patient coordinate (x, y, z) in mm,
        accounting for origin, voxel spacing, and 3D direction cosine matrix.
        Safely normalizes truncated or missing spacing and origin coordinates.

        Args:
            continuous_index: Continuous index sequence (cx, cy, cz) in voxel coordinates.

        Returns:
            Tuple of physical coordinates (px, py, pz) in millimeters.
        """
        if len(continuous_index) != 3:
            raise ValueError(
                f"continuous_index must contain exactly 3 coordinates (cx, cy, cz), got {len(continuous_index)}."
            )
        cx, cy, cz = (
            _validate_finite_number(
                c,
                "continuous_index coordinates",
                plural=True,
                raw_context=continuous_index,
            )
            for c in continuous_index
        )

        dx, dy, dz = _pad_xyz_tuple(getattr(self, "spacing", None), (1.0, 1.0, 1.0))
        ox, oy, oz = _pad_xyz_tuple(getattr(self, "origin", None), (0.0, 0.0, 0.0))

        if len(self.direction) == 9:
            d = self.direction
            px = ox + d[0] * (cx * dx) + d[1] * (cy * dy) + d[2] * (cz * dz)
            py = oy + d[3] * (cx * dx) + d[4] * (cy * dy) + d[5] * (cz * dz)
            pz = oz + d[6] * (cx * dx) + d[7] * (cy * dy) + d[8] * (cz * dz)
            return (float(px), float(py), float(pz))

        return (
            float(ox + cx * dx),
            float(oy + cy * dy),
            float(oz + cz * dz),
        )


def sitk_to_numpy(image: sitk.Image) -> np.ndarray:
    """
    Convert SimpleITK image to a float32 NumPy array.
    Note: SimpleITK GetArrayFromImage returns order (Z, Y, X).
    """
    return sitk.GetArrayFromImage(image).astype(np.float32)


def resolve_dicom_series_files(
    directory_path: Path | str,
    series_id: Optional[str] = None,
    series_reader: Optional[sitk.ImageSeriesReader] = None,
) -> List[str]:
    """
    Scan a directory for a 3D DICOM series and resolve sorted slice file paths.
    Uses SimpleITK ImageSeriesReader GDCM series detection, falling back to direct
    DICOM file globbing (*.dcm, *.DCM) if GDCM series IDs are not found.

    Args:
        directory_path: Local folder containing DICOM slices.
        series_id: Optional specific DICOM SeriesInstanceUID to select.
        series_reader: Optional pre-instantiated SimpleITK ImageSeriesReader.

    Returns:
        List of absolute string file paths for the series slices.

    Raises:
        FileNotFoundError: If directory_path does not exist or is not a directory.
        ValueError: If no valid DICOM files or series slices are found.
    """
    dir_path = Path(directory_path).resolve()
    if not dir_path.is_dir():
        raise FileNotFoundError(f"DICOM series directory not found: {dir_path}")

    logger.info("Scanning directory '%s' for DICOM series...", dir_path)
    reader = series_reader if series_reader is not None else sitk.ImageSeriesReader()
    series_ids = reader.GetGDCMSeriesIDs(str(dir_path))

    if not series_ids:
        # Fallback: check if directory contains individual DICOM files directly
        # Deduplicate matching files for case-insensitive filesystems
        dcm_files = sorted({*dir_path.glob("*.dcm"), *dir_path.glob("*.DCM")})
        if not dcm_files:
            raise ValueError(f"No valid DICOM series or .dcm files found in: {dir_path}")
        logger.info("Directly reading %d DICOM files...", len(dcm_files))
        file_names = [str(f) for f in dcm_files]
    else:
        selected_series_id = series_id or series_ids[0]
        logger.info("Found %d series. Loading series ID: '%s'", len(series_ids), selected_series_id)
        file_names = list(reader.GetGDCMSeriesFileNames(str(dir_path), selected_series_id))

    if not file_names:
        raise ValueError(f"Could not retrieve DICOM slice filenames from: {dir_path}")

    return file_names


def extract_volume_file_metadata(
    file_path: Path | str,
    fallback_modality: Optional[str] = None,
) -> VolumetricMetadata:
    """
    Extract or generate VolumetricMetadata for a standalone 3D volumetric file.
    Extracts clinical DICOM header attributes from standalone DICOM files (.dcm, .ima),
    or infers study UID and modality heuristics for NIfTI / other volumetric formats.

    Args:
        file_path: Path to the 3D volume file.
        fallback_modality: Optional modality override ("CT" or "MRI").

    Returns:
        Populated VolumetricMetadata instance.

    Raises:
        FileNotFoundError: If file_path does not exist or is not a file.
    """
    target_file = Path(file_path).resolve()
    if not target_file.is_file():
        raise FileNotFoundError(f"Volume file not found: {target_file}")

    file_name_lower = target_file.name.lower()
    if file_name_lower.endswith(".nii.gz"):
        study_uid = target_file.name[:-7]
    else:
        study_uid = target_file.stem

    if target_file.suffix.lower() in (".dcm", ".ima"):
        metadata = extract_pydicom_metadata(target_file)
        if not metadata.study_instance_uid:
            metadata.study_instance_uid = study_uid
        if not metadata.series_instance_uid:
            metadata.series_instance_uid = target_file.name
    else:
        default_modality = (
            fallback_modality.upper().strip()
            if fallback_modality
            else ("CT" if "ct" in file_name_lower else "MRI")
        )
        metadata = VolumetricMetadata(
            study_instance_uid=study_uid,
            series_instance_uid=target_file.name,
            modality=default_modality,
        )
    return metadata


def orient_and_populate_geometry(
    volume: sitk.Image,
    metadata: VolumetricMetadata,
    target_orientation: str = "RAS",
) -> Tuple[sitk.Image, VolumetricMetadata]:
    """
    Standardize volume orientation using sitk.DICOMOrient and update physical metadata.

    Args:
        volume: Input SimpleITK 3D image.
        metadata: Clinical/geometric VolumetricMetadata to update.
        target_orientation: Target 3-letter orientation code (e.g., "RAS", "LPS").

    Returns:
        Tuple of (oriented sitk.Image, updated VolumetricMetadata).
    """
    clean_orientation = validate_orientation_code(target_orientation)
    logger.info("Applying sitk.DICOMOrient(target='%s')...", clean_orientation)
    oriented_image = sitk.DICOMOrient(volume, clean_orientation)

    # Update metadata with post-orientation physical parameters
    metadata.dimensions = oriented_image.GetSize()  # (X, Y, Z)
    metadata.spacing = oriented_image.GetSpacing()  # (dx, dy, dz)
    metadata.origin = oriented_image.GetOrigin()    # (ox, oy, oz)
    metadata.direction = oriented_image.GetDirection()
    metadata.spatial_orientation = clean_orientation

    return oriented_image, metadata


class DicomVolumeLoader:
    """Robust volumetric medical image ingestion engine supporting DICOM series and NIfTI volumes."""

    def __init__(self, target_orientation: str = "RAS"):
        """
        Initialize the volume loader with a desired target spatial orientation.

        Args:
            target_orientation: Standard 3-letter anatomical coordinate code (e.g., 'RAS' or 'LPS').
                                'RAS': Right-to-Left, Anterior-to-Posterior, Superior-to-Inferior.
        """
        self.target_orientation = validate_orientation_code(target_orientation)

    def load_dicom_series(
        self,
        directory_path: Path | str,
        series_id: Optional[str] = None,
    ) -> Tuple[sitk.Image, VolumetricMetadata]:
        """
        Read a directory containing a 3D DICOM series, extract metadata via pydicom,
        and standardize its anatomical orientation via sitk.DICOMOrient.

        Args:
            directory_path: Local folder containing .dcm slice files.
            series_id: Optional specific DICOM SeriesInstanceUID to load if multiple exist.

        Returns:
            Tuple of (Standardized sitk.Image in target orientation, VolumetricMetadata).
        """
        series_reader = sitk.ImageSeriesReader()
        file_names = resolve_dicom_series_files(
            directory_path=directory_path,
            series_id=series_id,
            series_reader=series_reader,
        )

        # 1. Extract clinical tags from the first slice using pydicom
        metadata = self._extract_pydicom_metadata(Path(file_names[0]))

        # 2. Read full 3D volume using SimpleITK GDCM reader
        series_reader.SetFileNames(file_names)
        series_reader.MetaDataDictionaryArrayUpdateOn()
        series_reader.LoadPrivateTagsOn()
        raw_volume: sitk.Image = series_reader.Execute()

        # 3. Standardize volumetric geometry and orientation
        oriented_volume, metadata = self._orient_and_populate_geometry(raw_volume, metadata)

        logger.info(
            "DICOM volume loaded: shape=%s, spacing=%s, orientation=%s",
            oriented_volume.GetSize(),
            oriented_volume.GetSpacing(),
            metadata.spatial_orientation,
        )
        return oriented_volume, metadata

    def load_volume_file(self, file_path: Path | str) -> Tuple[sitk.Image, VolumetricMetadata]:
        """
        Load a single 3D volumetric file (e.g. .nii, .nii.gz, .mha, or multi-frame .dcm).

        Args:
            file_path: Path to the 3D volume file.

        Returns:
            Tuple of (Oriented sitk.Image, VolumetricMetadata).
        """
        target_file = Path(file_path).resolve()
        if not target_file.is_file():
            raise FileNotFoundError(f"Volume file not found: {target_file}")

        logger.info("Reading 3D volumetric file: '%s'", target_file)
        raw_volume = sitk.ReadImage(str(target_file))
        metadata = extract_volume_file_metadata(target_file)

        # Orient volume and populate physical coordinate geometry
        oriented_volume, metadata = self._orient_and_populate_geometry(raw_volume, metadata)
        return oriented_volume, metadata

    def load(
        self,
        path: Path | str,
        is_dicom_dir: Optional[bool] = None,
        series_id: Optional[str] = None,
    ) -> Tuple[sitk.Image, VolumetricMetadata]:
        """
        Unified loading interface for 3D medical volumes.
        Automatically detects whether path is a directory (DICOM series) or file (NIfTI / DICOM).

        Args:
            path: Local path to DICOM directory or 3D volume file.
            is_dicom_dir: Optional explicit override specifying if path is a DICOM series directory.
            series_id: Optional specific DICOM SeriesInstanceUID to load when loading from directory.

        Returns:
            Tuple of (Oriented sitk.Image in target orientation, VolumetricMetadata).
        """
        resolved_path = Path(path).resolve()
        is_dir = resolved_path.is_dir() if is_dicom_dir is None else bool(is_dicom_dir)
        if is_dir:
            return self.load_dicom_series(resolved_path, series_id=series_id)
        return self.load_volume_file(resolved_path)

    def _orient_and_populate_geometry(
        self,
        volume: sitk.Image,
        metadata: VolumetricMetadata,
    ) -> Tuple[sitk.Image, VolumetricMetadata]:
        """
        Standardize volume orientation using sitk.DICOMOrient and update physical metadata.
        Delegates to orient_and_populate_geometry.
        """
        return orient_and_populate_geometry(
            volume=volume,
            metadata=metadata,
            target_orientation=self.target_orientation,
        )

    def _extract_pydicom_metadata(self, sample_slice_path: Path | str) -> VolumetricMetadata:
        """Parse DICOM header attributes from a slice using pydicom."""
        return extract_pydicom_metadata(sample_slice_path)

    resolve_series_files = staticmethod(resolve_dicom_series_files)
    extract_file_metadata = staticmethod(extract_volume_file_metadata)
    orient_geometry = staticmethod(orient_and_populate_geometry)
    sitk_to_numpy = staticmethod(sitk_to_numpy)
    save_mask_as_nifti = staticmethod(save_mask_as_nifti)


def _extract_extra_dicom_tags(ds: Any) -> Dict[str, str]:
    """Extract non-empty, non-placeholder supplemental DICOM header tags as strings."""
    extra_tags: Dict[str, str] = {}
    for tag_name in _EXTRA_DICOM_TAGS:
        raw_val = getattr(ds, tag_name, None)
        if raw_val is None:
            continue
        val_str = str(raw_val).strip()
        if val_str and val_str.lower() not in _NULL_STRING_TOKENS:
            extra_tags[tag_name] = val_str
    return extra_tags


def extract_pydicom_metadata(sample_slice_path: Path | str) -> VolumetricMetadata:
    """
    Parse DICOM header attributes from a slice using pydicom.

    Args:
        sample_slice_path: Path to a DICOM (.dcm) slice file.

    Returns:
        Populated VolumetricMetadata instance.
    """
    try:
        resolved_slice = Path(sample_slice_path).resolve()
        ds = pydicom.dcmread(resolved_slice, stop_before_pixels=True)
        patient_id = safe_parse_str(getattr(ds, "PatientID", None), "ANONYMOUS")
        study_uid = safe_parse_str(getattr(ds, "StudyInstanceUID", None), "")
        series_uid = safe_parse_str(getattr(ds, "SeriesInstanceUID", None), "")
        modality = safe_parse_str(getattr(ds, "Modality", None), "CT").upper()
        body_part = safe_parse_str(getattr(ds, "BodyPartExamined", None), "HEAD_NECK")

        val_intercept = safe_parse_float(getattr(ds, "RescaleIntercept", None), 0.0)
        rescale_intercept = 0.0 if val_intercept is None else val_intercept

        val_slope = safe_parse_float(getattr(ds, "RescaleSlope", None), 1.0)
        rescale_slope = 1.0 if val_slope is None else val_slope

        window_center = safe_parse_float(getattr(ds, "WindowCenter", None), None)
        window_width = safe_parse_float(getattr(ds, "WindowWidth", None), None)

        return VolumetricMetadata(
            patient_id=patient_id,
            study_instance_uid=study_uid,
            series_instance_uid=series_uid,
            modality=modality,
            body_part=body_part,
            rescale_intercept=rescale_intercept,
            rescale_slope=rescale_slope,
            window_center=window_center,
            window_width=window_width,
            extra_tags=_extract_extra_dicom_tags(ds),
        )
    except Exception as exc:
        logger.warning("Could not read full DICOM tags from '%s' via pydicom: %s", sample_slice_path, exc)
        return VolumetricMetadata()
