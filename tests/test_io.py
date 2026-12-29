"""
Unit and Integration Tests for Azure Blob Storage Client, DICOM Series Loader,
and Cloud Ingestion Pipeline Stages.
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any, List, Optional, Tuple
from unittest.mock import MagicMock, Mock, patch

import numpy as np
import pydicom
import pytest
import SimpleITK as sitk
from azure.core.exceptions import AzureError, ResourceNotFoundError
from pydicom.dataset import Dataset, FileMetaDataset
from sqlalchemy import create_engine

from medical_segmentation.config import AzureStorageSettings, DatabaseSettings, PipelineConfig
from medical_segmentation.db.database import DatabaseManager
from medical_segmentation.io.azure_client import AzureBlobClient
from medical_segmentation.io.dicom_loader import (
    DicomVolumeLoader,
    VolumetricMetadata,
    extract_pydicom_metadata,
    extract_volume_file_metadata,
    orient_and_populate_geometry,
    resolve_dicom_series_files,
    safe_parse_float,
    safe_parse_str,
    sitk_to_numpy,
)
from medical_segmentation.io.mask_writer import VolumetricMaskWriter, save_mask_as_nifti
from medical_segmentation.io.volume_ingester import VolumeIngester, validate_input_sources
from medical_segmentation.pipeline.orchestrator import PipelineOrchestrator, PipelineResult


# =====================================================================
# Helpers
# =====================================================================


def _create_synthetic_dicom_slice(
    path: Path,
    patient_id: str = "PATIENT_TEST_01",
    study_uid: str = "1.2.840.10008.1.1",
    series_uid: str = "1.2.840.10008.1.2",
    sop_uid: Optional[str] = None,
    slice_idx: int = 0,
    rows: int = 16,
    cols: int = 16,
    spacing: Tuple[float, float, float] = (1.0, 1.0, 2.5),
    origin: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    modality: str = "CT",
    window_center: Any = 40.0,
    window_width: Any = 400.0,
) -> Path:
    """Create a valid synthetic DICOM slice file on disk for testing."""
    file_meta = FileMetaDataset()
    file_meta.MediaStorageSOPClassUID = pydicom.uid.CTImageStorage
    file_meta.MediaStorageSOPInstanceUID = sop_uid or pydicom.uid.generate_uid()
    file_meta.TransferSyntaxUID = pydicom.uid.ExplicitVRLittleEndian

    ds = Dataset()
    ds.file_meta = file_meta
    ds.SOPClassUID = file_meta.MediaStorageSOPClassUID
    ds.SOPInstanceUID = file_meta.MediaStorageSOPInstanceUID
    ds.PatientID = patient_id
    ds.StudyInstanceUID = study_uid
    ds.SeriesInstanceUID = series_uid
    ds.Modality = modality
    ds.BodyPartExamined = "CHEST"
    ds.Rows = rows
    ds.Columns = cols
    ds.BitsAllocated = 16
    ds.BitsStored = 16
    ds.HighBit = 15
    ds.PixelRepresentation = 0
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.PixelSpacing = [str(spacing[0]), str(spacing[1])]
    slice_z = origin[2] + slice_idx * spacing[2]
    ds.ImagePositionPatient = [str(origin[0]), str(origin[1]), str(slice_z)]
    ds.ImageOrientationPatient = ["1", "0", "0", "0", "1", "0"]
    ds.RescaleIntercept = "0"
    ds.RescaleSlope = "1"

    if isinstance(window_center, list):
        ds.WindowCenter = [str(wc) for wc in window_center]
    elif window_center is not None:
        ds.WindowCenter = str(window_center)

    if isinstance(window_width, list):
        ds.WindowWidth = [str(ww) for ww in window_width]
    elif window_width is not None:
        ds.WindowWidth = str(window_width)

    pixel_array = np.full((rows, cols), fill_value=slice_idx * 15 + 100, dtype=np.uint16)
    ds.PixelData = pixel_array.tobytes()

    pydicom.dcmwrite(str(path), ds, enforce_file_format=True)
    return path


def _make_connected_client(
    max_concurrency: int = 4,
    timeout_seconds: int = 300,
) -> Tuple[AzureBlobClient, MagicMock]:
    """Instantiate an AzureBlobClient with a mocked active BlobServiceClient."""
    settings = AzureStorageSettings(
        connection_string="",
        max_concurrency=max_concurrency,
        timeout_seconds=timeout_seconds,
    )
    client = AzureBlobClient(settings)
    mock_bsc = MagicMock()
    client._client = mock_bsc
    return client, mock_bsc


# =====================================================================
# AzureBlobClient Unit Tests
# =====================================================================


def test_azure_client_offline_mode_when_no_credentials() -> None:
    """Validate that AzureBlobClient initializes in offline/mock mode when no credentials are provided."""
    settings = AzureStorageSettings(connection_string="", account_name="", account_key="")
    client = AzureBlobClient(settings)

    assert not client.is_connected
    assert client._client is None
    assert client.list_blobs("any-container") == []


def test_azure_client_init_via_connection_string() -> None:
    """Validate that AzureBlobClient properly initializes BlobServiceClient from connection string."""
    conn_str = "DefaultEndpointsProtocol=https;AccountName=testacc;AccountKey=fakekey;EndpointSuffix=core.windows.net"
    settings = AzureStorageSettings(connection_string=conn_str)

    with patch("medical_segmentation.io.azure_client.BlobServiceClient") as mock_bsc:
        mock_instance = MagicMock()
        mock_bsc.from_connection_string.return_value = mock_instance

        client = AzureBlobClient(settings)

        assert client.is_connected
        mock_bsc.from_connection_string.assert_called_once_with(
            conn_str,
            max_single_put_size=64 * 1024 * 1024,
            max_single_get_size=64 * 1024 * 1024,
        )


def test_azure_client_init_via_account_key() -> None:
    """Validate that AzureBlobClient properly initializes BlobServiceClient from account name and key."""
    settings = AzureStorageSettings(
        connection_string="",
        account_name="medicalstorage",
        account_key="secretkey123",
    )

    with patch("medical_segmentation.io.azure_client.BlobServiceClient") as mock_bsc:
        mock_instance = MagicMock()
        mock_bsc.return_value = mock_instance

        client = AzureBlobClient(settings)

        assert client.is_connected
        mock_bsc.assert_called_once_with(
            account_url="https://medicalstorage.blob.core.windows.net",
            credential="secretkey123",
        )


def test_azure_client_offline_methods_raise_runtime_error(tmp_path: Path) -> None:
    """Verify that attempting blob operations on an offline client raises RuntimeError."""
    client = AzureBlobClient(AzureStorageSettings())
    assert not client.is_connected

    with pytest.raises(RuntimeError, match="not connected"):
        client.download_blob_to_stream("container", "blob.nii.gz")

    with pytest.raises(RuntimeError, match="not connected"):
        client.download_blob_to_file("container", "blob.nii.gz", tmp_path / "dest.nii.gz")

    with pytest.raises(RuntimeError, match="not connected"):
        client.download_series_prefix("container", "prefix/", tmp_path / "series")

    dummy_file = tmp_path / "dummy.txt"
    dummy_file.write_text("content")
    with pytest.raises(RuntimeError, match="not connected"):
        client.upload_file_to_blob("container", "blob.txt", dummy_file)


def test_azure_client_download_blob_to_stream() -> None:
    """Verify downloading a blob directly into an in-memory BytesIO stream."""
    client, mock_bsc = _make_connected_client()

    mock_cc = MagicMock()
    mock_bc = MagicMock()
    mock_downloader = MagicMock()

    payload = b"3D_VOLUMETRIC_IMAGE_DATA_BYTES"
    mock_downloader.readinto.side_effect = lambda buf: buf.write(payload)

    mock_bsc.get_container_client.return_value = mock_cc
    mock_cc.get_blob_client.return_value = mock_bc
    mock_bc.download_blob.return_value = mock_downloader

    stream = client.download_blob_to_stream("med-container", "study/vol.nii.gz")

    assert isinstance(stream, io.BytesIO)
    assert stream.getvalue() == payload
    assert stream.tell() == 0
    mock_bsc.get_container_client.assert_called_once_with("med-container")
    mock_cc.get_blob_client.assert_called_once_with("study/vol.nii.gz")


def test_azure_client_download_blob_to_stream_exceptions() -> None:
    """Verify download_blob_to_stream propagates ResourceNotFoundError and AzureError."""
    client, mock_bsc = _make_connected_client()

    mock_cc = MagicMock()
    mock_bc = MagicMock()

    mock_bsc.get_container_client.return_value = mock_cc
    mock_cc.get_blob_client.return_value = mock_bc

    # 1. ResourceNotFoundError
    mock_bc.download_blob.side_effect = ResourceNotFoundError("Blob not found")
    with pytest.raises(ResourceNotFoundError):
        client.download_blob_to_stream("med-container", "missing.nii.gz")

    # 2. AzureError
    mock_bc.download_blob.side_effect = AzureError("Network connection reset")
    with pytest.raises(AzureError):
        client.download_blob_to_stream("med-container", "error.nii.gz")


def test_azure_client_download_blob_to_file(tmp_path: Path) -> None:
    """Verify downloading a blob to local filesystem, ensuring directory creation and file persistence."""
    client, mock_bsc = _make_connected_client()

    mock_cc = MagicMock()
    mock_bc = MagicMock()
    mock_downloader = MagicMock()

    payload = b"RAW_NIFTI_GZ_BINARY_PAYLOAD"
    mock_downloader.readinto.side_effect = lambda f: f.write(payload)

    mock_bsc.get_container_client.return_value = mock_cc
    mock_cc.get_blob_client.return_value = mock_bc
    mock_bc.download_blob.return_value = mock_downloader

    dest_file = tmp_path / "deep" / "nested" / "folder" / "volume.nii.gz"
    result_path = client.download_blob_to_file("med-container", "volume.nii.gz", dest_file)

    assert result_path == dest_file
    assert dest_file.is_file()
    assert dest_file.read_bytes() == payload

    # Error propagation
    mock_bc.download_blob.side_effect = AzureError("Download failed")
    with pytest.raises(AzureError):
        client.download_blob_to_file("med-container", "volume.nii.gz", dest_file)


def test_azure_client_download_series_prefix(tmp_path: Path) -> None:
    """Verify multi-threaded batch download of DICOM series slices matching a blob prefix."""
    client, mock_bsc = _make_connected_client(max_concurrency=2)
    mock_cc = MagicMock()
    mock_bsc.get_container_client.return_value = mock_cc

    # 1. Empty prefix case
    mock_cc.list_blobs.return_value = []
    series_dest = tmp_path / "series_empty"
    result = client.download_series_prefix("med-container", "empty_series/", series_dest)
    assert result == []

    # 2. Multiple slice blobs case
    slice_names = ["series_01/slice_001.dcm", "series_01/slice_002.dcm", "series_01/slice_003.dcm"]
    mock_blobs = []
    for name in slice_names:
        b = MagicMock()
        b.name = name
        mock_blobs.append(b)
    mock_cc.list_blobs.return_value = mock_blobs

    def _get_blob_client_mock(blob_name: str) -> MagicMock:
        bc = MagicMock()
        dl = MagicMock()
        dl.readinto.side_effect = lambda f, bn=blob_name: f.write(f"DATA_FOR_{bn}".encode())
        bc.download_blob.return_value = dl
        return bc

    mock_cc.get_blob_client.side_effect = _get_blob_client_mock

    series_dest = tmp_path / "series_downloaded"
    downloaded_files = client.download_series_prefix("med-container", "series_01/", series_dest)

    assert len(downloaded_files) == 3
    for s_name in slice_names:
        expected_file = series_dest / Path(s_name).name
        assert expected_file in downloaded_files
        assert expected_file.is_file()
        assert expected_file.read_text() == f"DATA_FOR_{s_name}"

    # 3. Error propagation
    mock_cc.list_blobs.side_effect = AzureError("Container listing failed")
    with pytest.raises(AzureError):
        client.download_series_prefix("med-container", "error_prefix/", series_dest)


def test_azure_client_upload_file_to_blob(tmp_path: Path) -> None:
    """Verify file upload to Azure Blob Storage including container creation check and content settings."""
    client, mock_bsc = _make_connected_client()

    mock_cc = MagicMock()
    mock_bc = MagicMock()
    mock_bc.url = "https://testacc.blob.core.windows.net/med-output/mask.nii.gz"

    mock_bsc.get_container_client.return_value = mock_cc
    mock_cc.get_blob_client.return_value = mock_bc

    source_file = tmp_path / "mask.nii.gz"
    source_file.write_bytes(b"GZIPPED_MASK_DATA")

    # Case 1: Non-existent source file raises FileNotFoundError
    with pytest.raises(FileNotFoundError):
        client.upload_file_to_blob("med-output", "mask.nii.gz", tmp_path / "missing.nii.gz")

    # Case 2: Container does not exist -> creates container then uploads
    mock_cc.exists.return_value = False
    url = client.upload_file_to_blob(
        container_name="med-output",
        blob_name="mask.nii.gz",
        source_path=source_file,
        content_type="application/gzip",
    )
    assert url == mock_bc.url
    mock_cc.create_container.assert_called_once()
    mock_bc.upload_blob.assert_called_once()

    # Case 3: Container already exists -> does not call create_container
    mock_cc.reset_mock()
    mock_bc.reset_mock()
    mock_cc.exists.return_value = True

    url2 = client.upload_file_to_blob(
        container_name="med-output",
        blob_name="mask.nii.gz",
        source_path=source_file,
    )
    assert url2 == mock_bc.url
    mock_cc.create_container.assert_not_called()
    mock_bc.upload_blob.assert_called_once()

    # Case 4: AzureError propagation
    mock_bc.upload_blob.side_effect = AzureError("Upload rejected by service")
    with pytest.raises(AzureError):
        client.upload_file_to_blob("med-output", "mask.nii.gz", source_file)


def test_azure_client_list_blobs() -> None:
    """Verify list_blobs enumerates blob names matching prefix and handles exceptions."""
    client, mock_bsc = _make_connected_client()
    mock_cc = MagicMock()
    mock_bsc.get_container_client.return_value = mock_cc

    b1 = MagicMock()
    b1.name = "studies/01/slice_1.dcm"
    b2 = MagicMock()
    b2.name = "studies/01/slice_2.dcm"
    mock_cc.list_blobs.return_value = [b1, b2]

    blobs = client.list_blobs("med-container", prefix="studies/01/")
    assert blobs == ["studies/01/slice_1.dcm", "studies/01/slice_2.dcm"]
    mock_cc.list_blobs.assert_called_once_with(name_starts_with="studies/01/")

    # Exception propagation
    mock_cc.list_blobs.side_effect = AzureError("Permission denied")
    with pytest.raises(AzureError):
        client.list_blobs("med-container", prefix="forbidden/")


# =====================================================================
# DicomVolumeLoader Unit Tests
# =====================================================================


def test_dicom_volume_loader_missing_dir_raises_file_not_found(tmp_path: Path) -> None:
    """Verify load_dicom_series raises FileNotFoundError on missing directory."""
    loader = DicomVolumeLoader()
    with pytest.raises(FileNotFoundError, match="DICOM series directory not found"):
        loader.load_dicom_series(tmp_path / "non_existent_dir")


def test_dicom_volume_loader_empty_dir_raises_value_error(tmp_path: Path) -> None:
    """Verify load_dicom_series raises ValueError when directory has no DICOM files."""
    loader = DicomVolumeLoader()
    empty_dir = tmp_path / "empty_dicom_dir"
    empty_dir.mkdir()
    with pytest.raises(ValueError, match="No valid DICOM series or .dcm files found"):
        loader.load_dicom_series(empty_dir)


def test_dicom_volume_loader_synthetic_series_load(tmp_path: Path) -> None:
    """Verify load_dicom_series reads synthetic DICOM series, extracts tags, and standardizes orientation."""
    series_dir = tmp_path / "dicom_series_ct"
    series_dir.mkdir()

    # Create 3 slices
    for idx in range(3):
        _create_synthetic_dicom_slice(
            path=series_dir / f"slice_{idx:03d}.dcm",
            patient_id="PATIENT_42",
            study_uid="1.2.3.4.42",
            series_uid="1.2.3.4.42.1",
            slice_idx=idx,
            rows=16,
            cols=16,
            spacing=(1.5, 1.5, 2.0),
            origin=(10.0, 20.0, 30.0),
            modality="CT",
            window_center=[40.0, 80.0],  # Multi-value WindowCenter
            window_width=[350.0, 700.0],  # Multi-value WindowWidth
        )

    loader = DicomVolumeLoader(target_orientation="RAS")
    sitk_image, metadata = loader.load_dicom_series(series_dir)

    assert isinstance(sitk_image, sitk.Image)
    assert sitk_image.GetSize() == (16, 16, 3)
    assert np.allclose(sitk_image.GetSpacing(), (1.5, 1.5, 2.0))
    assert metadata.patient_id == "PATIENT_42"
    assert metadata.study_instance_uid == "1.2.3.4.42"
    assert metadata.series_instance_uid == "1.2.3.4.42.1"
    assert metadata.modality == "CT"
    assert metadata.body_part == "CHEST"
    assert metadata.window_center == 40.0
    assert metadata.window_width == 350.0
    assert metadata.spatial_orientation == "RAS"


def test_dicom_volume_loader_direct_dcm_fallback(tmp_path: Path) -> None:
    """Verify fallback to direct *.dcm file reading when GetGDCMSeriesIDs returns empty."""
    series_dir = tmp_path / "direct_dcm_dir"
    series_dir.mkdir()

    for idx in range(2):
        _create_synthetic_dicom_slice(
            path=series_dir / f"image_{idx:02d}.dcm",
            slice_idx=idx,
            rows=8,
            cols=8,
        )

    loader = DicomVolumeLoader(target_orientation="RAS")

    # Mock GetGDCMSeriesIDs to return empty tuple, triggering the *.dcm glob fallback
    with patch.object(sitk.ImageSeriesReader, "GetGDCMSeriesIDs", return_value=()):
        sitk_image, metadata = loader.load_dicom_series(series_dir)
        assert isinstance(sitk_image, sitk.Image)
        assert sitk_image.GetSize() == (8, 8, 2)


def test_dicom_volume_loader_extract_pydicom_metadata_corrupt_file(tmp_path: Path) -> None:
    """Verify _extract_pydicom_metadata gracefully returns default VolumetricMetadata on corrupt slice."""
    corrupt_file = tmp_path / "corrupt_slice.dcm"
    corrupt_file.write_bytes(b"NOT_A_VALID_DICOM_FILE_HEADER")

    loader = DicomVolumeLoader()
    meta = loader._extract_pydicom_metadata(corrupt_file)

    assert isinstance(meta, VolumetricMetadata)
    assert meta.patient_id == "UNKNOWN"
    assert meta.study_instance_uid == ""


def test_dicom_volume_loader_load_volume_file(tmp_path: Path) -> None:
    """Verify load_volume_file reads 3D NIfTI volumes and detects CT vs MRI modality from filename."""
    loader = DicomVolumeLoader(target_orientation="RAS")

    # Missing file raises FileNotFoundError
    with pytest.raises(FileNotFoundError, match="Volume file not found"):
        loader.load_volume_file(tmp_path / "missing.nii.gz")

    # Create synthetic CT volume
    arr = np.zeros((10, 12, 14), dtype=np.float32)
    img = sitk.GetImageFromArray(arr)
    img.SetSpacing((1.0, 1.0, 2.0))
    img.SetOrigin((5.0, 10.0, 15.0))

    ct_path = tmp_path / "patient_ct_chest.nii.gz"
    sitk.WriteImage(img, str(ct_path))

    oriented_ct, meta_ct = loader.load_volume_file(ct_path)
    assert oriented_ct.GetSize() == (14, 12, 10)
    assert meta_ct.modality == "CT"

    # Create synthetic MRI volume
    mri_path = tmp_path / "patient_mri_brain.nii.gz"
    sitk.WriteImage(img, str(mri_path))

    oriented_mri, meta_mri = loader.load_volume_file(mri_path)
    assert oriented_mri.GetSize() == (14, 12, 10)
    assert meta_mri.modality == "MRI"


def test_dicom_volume_loader_save_mask_as_nifti(tmp_path: Path) -> None:
    """Verify save_mask_as_nifti persists mask preserving geometry and orientation."""
    ref_arr = np.zeros((8, 16, 24), dtype=np.float32)
    ref_img = sitk.GetImageFromArray(ref_arr)
    ref_img.SetSpacing((1.2, 1.4, 2.5))
    ref_img.SetOrigin((15.0, 25.0, 35.0))
    ref_img.SetDirection((1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0))

    mask_arr = np.ones((8, 16, 24), dtype=np.uint8)
    mask_arr[0:2, :, :] = 0

    output_path = tmp_path / "nested" / "saved_mask.nii.gz"
    saved_path = DicomVolumeLoader.save_mask_as_nifti(
        mask_array=mask_arr,
        reference_image=ref_img,
        output_path=output_path,
    )

    assert saved_path == output_path
    assert output_path.is_file()

    # Read back and compare
    saved_img = sitk.ReadImage(str(output_path))
    assert saved_img.GetSize() == ref_img.GetSize()
    assert np.allclose(saved_img.GetSpacing(), ref_img.GetSpacing())
    assert np.allclose(saved_img.GetOrigin(), ref_img.GetOrigin())
    assert np.allclose(saved_img.GetDirection(), ref_img.GetDirection())
    loaded_mask_arr = sitk.GetArrayFromImage(saved_img)
    assert np.array_equal(loaded_mask_arr, mask_arr)


# =====================================================================
# Pipeline Orchestrator Azure Ingestion & Export Tests
# =====================================================================


def test_orchestrator_azure_volume_ingestion(tmp_path: Path) -> None:
    """Verify that ingest_volume correctly dispatches Azure blob and series prefix downloads."""
    mock_azure = MagicMock(spec=AzureBlobClient)
    mock_azure.is_connected = True

    workspace = tmp_path / "test_workspace"
    orchestrator = PipelineOrchestrator(
        azure_client=mock_azure,
        workspace=workspace,
    )

    # 1. blob_path download
    mock_azure.download_blob_to_file.return_value = workspace / "raw_volumes" / "test.nii.gz"
    target_path, is_dir = orchestrator.ingest_volume(
        blob_path="inputs/test.nii.gz",
        input_container="custom-container",
    )
    assert not is_dir
    assert target_path == workspace / "raw_volumes" / "test.nii.gz"
    mock_azure.download_blob_to_file.assert_called_once_with(
        container_name="custom-container",
        blob_name="inputs/test.nii.gz",
        destination_path=workspace / "raw_volumes" / "test.nii.gz",
    )

    # 2. series_prefix download
    mock_azure.reset_mock()
    target_dir, is_dir_series = orchestrator.ingest_volume(
        series_prefix="series/series_001",
        input_container="custom-container",
    )
    assert is_dir_series
    assert target_dir == workspace / "raw_series" / "series_001"
    mock_azure.download_series_prefix.assert_called_once_with(
        container_name="custom-container",
        prefix="series/series_001",
        destination_dir=workspace / "raw_series" / "series_001",
    )


def test_orchestrator_azure_export_mask_upload(tmp_path: Path) -> None:
    """Verify export_mask uploads to Azure Blob Storage when not in dry-run mode and client is connected."""
    mock_azure = MagicMock(spec=AzureBlobClient)
    mock_azure.is_connected = True
    mock_azure.upload_file_to_blob.return_value = "https://azure.blob/output/mask.nii.gz"

    workspace = tmp_path / "test_workspace"
    orchestrator = PipelineOrchestrator(
        azure_client=mock_azure,
        workspace=workspace,
    )

    ref_img = sitk.GetImageFromArray(np.zeros((8, 8, 8), dtype=np.float32))
    mask_arr = np.zeros((8, 8, 8), dtype=np.uint8)
    meta = VolumetricMetadata(study_instance_uid="STUDY_AZURE")

    # Case 1: Upload triggered when dry_run=False and is_connected=True
    local_path, blob_uri = orchestrator.export_mask(
        mask_array=mask_arr,
        reference_image=ref_img,
        metadata=meta,
        dry_run=False,
    )
    assert local_path.is_file()
    assert blob_uri == "https://azure.blob/output/mask.nii.gz"
    mock_azure.upload_file_to_blob.assert_called_once()

    # Case 2: Upload skipped when dry_run=True
    mock_azure.reset_mock()
    local_path_dry, blob_uri_dry = orchestrator.export_mask(
        mask_array=mask_arr,
        reference_image=ref_img,
        metadata=meta,
        dry_run=True,
    )
    assert local_path_dry.is_file()
    assert blob_uri_dry is None
    mock_azure.upload_file_to_blob.assert_not_called()


def test_orchestrator_end_to_end_azure_blob_run(tmp_path: Path) -> None:
    """Verify complete end-to-end pipeline run ingesting a volume blob from Azure and exporting mask."""
    workspace = tmp_path / "workspace_azure_blob"
    raw_vols = workspace / "raw_volumes"
    raw_vols.mkdir(parents=True, exist_ok=True)

    arr = np.random.uniform(low=-100.0, high=200.0, size=(32, 32, 32)).astype(np.float32)
    img = sitk.GetImageFromArray(arr)
    img.SetSpacing((1.0, 1.0, 1.0))
    vol_path = raw_vols / "patient_ct_volume.nii.gz"
    sitk.WriteImage(img, str(vol_path))

    mock_azure = MagicMock(spec=AzureBlobClient)
    mock_azure.is_connected = True
    mock_azure.download_blob_to_file.return_value = vol_path
    mock_azure.upload_file_to_blob.return_value = "https://medicalstorage.blob.core.windows.net/output/mask.nii.gz"

    engine = create_engine("sqlite:///:memory:")
    db_mgr = DatabaseManager(DatabaseSettings(), engine=engine)

    cfg = PipelineConfig()
    cfg.work_dir = workspace
    cfg.inference.roi_size = (32, 32, 32)
    cfg.inference.target_spacing = None
    cfg.inference.device = "cpu"

    orchestrator = PipelineOrchestrator(
        config=cfg,
        azure_client=mock_azure,
        db_manager=db_mgr,
        workspace=workspace,
    )

    result = orchestrator.run(
        blob_path="inputs/patient_ct_volume.nii.gz",
        modality="CT",
        dry_run=False,
    )

    assert isinstance(result, PipelineResult)
    assert result.output_blob_uri == "https://medicalstorage.blob.core.windows.net/output/mask.nii.gz"
    assert result.local_mask_path.is_file()
    assert result.study_id is not None
    assert result.run_id is not None
    assert result.mask_array.shape == (32, 32, 32)
    mock_azure.download_blob_to_file.assert_called_once()
    mock_azure.upload_file_to_blob.assert_called_once()


def test_orchestrator_end_to_end_azure_series_prefix_run(tmp_path: Path) -> None:
    """Verify complete end-to-end pipeline run downloading a DICOM series from Azure prefix and exporting mask."""
    workspace = tmp_path / "workspace_azure_series"
    series_dir = workspace / "raw_series" / "series_ct_001"
    series_dir.mkdir(parents=True, exist_ok=True)

    downloaded_slices = []
    for i in range(32):
        slice_path = _create_synthetic_dicom_slice(
            path=series_dir / f"slice_{i:03d}.dcm",
            slice_idx=i,
            rows=32,
            cols=32,
            spacing=(1.0, 1.0, 1.0),
        )
        downloaded_slices.append(slice_path)

    mock_azure = MagicMock(spec=AzureBlobClient)
    mock_azure.is_connected = True
    mock_azure.download_series_prefix.return_value = downloaded_slices
    mock_azure.upload_file_to_blob.return_value = "https://medicalstorage.blob.core.windows.net/output/mask_series.nii.gz"

    engine = create_engine("sqlite:///:memory:")
    db_mgr = DatabaseManager(DatabaseSettings(), engine=engine)

    cfg = PipelineConfig()
    cfg.work_dir = workspace
    cfg.inference.roi_size = (32, 32, 32)
    cfg.inference.target_spacing = None
    cfg.inference.device = "cpu"

    orchestrator = PipelineOrchestrator(
        config=cfg,
        azure_client=mock_azure,
        db_manager=db_mgr,
        workspace=workspace,
    )

    result = orchestrator.run(
        series_prefix="dicom_studies/series_ct_001",
        modality="CT",
        dry_run=False,
    )

    assert isinstance(result, PipelineResult)
    assert result.output_blob_uri == "https://medicalstorage.blob.core.windows.net/output/mask_series.nii.gz"
    assert result.local_mask_path.is_file()
    assert result.study_id is not None
    assert result.run_id is not None
    assert result.mask_array.shape == (32, 32, 32)
    mock_azure.download_series_prefix.assert_called_once()
    mock_azure.upload_file_to_blob.assert_called_once()


def test_safe_parse_float_and_str_edge_cases() -> None:
    """Verify safe_parse_float and safe_parse_str handle edge cases robustly."""
    # safe_parse_float
    assert safe_parse_float(None, 0.0) == 0.0
    assert safe_parse_float("", 0.0) == 0.0
    assert safe_parse_float("   ", 0.0) == 0.0
    assert safe_parse_float("none", 0.0) == 0.0
    assert safe_parse_float("null", 0.0) == 0.0
    assert safe_parse_float([], 0.0) == 0.0
    assert safe_parse_float([None], 0.0) == 0.0
    assert safe_parse_float([""], 0.0) == 0.0
    assert safe_parse_float(["40.0", "80.0"], 0.0) == 40.0
    assert safe_parse_float("40.0\\80.0", 0.0) == 40.0
    assert safe_parse_float(40) == 40.0
    assert safe_parse_float(40.5) == 40.5
    assert safe_parse_float("not_a_float", 0.0) == 0.0
    assert safe_parse_float(None) is None

    # Rejection of booleans (which are subclasses of int in Python)
    assert safe_parse_float(True, 0.0) == 0.0
    assert safe_parse_float(False, 0.0) == 0.0
    assert safe_parse_float([True], 0.0) == 0.0
    assert safe_parse_float([False], 0.0) == 0.0

    # Rejection of non-finite floats (NaN, Inf, -Inf)
    assert safe_parse_float(float("nan"), 0.0) == 0.0
    assert safe_parse_float(float("inf"), 0.0) == 0.0
    assert safe_parse_float(float("-inf"), 0.0) == 0.0
    assert safe_parse_float("nan", 0.0) == 0.0
    assert safe_parse_float("NaN", 0.0) == 0.0
    assert safe_parse_float("inf", 0.0) == 0.0
    assert safe_parse_float("-inf", 0.0) == 0.0
    assert safe_parse_float("Infinity", 0.0) == 0.0
    assert safe_parse_float("-Infinity", 0.0) == 0.0
    assert safe_parse_float(["nan"], 0.0) == 0.0

    # safe_parse_str
    assert safe_parse_str(None, "ANONYMOUS") == "ANONYMOUS"
    assert safe_parse_str("", "ANONYMOUS") == "ANONYMOUS"
    assert safe_parse_str("   ", "ANONYMOUS") == "ANONYMOUS"
    assert safe_parse_str("None", "ANONYMOUS") == "ANONYMOUS"
    assert safe_parse_str("null", "ANONYMOUS") == "ANONYMOUS"
    assert safe_parse_str("  PATIENT_123  ", "ANONYMOUS") == "PATIENT_123"
    assert safe_parse_str("CT", "CT") == "CT"

    # safe_parse_str with booleans and sequences
    assert safe_parse_str(True, "ANONYMOUS") == "ANONYMOUS"
    assert safe_parse_str(False, "ANONYMOUS") == "ANONYMOUS"
    assert safe_parse_str(["PATIENT_456"], "ANONYMOUS") == "PATIENT_456"
    assert safe_parse_str(("SERIES_01",), "ANONYMOUS") == "SERIES_01"
    assert safe_parse_str([], "ANONYMOUS") == "ANONYMOUS"
    assert safe_parse_str([None], "ANONYMOUS") == "ANONYMOUS"
    assert safe_parse_str([True], "ANONYMOUS") == "ANONYMOUS"


def test_dicom_volume_loader_extract_pydicom_metadata_empty_and_malformed_tags(tmp_path: Path) -> None:
    """Verify _extract_pydicom_metadata preserves clinical metadata when window/rescale tags are empty or malformed."""
    slice_path = tmp_path / "slice_empty_tags.dcm"

    file_meta = FileMetaDataset()
    file_meta.MediaStorageSOPClassUID = pydicom.uid.CTImageStorage
    file_meta.MediaStorageSOPInstanceUID = pydicom.uid.generate_uid()
    file_meta.TransferSyntaxUID = pydicom.uid.ExplicitVRLittleEndian

    ds = Dataset()
    ds.file_meta = file_meta
    ds.PatientID = "REAL_PATIENT_123"
    ds.StudyInstanceUID = "1.2.3.4.5"
    ds.SeriesInstanceUID = "1.2.3.4.5.6"
    ds.Modality = "CT"
    ds.BodyPartExamined = "CHEST"
    ds.SliceThickness = "2.5"
    ds.PatientSex = "M"
    # Empty tags that previously triggered TypeError / IndexError and wiped out all metadata
    ds.WindowCenter = []
    ds.WindowWidth = ""

    pydicom.dcmwrite(str(slice_path), ds, enforce_file_format=True)

    loader = DicomVolumeLoader()
    meta = loader._extract_pydicom_metadata(slice_path)

    assert meta.patient_id == "REAL_PATIENT_123"
    assert meta.study_instance_uid == "1.2.3.4.5"
    assert meta.series_instance_uid == "1.2.3.4.5.6"
    assert meta.modality == "CT"
    assert meta.body_part == "CHEST"
    assert meta.window_center is None
    assert meta.window_width is None
    assert meta.rescale_intercept == 0.0
    assert meta.rescale_slope == 1.0
    assert meta.extra_tags.get("SliceThickness") == "2.5"
    assert meta.extra_tags.get("PatientSex") == "M"


def test_dicom_volume_loader_load_volume_file_clean_stem(tmp_path: Path) -> None:
    """Verify load_volume_file strips .nii.gz properly so study_instance_uid has no .nii suffix."""
    arr = np.zeros((8, 8, 8), dtype=np.float32)
    img = sitk.GetImageFromArray(arr)
    nii_path = tmp_path / "scan_patient_99.nii.gz"
    sitk.WriteImage(img, str(nii_path))

    loader = DicomVolumeLoader()
    _, meta = loader.load_volume_file(nii_path)

    assert meta.study_instance_uid == "scan_patient_99"
    assert not meta.study_instance_uid.endswith(".nii")


def test_dicom_volume_loader_load_volume_file_single_dcm(tmp_path: Path) -> None:
    """Verify load_volume_file extracts DICOM tags when given a standalone .dcm file."""
    slice_path = tmp_path / "single_slice.dcm"
    _create_synthetic_dicom_slice(
        path=slice_path,
        patient_id="PATIENT_STANDALONE",
        study_uid="1.2.999.1",
        series_uid="1.2.999.2",
    )

    loader = DicomVolumeLoader()
    sitk_img, meta = loader.load_volume_file(slice_path)

    assert isinstance(sitk_img, sitk.Image)
    assert meta.patient_id == "PATIENT_STANDALONE"
    assert meta.study_instance_uid == "1.2.999.1"
    assert meta.series_instance_uid == "1.2.999.2"


def test_dicom_volume_loader_save_mask_as_nifti_large_label_dtype(tmp_path: Path) -> None:
    """Verify save_mask_as_nifti supports multi-label masks > 255 without uint8 overflow."""
    ref_img = sitk.GetImageFromArray(np.zeros((4, 4, 4), dtype=np.float32))
    ref_img.SetSpacing((1.0, 1.0, 1.0))

    # Mask with label 300 (would wrap to 44 with uint8)
    mask_arr = np.zeros((4, 4, 4), dtype=np.int32)
    mask_arr[1, 1, 1] = 300

    out_file = tmp_path / "mask_uint16.nii.gz"
    DicomVolumeLoader.save_mask_as_nifti(mask_arr, ref_img, out_file)

    loaded_img = sitk.ReadImage(str(out_file))
    loaded_arr = sitk.GetArrayFromImage(loaded_img)
    assert loaded_arr[1, 1, 1] == 300
    assert np.array_equal(loaded_arr, mask_arr)


def test_azure_client_string_path_support(tmp_path: Path) -> None:
    """Verify download_blob_to_file, download_series_prefix, and upload_file_to_blob accept str paths."""
    client, mock_bsc = _make_connected_client()
    mock_cc = MagicMock()
    mock_bc = MagicMock()
    mock_bsc.get_container_client.return_value = mock_cc
    mock_cc.get_blob_client.return_value = mock_bc

    # download_blob_to_file with str path
    str_dest = str(tmp_path / "str_dest" / "vol.nii.gz")
    res = client.download_blob_to_file("med-container", "vol.nii.gz", str_dest)
    assert isinstance(res, Path)
    assert res == Path(str_dest).resolve()

    # download_series_prefix with str dir
    mock_blob = MagicMock()
    mock_blob.name = "series/slice_01.dcm"
    mock_cc.list_blobs.return_value = [mock_blob]
    str_dir = str(tmp_path / "str_series")
    downloaded = client.download_series_prefix("med-container", "series/", str_dir)
    assert len(downloaded) == 1
    assert isinstance(downloaded[0], Path)

    # upload_file_to_blob with str path
    dummy_file = tmp_path / "upload_target.nii.gz"
    dummy_file.write_bytes(b"DATA")
    mock_bc.url = "https://mock.blob.core.windows.net/med-container/upload_target.nii.gz"
    url = client.upload_file_to_blob("med-container", "upload_target.nii.gz", str(dummy_file))
    assert url == mock_bc.url


def test_mask_writer_standalone_save_mask_as_nifti_with_sitk_image(tmp_path: Path) -> None:
    """Verify standalone save_mask_as_nifti saves mask accurately with sitk.Image reference."""
    ref_arr = np.zeros((6, 12, 18), dtype=np.float32)
    ref_img = sitk.GetImageFromArray(ref_arr)
    ref_img.SetSpacing((1.1, 1.2, 2.0))
    ref_img.SetOrigin((5.0, 15.0, 25.0))

    mask_arr = np.ones((6, 12, 18), dtype=np.uint8)
    out_file = tmp_path / "mask_sitk_ref.nii.gz"

    result_path = save_mask_as_nifti(
        mask_array=mask_arr,
        reference_image=ref_img,
        output_path=out_file,
    )
    assert result_path == out_file
    assert out_file.is_file()

    loaded = sitk.ReadImage(str(out_file))
    assert loaded.GetSize() == (18, 12, 6)
    assert np.allclose(loaded.GetSpacing(), (1.1, 1.2, 2.0))
    assert np.allclose(loaded.GetOrigin(), (5.0, 15.0, 25.0))
    assert np.array_equal(sitk.GetArrayFromImage(loaded), mask_arr)


def test_mask_writer_standalone_save_mask_as_nifti_with_volumetric_metadata(tmp_path: Path) -> None:
    """Verify save_mask_as_nifti saves mask accurately using VolumetricMetadata reference geometry."""
    metadata = VolumetricMetadata(
        dimensions=(15, 10, 5),  # (X, Y, Z)
        spacing=(0.8, 0.8, 1.5),
        origin=(10.0, 20.0, 30.0),
        direction=(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0),
        spatial_orientation="RAS",
    )

    mask_arr = np.zeros((5, 10, 15), dtype=np.uint8)  # (Z, Y, X)
    mask_arr[2, 5, 7] = 1

    out_file = tmp_path / "mask_meta_ref.nii.gz"
    result_path = save_mask_as_nifti(
        mask_array=mask_arr,
        reference=metadata,
        output_path=out_file,
    )
    assert result_path == out_file
    assert out_file.is_file()

    loaded = sitk.ReadImage(str(out_file))
    assert loaded.GetSize() == (15, 10, 5)
    assert np.allclose(loaded.GetSpacing(), (0.8, 0.8, 1.5))
    assert np.allclose(loaded.GetOrigin(), (10.0, 20.0, 30.0))
    assert np.allclose(loaded.GetDirection(), (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0))
    assert np.array_equal(sitk.GetArrayFromImage(loaded), mask_arr)


def test_volumetric_mask_writer_class(tmp_path: Path) -> None:
    """Verify VolumetricMaskWriter class manages default output directory and filename routing."""
    out_dir = tmp_path / "staging_masks"
    writer = VolumetricMaskWriter(default_output_dir=out_dir)
    assert out_dir.is_dir()

    ref_img = sitk.GetImageFromArray(np.zeros((4, 8, 8), dtype=np.float32))
    ref_img.SetSpacing((1.0, 1.0, 1.0))
    mask_arr = np.zeros((4, 8, 8), dtype=np.uint8)

    # 1. Write via filename relative to default_output_dir
    saved = writer.write_mask(mask_arr, reference=ref_img, filename="pred.nii.gz")
    assert saved == out_dir / "pred.nii.gz"
    assert saved.is_file()

    # 2. Write via explicit output_path
    custom_path = tmp_path / "custom" / "custom_mask.nii.gz"
    saved_custom = writer.write_mask(mask_arr, reference=ref_img, output_path=custom_path)
    assert saved_custom == custom_path
    assert custom_path.is_file()

    # 3. Missing both output_path and filename raises ValueError
    writer_no_dir = VolumetricMaskWriter()
    with pytest.raises(ValueError, match="Either output_path or filename"):
        writer_no_dir.write_mask(mask_arr, reference=ref_img)


def test_mask_writer_validation_errors(tmp_path: Path) -> None:
    """Verify mask writer input validation for reference types and output paths."""
    mask_arr = np.zeros((4, 4, 4), dtype=np.uint8)
    ref_img = sitk.GetImageFromArray(np.zeros((4, 4, 4), dtype=np.float32))

    # Missing reference
    with pytest.raises(TypeError, match="reference_image must be a SimpleITK Image or VolumetricMetadata, got None"):
        save_mask_as_nifti(mask_arr, reference=None, output_path=tmp_path / "out.nii.gz")

    # Invalid reference type
    with pytest.raises(TypeError, match="reference_image must be a SimpleITK Image or VolumetricMetadata, got int"):
        save_mask_as_nifti(mask_arr, reference=12345, output_path=tmp_path / "out.nii.gz")  # type: ignore[arg-type]

    # Missing output_path
    with pytest.raises(ValueError, match="output_path must be specified"):
        save_mask_as_nifti(mask_arr, reference=ref_img, output_path=None)


def test_extract_pydicom_metadata_and_sitk_to_numpy_standalone(tmp_path: Path) -> None:
    """Verify standalone extract_pydicom_metadata and sitk_to_numpy functions."""
    slice_path = tmp_path / "slice_standalone.dcm"
    _create_synthetic_dicom_slice(
        path=slice_path,
        patient_id="STANDALONE_PAT",
        study_uid="1.2.3.99",
        series_uid="1.2.3.99.1",
        modality="CT",
    )

    metadata = extract_pydicom_metadata(slice_path)
    assert metadata.patient_id == "STANDALONE_PAT"
    assert metadata.study_instance_uid == "1.2.3.99"
    assert metadata.series_instance_uid == "1.2.3.99.1"
    assert metadata.modality == "CT"

    # sitk_to_numpy
    img = sitk.GetImageFromArray(np.full((3, 4, 5), fill_value=42.0, dtype=np.float32))
    arr = sitk_to_numpy(img)
    assert isinstance(arr, np.ndarray)
    assert arr.shape == (3, 4, 5)
    assert arr.dtype == np.float32
    assert np.allclose(arr, 42.0)


def test_azure_client_enhanced_input_validation(tmp_path: Path) -> None:
    """Verify AzureBlobClient validates container names, blob names, prefixes, and paths."""
    client, mock_bsc = _make_connected_client()
    dummy_file = tmp_path / "dummy.txt"
    dummy_file.write_text("sample")

    # 1. download_blob_to_stream validation
    with pytest.raises(ValueError, match="Invalid Azure Blob container name"):
        client.download_blob_to_stream("INVALID_CONTAINER", "vol.nii.gz")
    with pytest.raises(ValueError, match="blob_name must be a non-empty string"):
        client.download_blob_to_stream("valid-container", "")
    with pytest.raises(ValueError, match="blob_name must be a non-empty string"):
        client.download_blob_to_stream("valid-container", "   ")
    with pytest.raises(ValueError, match="blob_name must be a non-empty string"):
        client.download_blob_to_stream("valid-container", None)  # type: ignore[arg-type]

    # 2. download_blob_to_file validation
    with pytest.raises(ValueError, match="Invalid Azure Blob container name"):
        client.download_blob_to_file("in--valid", "vol.nii.gz", tmp_path / "dest.nii.gz")
    with pytest.raises(ValueError, match="blob_name must be a non-empty string"):
        client.download_blob_to_file("valid-container", "", tmp_path / "dest.nii.gz")
    with pytest.raises(ValueError, match="destination_path cannot be empty"):
        client.download_blob_to_file("valid-container", "vol.nii.gz", "")

    # 3. download_series_prefix validation
    with pytest.raises(ValueError, match="Invalid Azure Blob container name"):
        client.download_series_prefix("-invalid", "series/", tmp_path / "dest")
    with pytest.raises(ValueError, match="prefix must be a non-empty string"):
        client.download_series_prefix("valid-container", "", tmp_path / "dest")
    with pytest.raises(ValueError, match="destination_dir cannot be empty"):
        client.download_series_prefix("valid-container", "series/", "")

    # 4. upload_file_to_blob validation
    with pytest.raises(ValueError, match="Invalid Azure Blob container name"):
        client.upload_file_to_blob("invalid-", "blob.txt", dummy_file)
    with pytest.raises(ValueError, match="blob_name must be a non-empty string"):
        client.upload_file_to_blob("valid-container", "", dummy_file)
    with pytest.raises(ValueError, match="source_path cannot be empty"):
        client.upload_file_to_blob("valid-container", "blob.txt", "")

    # 5. list_blobs validation
    with pytest.raises(ValueError, match="Invalid Azure Blob container name"):
        client.list_blobs("INVALID_UPPER")
    with pytest.raises(TypeError, match="prefix must be a string"):
        client.list_blobs("valid-container", prefix=123)  # type: ignore[arg-type]


def test_validate_input_sources(tmp_path: Path) -> None:
    """Verify validate_input_sources correctly parses single sources and rejects missing/conflicting sources."""
    local_file = tmp_path / "volume.nii.gz"
    local_file.write_text("dummy")

    # Valid cases
    b, p, l = validate_input_sources(local_input=local_file)
    assert b is None and p is None and l == local_file.resolve()

    b, p, l = validate_input_sources(blob_path="volumes/study1.nii.gz")
    assert b == "volumes/study1.nii.gz" and p is None and l is None

    b, p, l = validate_input_sources(series_prefix="series/series_001/")
    assert b is None and p == "series/series_001/" and l is None

    # Missing sources
    with pytest.raises(ValueError, match="No input volume source specified"):
        validate_input_sources()

    with pytest.raises(ValueError, match="No input volume source specified"):
        validate_input_sources(blob_path="", series_prefix="  ", local_input=None)

    # Conflicting sources
    with pytest.raises(ValueError, match="Conflicting input volume sources"):
        validate_input_sources(blob_path="a.nii.gz", series_prefix="b/")

    with pytest.raises(ValueError, match="Conflicting input volume sources"):
        validate_input_sources(blob_path="a.nii.gz", local_input=local_file)

    with pytest.raises(ValueError, match="Conflicting input volume sources"):
        validate_input_sources(series_prefix="b/", local_input=local_file)

    with pytest.raises(ValueError, match="Conflicting input volume sources"):
        validate_input_sources(blob_path="a.nii.gz", series_prefix="b/", local_input=local_file)


def test_volume_ingester_local_resolution(tmp_path: Path) -> None:
    """Verify VolumeIngester resolves local files and directories accurately."""
    ingester = VolumeIngester(workspace=tmp_path / "workspace")

    # 1. Local file
    local_file = tmp_path / "study.nii.gz"
    local_file.write_text("data")
    path, is_dir = ingester.ingest(local_input=local_file)
    assert path == local_file.resolve()
    assert is_dir is False

    # 2. Local directory
    local_dir = tmp_path / "dicom_series"
    local_dir.mkdir()
    path_dir, is_dir_true = ingester.ingest(local_input=local_dir)
    assert path_dir == local_dir.resolve()
    assert is_dir_true is True

    # 3. Missing local path raises FileNotFoundError
    with pytest.raises(FileNotFoundError, match="Local input path not found"):
        ingester.ingest(local_input=tmp_path / "nonexistent.nii.gz")


def test_volume_ingester_azure_downloads(tmp_path: Path) -> None:
    """Verify VolumeIngester coordinates Azure blob and DICOM series prefix downloads."""
    mock_azure = MagicMock(spec=AzureBlobClient)
    workspace = tmp_path / "workspace"
    ingester = VolumeIngester(azure_client=mock_azure, workspace=workspace)

    assert ingester.raw_volumes_dir == workspace / "raw_volumes"
    assert ingester.raw_series_dir == workspace / "raw_series"

    # 1. Azure blob download
    dest_file = workspace / "raw_volumes" / "patient.nii.gz"
    mock_azure.download_blob_to_file.return_value = dest_file
    res_path, res_is_dir = ingester.ingest(
        blob_path="inputs/patient.nii.gz",
        input_container="custom-container",
    )
    assert res_path == dest_file
    assert res_is_dir is False
    mock_azure.download_blob_to_file.assert_called_once_with(
        container_name="custom-container",
        blob_name="inputs/patient.nii.gz",
        destination_path=dest_file,
    )

    # 2. Azure series prefix download
    mock_azure.reset_mock()
    dest_series = workspace / "raw_series" / "series_01"
    mock_azure.download_series_prefix.return_value = [dest_series / "slice1.dcm"]
    res_series_path, res_series_is_dir = ingester.ingest(
        series_prefix="dicom/series_01",
        input_container="custom-container",
    )
    assert res_series_path == dest_series
    assert res_series_is_dir is True
    mock_azure.download_series_prefix.assert_called_once_with(
        container_name="custom-container",
        prefix="dicom/series_01",
        destination_dir=dest_series,
    )


def test_volume_ingester_validation_errors(tmp_path: Path) -> None:
    """Verify VolumeIngester error handling for missing client, invalid containers, and empty workspace."""
    # 1. Empty workspace path validation
    with pytest.raises(ValueError, match="workspace cannot be an empty path"):
        VolumeIngester(workspace="")
    with pytest.raises(ValueError, match="workspace cannot be an empty path"):
        VolumeIngester(workspace="   ")

    # 2. Cloud ingestion requires azure_client
    offline_ingester = VolumeIngester(azure_client=None, workspace=tmp_path)
    with pytest.raises(RuntimeError, match="AzureBlobClient is required"):
        offline_ingester.ingest(blob_path="vol.nii.gz")
    with pytest.raises(RuntimeError, match="AzureBlobClient is required"):
        offline_ingester.ingest(series_prefix="series/")

    # 3. Invalid container name validation
    mock_azure = MagicMock(spec=AzureBlobClient)
    ingester = VolumeIngester(azure_client=mock_azure, workspace=tmp_path)
    with pytest.raises(ValueError, match="Invalid Azure Blob container name"):
        ingester.ingest(blob_path="vol.nii.gz", input_container="INVALID_CONTAINER")


def test_volumetric_metadata_continuous_index_robustness() -> None:
    """Verify continuous_index_to_physical_point and get_slice_plane_and_position handle malformed/truncated tuples and validate inputs."""
    # 1. Truncated spacing tuple (e.g. 1 element) safely padded with 1.0
    meta_short = VolumetricMetadata(
        spacing=(2.5,),
        origin=(10.0,),
    )
    pt = meta_short.continuous_index_to_physical_point((2.0, 3.0, 4.0))
    # px = 10.0 + 2.0 * 2.5 = 15.0; py = 0.0 + 3.0 * 1.0 = 3.0; pz = 0.0 + 4.0 * 1.0 = 4.0
    assert pt == (15.0, 3.0, 4.0)

    # 2. get_slice_plane_and_position works with truncated spacing/origin
    plane, pos = meta_short.get_slice_plane_and_position(5)
    assert plane == "axial"
    assert pos == 5.0

    # 3. Rejection of boolean coordinates
    with pytest.raises(TypeError, match="coordinates cannot be boolean"):
        meta_short.continuous_index_to_physical_point((True, 1.0, 2.0))

    # 4. Rejection of non-numeric coordinates
    with pytest.raises(ValueError, match="coordinates must be valid numbers"):
        meta_short.continuous_index_to_physical_point(("not_a_num", 1.0, 2.0))

    # 5. Rejection of non-finite coordinates (NaN/Inf)
    with pytest.raises(ValueError, match="coordinates must be finite"):
        meta_short.continuous_index_to_physical_point((float("nan"), 1.0, 2.0))
    with pytest.raises(ValueError, match="coordinates must be finite"):
        meta_short.continuous_index_to_physical_point((float("inf"), 1.0, 2.0))

    # 6. get_slice_plane_and_position input validation
    with pytest.raises(TypeError, match="slice_index cannot be a boolean"):
        meta_short.get_slice_plane_and_position(True)
    with pytest.raises(ValueError, match="slice_index must be a valid number"):
        meta_short.get_slice_plane_and_position("invalid")
    with pytest.raises(ValueError, match="slice_index must be a finite number"):
        meta_short.get_slice_plane_and_position(float("nan"))
    with pytest.raises(ValueError, match="slice_index must be a finite number"):
        meta_short.get_slice_plane_and_position(float("inf"))


def test_validate_input_sources_empty_and_dot_paths() -> None:
    """Verify validate_input_sources rejects empty/dot Path objects and placeholder strings."""
    with pytest.raises(ValueError, match="No input volume source specified"):
        validate_input_sources(local_input=Path(""))

    with pytest.raises(ValueError, match="No input volume source specified"):
        validate_input_sources(local_input=Path("."))

    with pytest.raises(ValueError, match="No input volume source specified"):
        validate_input_sources(local_input="none")

    with pytest.raises(ValueError, match="No input volume source specified"):
        validate_input_sources(local_input="null")


def test_resolve_dicom_series_files_decoupled(tmp_path: Path) -> None:
    """Validate standalone resolve_dicom_series_files slice discovery, fallback globbing, and errors."""
    # 1. Missing directory raises FileNotFoundError
    with pytest.raises(FileNotFoundError, match="DICOM series directory not found"):
        resolve_dicom_series_files(tmp_path / "non_existent_folder")

    # 2. Empty directory raises ValueError
    empty_dir = tmp_path / "empty_dir"
    empty_dir.mkdir()
    with pytest.raises(ValueError, match="No valid DICOM series or .dcm files found"):
        resolve_dicom_series_files(empty_dir)

    # 3. Direct .dcm files fallback when no GDCM series IDs are detected
    dcm_dir = tmp_path / "direct_dcm_dir"
    dcm_dir.mkdir()
    slice_1 = dcm_dir / "slice_b.dcm"
    slice_2 = dcm_dir / "slice_a.dcm"
    _create_synthetic_dicom_slice(slice_1, slice_idx=1)
    _create_synthetic_dicom_slice(slice_2, slice_idx=0)

    # Mock GDCM series IDs to return empty to exercise fallback
    mock_reader = MagicMock()
    mock_reader.GetGDCMSeriesIDs.return_value = ()
    files = resolve_dicom_series_files(dcm_dir, series_reader=mock_reader)
    assert len(files) == 2
    assert Path(files[0]).name == "slice_a.dcm"
    assert Path(files[1]).name == "slice_b.dcm"

    # 4. Standard GDCM series resolution
    mock_reader_with_series = MagicMock()
    mock_reader_with_series.GetGDCMSeriesIDs.return_value = ("1.2.3.4",)
    mock_reader_with_series.GetGDCMSeriesFileNames.return_value = [str(slice_2), str(slice_1)]
    resolved = resolve_dicom_series_files(dcm_dir, series_reader=mock_reader_with_series)
    assert resolved == [str(slice_2), str(slice_1)]
    mock_reader_with_series.GetGDCMSeriesFileNames.assert_called_once_with(str(dcm_dir), "1.2.3.4")


def test_extract_volume_file_metadata_decoupled(tmp_path: Path) -> None:
    """Validate standalone extract_volume_file_metadata for NIfTI and DICOM files."""
    # 1. Missing file raises FileNotFoundError
    with pytest.raises(FileNotFoundError, match="Volume file not found"):
        extract_volume_file_metadata(tmp_path / "non_existent.nii.gz")

    # 2. .nii.gz format: extracts clean study UID and detects CT/MRI modality heuristic
    nii_ct = tmp_path / "patient_ct_scan_01.nii.gz"
    nii_ct.write_bytes(b"dummy_nifti")
    meta_ct = extract_volume_file_metadata(nii_ct)
    assert meta_ct.study_instance_uid == "patient_ct_scan_01"
    assert not meta_ct.study_instance_uid.endswith(".nii")
    assert meta_ct.modality == "CT"

    nii_mri = tmp_path / "brain_mri_flair.nii.gz"
    nii_mri.write_bytes(b"dummy_mri")
    meta_mri = extract_volume_file_metadata(nii_mri)
    assert meta_mri.study_instance_uid == "brain_mri_flair"
    assert meta_mri.modality == "MRI"

    # Fallback modality override
    meta_override = extract_volume_file_metadata(nii_mri, fallback_modality="CBCT")
    assert meta_override.modality == "CBCT"

    # 3. Standalone .dcm file: extracts clinical DICOM tags via pydicom
    dcm_file = tmp_path / "standalone_slice.dcm"
    _create_synthetic_dicom_slice(
        path=dcm_file,
        patient_id="PATIENT_EXTRACT_TEST",
        study_uid="1.2.840.10008.99.1",
        series_uid="1.2.840.10008.99.2",
    )
    meta_dcm = extract_volume_file_metadata(dcm_file)
    assert meta_dcm.patient_id == "PATIENT_EXTRACT_TEST"
    assert meta_dcm.study_instance_uid == "1.2.840.10008.99.1"
    assert meta_dcm.series_instance_uid == "1.2.840.10008.99.2"


def test_orient_and_populate_geometry_decoupled() -> None:
    """Validate standalone orient_and_populate_geometry image reorientation and metadata updates."""
    arr = np.zeros((10, 12, 14), dtype=np.float32)
    img = sitk.GetImageFromArray(arr)
    img.SetSpacing((1.5, 2.0, 2.5))
    img.SetOrigin((5.0, 10.0, 15.0))

    meta = VolumetricMetadata()
    oriented_img, updated_meta = orient_and_populate_geometry(img, meta, target_orientation="LPS")

    assert sitk.DICOMOrientImageFilter_GetOrientationFromDirectionCosines(oriented_img.GetDirection()) == "LPS"
    assert updated_meta.spatial_orientation == "LPS"
    assert updated_meta.dimensions == oriented_img.GetSize()
    assert updated_meta.spacing == oriented_img.GetSpacing()
    assert updated_meta.origin == oriented_img.GetOrigin()
    assert updated_meta.direction == oriented_img.GetDirection()

    # Orientation code validation check
    with pytest.raises(ValueError, match="Invalid 3D anatomical orientation"):
        orient_and_populate_geometry(img, meta, target_orientation="INVALID")


def test_dicom_volume_loader_load_polymorphic_interface(tmp_path: Path) -> None:
    """Verify DicomVolumeLoader.load polymorphic entrypoint auto-routes to series vs file loading."""
    loader = DicomVolumeLoader(target_orientation="RAS")

    # 1. Directory routing
    series_dir = tmp_path / "poly_series"
    series_dir.mkdir()
    for idx in range(3):
        _create_synthetic_dicom_slice(
            path=series_dir / f"slice_{idx:02d}.dcm",
            study_uid="1.2.840.10008.88.1",
            slice_idx=idx,
        )

    img_dir, meta_dir = loader.load(series_dir)
    assert isinstance(img_dir, sitk.Image)
    assert meta_dir.study_instance_uid == "1.2.840.10008.88.1"

    # 2. File routing
    arr = np.zeros((8, 8, 8), dtype=np.float32)
    img = sitk.GetImageFromArray(arr)
    file_path = tmp_path / "poly_vol.nii.gz"
    sitk.WriteImage(img, str(file_path))

    img_file, meta_file = loader.load(file_path)
    assert isinstance(img_file, sitk.Image)
    assert meta_file.study_instance_uid == "poly_vol"

    # 3. Explicit is_dicom_dir flag override
    img_override, meta_override = loader.load(series_dir, is_dicom_dir=True)
    assert isinstance(img_override, sitk.Image)

    # 4. Staticmethod aliases match helper functions
    assert loader.resolve_series_files is resolve_dicom_series_files
    assert loader.extract_file_metadata is extract_volume_file_metadata
    assert loader.orient_geometry is orient_and_populate_geometry


def test_extract_volume_file_metadata_dcm_fallback_uids(tmp_path: Path) -> None:
    """Verify extract_volume_file_metadata assigns fallback UIDs if a standalone .dcm file lacks them."""
    slice_path = tmp_path / "orphan_study_series.dcm"
    file_meta = FileMetaDataset()
    file_meta.MediaStorageSOPClassUID = pydicom.uid.CTImageStorage
    file_meta.MediaStorageSOPInstanceUID = pydicom.uid.generate_uid()
    file_meta.TransferSyntaxUID = pydicom.uid.ExplicitVRLittleEndian

    ds = Dataset()
    ds.file_meta = file_meta
    ds.PatientID = "PATIENT_ORPHAN"
    ds.Modality = "CT"
    # Explicitly empty UIDs
    ds.StudyInstanceUID = ""
    ds.SeriesInstanceUID = ""

    pydicom.dcmwrite(str(slice_path), ds, enforce_file_format=True)

    meta = extract_volume_file_metadata(slice_path)
    assert meta.patient_id == "PATIENT_ORPHAN"
    assert meta.study_instance_uid == "orphan_study_series"
    assert meta.series_instance_uid == "orphan_study_series.dcm"


def test_resolve_dicom_series_files_empty_results_raises_value_error(tmp_path: Path) -> None:
    """Verify resolve_dicom_series_files raises ValueError when series file discovery returns no files."""
    series_dir = tmp_path / "empty_series_dir"
    series_dir.mkdir()

    with patch("SimpleITK.ImageSeriesReader.GetGDCMSeriesIDs", return_value=["1.2.3.4"]), \
         patch("SimpleITK.ImageSeriesReader.GetGDCMSeriesFileNames", return_value=[]):
        with pytest.raises(ValueError, match="Could not retrieve DICOM slice filenames from"):
            resolve_dicom_series_files(series_dir)


def test_volumetric_metadata_direction_matrix_dominant_coronal_and_sagittal() -> None:
    """Verify get_slice_plane_and_position resolves coronal and sagittal planes via direction matrix."""
    # Coronal: dominant Y axis (axis index 1 in [2, 5, 8])
    # direction: [X_x, X_y, X_z,  Y_x, Y_y, Y_z,  Z_x, Z_y, Z_z]
    # Here Z direction is (0, 1, 0), so indices 2=0, 5=1, 8=0 -> argmax is index 1 -> coronal
    coronal_meta = VolumetricMetadata(
        origin=(10.0, 20.0, 30.0),
        spacing=(1.0, 1.0, 1.0),
        direction=(1.0, 0.0, 0.0,  0.0, 0.0, 1.0,  0.0, 1.0, 0.0),
        spatial_orientation="",
    )
    plane, _ = coronal_meta.get_slice_plane_and_position(5)
    assert plane == "coronal"

    # Sagittal: dominant X axis (axis index 0 in [2, 5, 8])
    # Here dir[2]=1.0, dir[5]=0.0, dir[8]=0.0 -> argmax is index 0 -> sagittal
    sagittal_meta = VolumetricMetadata(
        origin=(10.0, 20.0, 30.0),
        spacing=(1.0, 1.0, 1.0),
        direction=(0.0, 0.0, 1.0,  1.0, 0.0, 0.0,  0.0, 1.0, 0.0),
        spatial_orientation="",
    )
    plane_sag, _ = sagittal_meta.get_slice_plane_and_position(5)
    assert plane_sag == "sagittal"


def test_safe_parse_float_custom_and_fallback_types() -> None:
    """Verify safe_parse_float handles Decimal, custom objects with __float__, and non-convertible types."""
    from decimal import Decimal

    # Decimal converts cleanly
    assert safe_parse_float(Decimal("42.5")) == 42.5
    # Non-finite Decimal falls back to default
    assert safe_parse_float(Decimal("NaN"), 0.0) == 0.0
    assert safe_parse_float(Decimal("Infinity"), -1.0) == -1.0

    # Custom object convertible to float
    class ConvertibleFloat:
        def __float__(self) -> float:
            return 99.5

    assert safe_parse_float(ConvertibleFloat()) == 99.5

    # Custom object where __float__ raises ValueError
    class BadFloatVal:
        def __float__(self) -> float:
            raise ValueError("bad float conversion")

    assert safe_parse_float(BadFloatVal(), 12.0) == 12.0

    # Non-convertible generic object (raises TypeError on float())
    class Unconvertible:
        pass

    assert safe_parse_float(Unconvertible(), 7.0) == 7.0


def test_volumetric_metadata_truncated_spacing_and_default_geometry() -> None:
    """Verify VolumetricMetadata handles truncated spacing tuples for voxel volume and pixel area."""
    # spacing with < 3 elements returns 1.0 for voxel_volume_mm3
    meta_short = VolumetricMetadata(spacing=(1.5, 2.0))
    assert meta_short.voxel_volume_mm3 == 1.0

    # spacing with < 2 elements returns 1.0 for pixel_area_slice_mm2 and pixel_area_axial_mm2
    meta_single = VolumetricMetadata(spacing=(1.5,))
    assert meta_single.pixel_area_slice_mm2 == 1.0
    assert meta_single.pixel_area_axial_mm2 == 1.0

    # empty spacing returns 1.0
    meta_empty = VolumetricMetadata(spacing=())
    assert meta_empty.voxel_volume_mm3 == 1.0
    assert meta_empty.pixel_area_slice_mm2 == 1.0


def test_volumetric_metadata_direction_matrix_dominant_axial_and_fallback() -> None:
    """Verify get_slice_plane_and_position resolves axial plane via direction matrix and fallback."""
    # Dominant axis 2 (axial) via direction matrix when spatial_orientation is empty
    axial_meta = VolumetricMetadata(
        origin=(10.0, 20.0, 30.0),
        spacing=(1.0, 1.0, 1.0),
        direction=(1.0, 0.0, 0.0,  0.0, 1.0, 0.0,  0.0, 0.0, 1.0),
        spatial_orientation="",
    )
    plane_ax, pos_ax = axial_meta.get_slice_plane_and_position(3)
    assert plane_ax == "axial"
    assert pos_ax == 33.0

    # Fallback to axial when spatial_orientation is empty and len(direction) != 9
    fallback_meta = VolumetricMetadata(
        origin=(10.0, 20.0, 30.0),
        spacing=(1.0, 1.0, 1.0),
        direction=(),
        spatial_orientation="",
    )
    plane_fb, pos_fb = fallback_meta.get_slice_plane_and_position(4)
    assert plane_fb == "axial"
    assert pos_fb == 34.0


def test_mask_writer_without_default_output_dir(tmp_path: Path) -> None:
    """Verify VolumetricMaskWriter resolves filename directly when default_output_dir is None."""
    writer = VolumetricMaskWriter(default_output_dir=None)
    mask_arr = np.zeros((4, 8, 8), dtype=np.uint8)
    ref_img = sitk.GetImageFromArray(np.zeros((4, 8, 8), dtype=np.float32))
    ref_img.SetSpacing((1.0, 1.0, 1.0))
    target_file = tmp_path / "standalone_mask.nii.gz"

    saved = writer.write_mask(mask_arr, reference=ref_img, filename=str(target_file))
    assert saved == target_file.resolve()
    assert saved.is_file()


def test_volume_ingester_default_workspace() -> None:
    """Verify VolumeIngester defaults to /tmp/medical_segmentation_workspace when workspace is None."""
    ingester = VolumeIngester(workspace=None)
    expected_workspace = Path("/tmp/medical_segmentation_workspace").resolve()
    assert ingester.workspace == expected_workspace
    assert ingester.workspace.is_dir()
    assert ingester.raw_volumes_dir == expected_workspace / "raw_volumes"
    assert ingester.raw_series_dir == expected_workspace / "raw_series"


def test_volumetric_metadata_nonstandard_3char_orientation_fallback() -> None:
    """Verify get_slice_plane_and_position falls through to direction matrix when 3-char code has unrecognized last char."""
    meta = VolumetricMetadata(
        origin=(10.0, 20.0, 30.0),
        spacing=(1.0, 1.0, 1.0),
        direction=(1.0, 0.0, 0.0,  0.0, 0.0, 1.0,  0.0, 1.0, 0.0),  # dominant Y (coronal)
        spatial_orientation="XYZ",
    )
    plane, pos = meta.get_slice_plane_and_position(5)
    assert plane == "coronal"
    assert pos == 25.0


def test_extract_pydicom_metadata_null_and_empty_extra_tags(tmp_path: Path) -> None:
    """Verify extract_pydicom_metadata ignores extra tags that are None, empty strings, 'none', or 'null'."""
    slice_path = _create_synthetic_dicom_slice(
        tmp_path / "slice_null_tags.dcm",
        patient_id="P_NULL",
        study_uid="1.2.3",
        series_uid="1.2.3.4",
        window_center=None,
        window_width=None,
    )
    ds = pydicom.dcmread(str(slice_path))
    ds.SliceThickness = None
    ds.PatientSex = "none"
    ds.Manufacturer = ""
    ds.PatientAge = "null"
    ds.SeriesDescription = "   "
    ds.StudyDescription = "Valid Study"
    pydicom.dcmwrite(str(slice_path), ds)

    meta = extract_pydicom_metadata(slice_path)
    assert "SliceThickness" not in meta.extra_tags
    assert "PatientSex" not in meta.extra_tags
    assert "Manufacturer" not in meta.extra_tags
    assert "PatientAge" not in meta.extra_tags
    assert "SeriesDescription" not in meta.extra_tags
    assert meta.extra_tags.get("StudyDescription") == "Valid Study"
    assert meta.window_center is None
    assert meta.window_width is None


def test_mask_writer_without_direction_matrix(tmp_path: Path) -> None:
    """Verify save_mask_as_nifti and VolumetricMaskWriter handle direction=None or empty direction tuple."""
    mask_arr = np.zeros((4, 8, 8), dtype=np.uint8)
    out_path = tmp_path / "no_dir_mask.nii.gz"

    meta_no_dir = VolumetricMetadata(
        origin=(0.0, 0.0, 0.0),
        spacing=(1.0, 1.0, 1.0),
        dimensions=(8, 8, 4),
        direction=(),
    )
    res1 = save_mask_as_nifti(
        mask_array=mask_arr,
        reference_image=meta_no_dir,
        output_path=out_path,
    )
    assert res1.is_file()

    writer = VolumetricMaskWriter(default_output_dir=tmp_path)
    res2 = writer.write_mask(mask_arr, reference=meta_no_dir, filename="writer_empty_dir.nii.gz")
    assert res2.is_file()


def test_volumetric_metadata_resolve_slice_plane_variants() -> None:
    """Verify resolve_slice_plane resolves all anatomical orientation codes, direction cosines, and fallback."""
    assert VolumetricMetadata(spatial_orientation="RAS").resolve_slice_plane() == ("axial", 2)
    assert VolumetricMetadata(spatial_orientation="lpi").resolve_slice_plane() == ("axial", 2)
    assert VolumetricMetadata(spatial_orientation="RSA").resolve_slice_plane() == ("coronal", 1)
    assert VolumetricMetadata(spatial_orientation="RSP").resolve_slice_plane() == ("coronal", 1)
    assert VolumetricMetadata(spatial_orientation="ASR").resolve_slice_plane() == ("sagittal", 0)
    assert VolumetricMetadata(spatial_orientation="ASL").resolve_slice_plane() == ("sagittal", 0)

    # Direction matrix dominant-axis resolution (including tie-breaking picking lowest axis index)
    assert VolumetricMetadata(
        spatial_orientation="",
        direction=(0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0),
    ).resolve_slice_plane() == ("sagittal", 0)
    assert VolumetricMetadata(
        spatial_orientation="",
        direction=(1.0, 0.0, 0.0, 0.0, 0.0, -0.9, 0.0, 0.5, 0.0),
    ).resolve_slice_plane() == ("coronal", 1)
    assert VolumetricMetadata(
        spatial_orientation="",
        direction=(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, -1.0),
    ).resolve_slice_plane() == ("axial", 2)

    # Fallback when neither orientation code nor 9-element direction matrix is available
    assert VolumetricMetadata(spatial_orientation="", direction=()).resolve_slice_plane() == ("axial", 2)


def test_safe_parse_float_bytes_and_extract_extra_tags(tmp_path: Path) -> None:
    """Verify safe_parse_float handles byte payloads and extract_pydicom_metadata preserves MultiValue PixelSpacing."""
    assert safe_parse_float(b"  42.5  ") == 42.5
    assert safe_parse_float(b"10.0\\20.0") == 10.0
    assert safe_parse_float(b"none", -1.0) == -1.0
    assert safe_parse_float(b"", -1.0) == -1.0
    assert safe_parse_float(b"\xff\xfe", -1.0) == -1.0

    slice_path = _create_synthetic_dicom_slice(
        tmp_path / "slice_pixel_spacing.dcm",
        patient_id="P_SP",
        study_uid="1.2.3.9",
        series_uid="1.2.3.10",
        spacing=(0.75, 0.75, 1.0),
    )
    meta = extract_pydicom_metadata(slice_path)
    assert "PixelSpacing" in meta.extra_tags
    assert "0.75" in meta.extra_tags["PixelSpacing"]


def test_io_workspace_and_output_dir_validation() -> None:
    """Verify VolumeIngester and VolumetricMaskWriter reject invalid workspace/output_dir types and blank paths."""
    with pytest.raises(TypeError, match="workspace must be a string or Path"):
        VolumeIngester(workspace=123)  # type: ignore[arg-type]

    with pytest.raises(TypeError, match="default_output_dir must be a string or Path"):
        VolumetricMaskWriter(default_output_dir=123)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="default_output_dir cannot be an empty path"):
        VolumetricMaskWriter(default_output_dir="   ")


def test_azure_client_download_blob_to_file_atomic_on_error(tmp_path: Path) -> None:
    """Verify failed downloads preserve existing files, avoid partial files, and skip empty dirs."""
    client, mock_bsc = _make_connected_client()
    mock_cc = MagicMock()
    mock_bc = MagicMock()
    mock_bsc.get_container_client.return_value = mock_cc
    mock_cc.get_blob_client.return_value = mock_bc

    # 1. Error in download_blob() leaves existing file intact and creates no temp files
    existing_file = tmp_path / "existing.nii.gz"
    existing_file.write_bytes(b"VALID_ORIGINAL_DATA")
    mock_bc.download_blob.side_effect = AzureError("Connection reset")

    with pytest.raises(AzureError):
        client.download_blob_to_file("med-container", "existing.nii.gz", existing_file)

    assert existing_file.read_bytes() == b"VALID_ORIGINAL_DATA"
    assert list(tmp_path.glob("*.part")) == []

    # 2. Error in download_blob() does not create empty nested directories
    missing_nested = tmp_path / "new_dir" / "sub_dir" / "vol.nii.gz"
    with pytest.raises(AzureError):
        client.download_blob_to_file("med-container", "vol.nii.gz", missing_nested)

    assert not missing_nested.exists()
    assert not (tmp_path / "new_dir").exists()

    # 3. Error mid-stream in readinto() removes temp file and preserves existing destination
    def _partial_readinto(f: io.BufferedWriter) -> None:
        f.write(b"PARTIAL_CORRUPT_BYTES")
        raise AzureError("Stream interrupted")

    mock_downloader = MagicMock()
    mock_downloader.readinto.side_effect = _partial_readinto
    mock_bc.download_blob.side_effect = None
    mock_bc.download_blob.return_value = mock_downloader

    with pytest.raises(AzureError, match="Stream interrupted"):
        client.download_blob_to_file("med-container", "existing.nii.gz", existing_file)

    assert existing_file.read_bytes() == b"VALID_ORIGINAL_DATA"
    assert list(tmp_path.glob("*.part")) == []


def test_azure_client_download_series_prefix_skips_directory_markers(tmp_path: Path) -> None:
    """Verify download_series_prefix ignores virtual directory marker blobs ending with '/'."""
    client, mock_bsc = _make_connected_client()
    mock_cc = MagicMock()
    mock_bsc.get_container_client.return_value = mock_cc

    dir_marker = MagicMock()
    dir_marker.name = "series_01/"
    subdir_marker = MagicMock()
    subdir_marker.name = "series_01/sub/"
    slice_blob = MagicMock()
    slice_blob.name = "series_01/slice_001.dcm"

    # Only directory markers -> returns empty list without downloading
    mock_cc.list_blobs.return_value = [dir_marker, subdir_marker]
    dest_dir = tmp_path / "series_markers"
    assert client.download_series_prefix("med-container", "series_01/", dest_dir) == []
    mock_cc.get_blob_client.assert_not_called()

    # Mixed markers and real slice -> downloads only the real slice
    mock_cc.list_blobs.return_value = [dir_marker, slice_blob, subdir_marker]
    mock_bc = MagicMock()
    mock_dl = MagicMock()
    mock_dl.readinto.side_effect = lambda f: f.write(b"DICOM_BYTES")
    mock_bc.download_blob.return_value = mock_dl
    mock_cc.get_blob_client.return_value = mock_bc

    downloaded = client.download_series_prefix("med-container", "series_01/", dest_dir)
    assert downloaded == [(dest_dir / "slice_001.dcm").resolve()]
    assert (dest_dir / "slice_001.dcm").read_bytes() == b"DICOM_BYTES"
    mock_cc.get_blob_client.assert_called_once_with("series_01/slice_001.dcm")


def test_azure_client_download_series_prefix_rejects_collisions_and_unsafe_names(tmp_path: Path) -> None:
    """Verify download_series_prefix rejects duplicate basenames and unsafe blob filenames before downloading."""
    client, mock_bsc = _make_connected_client()
    mock_cc = MagicMock()
    mock_bsc.get_container_client.return_value = mock_cc
    dest_dir = tmp_path / "series_invalid"

    # 1. Duplicate destination filename across virtual subdirectories
    b1 = MagicMock()
    b1.name = "series_01/sub_a/001.dcm"
    b2 = MagicMock()
    b2.name = "series_01/sub_b/001.dcm"
    mock_cc.list_blobs.return_value = [b1, b2]

    with pytest.raises(ValueError, match="Duplicate destination filename '001.dcm'"):
        client.download_series_prefix("med-container", "series_01/", dest_dir)
    mock_cc.get_blob_client.assert_not_called()

    # 2. Unsafe leaf filenames ('.', '..', backslash traversal)
    for bad_name in ("series_01/.", "series_01/..", "series_01/..\\evil.dcm"):
        bad_blob = MagicMock()
        bad_blob.name = bad_name
        mock_cc.list_blobs.return_value = [bad_blob]
        with pytest.raises(ValueError, match="Unsafe or invalid blob filename"):
            client.download_series_prefix("med-container", "series_01/", dest_dir)
        mock_cc.get_blob_client.assert_not_called()


def test_azure_client_download_blob_closes_fd_when_fdopen_fails(tmp_path: Path) -> None:
    """Verify _download_blob_to_path closes the raw fd and deletes temp file if os.fdopen fails."""
    import os

    client, mock_bsc = _make_connected_client()
    mock_cc = MagicMock()
    mock_bc = MagicMock()
    mock_downloader = MagicMock()
    mock_bsc.get_container_client.return_value = mock_cc
    mock_cc.get_blob_client.return_value = mock_bc
    mock_bc.download_blob.return_value = mock_downloader

    existing_file = tmp_path / "existing.nii.gz"
    existing_file.write_bytes(b"ORIGINAL_CONTENT")

    captured_fds: List[int] = []
    closed_fds: List[int] = []
    real_close = os.close

    def _failing_fdopen(fd: int, *args: Any, **kwargs: Any) -> Any:
        captured_fds.append(fd)
        raise OSError("Simulated fdopen failure")

    def _spy_close(fd: int) -> None:
        closed_fds.append(fd)
        real_close(fd)

    with patch("medical_segmentation.io.azure_client.os.fdopen", side_effect=_failing_fdopen), \
         patch("medical_segmentation.io.azure_client.os.close", side_effect=_spy_close):
        with pytest.raises(OSError, match="Simulated fdopen failure"):
            client.download_blob_to_file("med-container", "existing.nii.gz", existing_file)

    assert len(captured_fds) == 1
    assert captured_fds[0] in closed_fds
    assert existing_file.read_bytes() == b"ORIGINAL_CONTENT"
    assert list(tmp_path.glob("*.part")) == []
    mock_downloader.readinto.assert_not_called()


def test_azure_client_download_series_prefix_rejects_symlink_escape(tmp_path: Path) -> None:
    """Verify download_series_prefix rejects blobs whose destination symlink escapes dest_dir."""
    client, mock_bsc = _make_connected_client()
    mock_cc = MagicMock()
    mock_bsc.get_container_client.return_value = mock_cc

    outside_dir = tmp_path / "outside"
    outside_dir.mkdir()
    victim_file = outside_dir / "victim.dcm"
    victim_file.write_bytes(b"UNTOUCHED")

    dest_dir = tmp_path / "series_symlink"
    dest_dir.mkdir()
    escaped_link = dest_dir / "slice_001.dcm"
    escaped_link.symlink_to(victim_file)

    escape_blob = MagicMock()
    escape_blob.name = "series_01/slice_001.dcm"
    mock_cc.list_blobs.return_value = [escape_blob]

    with pytest.raises(ValueError, match="escapes target directory"):
        client.download_series_prefix("med-container", "series_01/", dest_dir)

    mock_cc.get_blob_client.assert_not_called()
    assert victim_file.read_bytes() == b"UNTOUCHED"


def test_azure_client_download_series_prefix_cleans_temp_files_on_failure(tmp_path: Path) -> None:
    """Verify mid-stream errors during concurrent series download leave no partial slice or temp files."""
    client, mock_bsc = _make_connected_client(max_concurrency=2)
    mock_cc = MagicMock()
    mock_bsc.get_container_client.return_value = mock_cc

    b_ok = MagicMock()
    b_ok.name = "series_01/slice_001.dcm"
    b_fail = MagicMock()
    b_fail.name = "series_01/slice_002.dcm"
    mock_cc.list_blobs.return_value = [b_ok, b_fail]

    def _get_blob_client(name: str) -> MagicMock:
        bc = MagicMock()
        dl = MagicMock()
        if name.endswith("slice_002.dcm"):
            def _fail_readinto(f: io.BufferedWriter) -> None:
                f.write(b"PARTIAL")
                raise AzureError("Stream aborted")
            dl.readinto.side_effect = _fail_readinto
        else:
            dl.readinto.side_effect = lambda f: f.write(b"COMPLETE_SLICE")
        bc.download_blob.return_value = dl
        return bc

    mock_cc.get_blob_client.side_effect = _get_blob_client

    dest_dir = tmp_path / "series_partial_failure"
    with pytest.raises(AzureError, match="Stream aborted"):
        client.download_series_prefix("med-container", "series_01/", dest_dir)

    assert not (dest_dir / "slice_002.dcm").exists()
    assert list(dest_dir.glob("*.part")) == []


def test_volume_ingester_rejects_unsafe_remote_paths_and_invalid_default_container(tmp_path: Path) -> None:
    """Verify VolumeIngester validates default_container at init and blocks unsafe blob/prefix paths."""
    # 1. Invalid default_container rejected eagerly during initialization
    with pytest.raises(ValueError, match="Invalid Azure Blob container name"):
        VolumeIngester(workspace=tmp_path / "ws_bad", default_container="INVALID_CONTAINER")
    with pytest.raises(TypeError, match="Container name must be a string"):
        VolumeIngester(workspace=tmp_path / "ws_type", default_container=123)  # type: ignore[arg-type]

    mock_azure = MagicMock(spec=AzureBlobClient)
    workspace = tmp_path / "workspace"
    ingester = VolumeIngester(
        azure_client=mock_azure,
        workspace=workspace,
        default_container="valid-container",
    )

    # 2. Unsafe blob_path values rejected before download
    unsafe_blobs = [
        "..",
        "inputs/..",
        "inputs/../vol.nii.gz",
        ".",
        "inputs/.",
        "/",
        "inputs/",
        "inputs\\vol.nii.gz",
        "inputs/vol\x00.nii.gz",
    ]
    for bad_blob in unsafe_blobs:
        with pytest.raises(ValueError):
            ingester.ingest(blob_path=bad_blob)
    mock_azure.download_blob_to_file.assert_not_called()

    # 3. Unsafe series_prefix values rejected before download
    unsafe_prefixes = [
        "..",
        "dicom/..",
        "dicom/../series/",
        ".",
        "dicom/./",
        "/",
        "///",
        "dicom\\series",
        "dicom/s\x001",
    ]
    for bad_prefix in unsafe_prefixes:
        with pytest.raises(ValueError):
            ingester.ingest(series_prefix=bad_prefix)
    mock_azure.download_series_prefix.assert_not_called()

    # 4. Valid series_prefix with trailing slash resolves cleanly inside raw_series_dir
    dest_series = (workspace / "raw_series" / "series_01").resolve()
    res_dir, is_dir = ingester.ingest(series_prefix="dicom/series_01/")
    assert is_dir is True
    assert res_dir == dest_series
    mock_azure.download_series_prefix.assert_called_once_with(
        container_name="valid-container",
        prefix="dicom/series_01/",
        destination_dir=dest_series,
    )


def test_volume_ingester_rejects_symlink_escape(tmp_path: Path) -> None:
    """Verify VolumeIngester rejects staged blob or series targets that symlink outside staging dirs."""
    mock_azure = MagicMock(spec=AzureBlobClient)
    workspace = tmp_path / "workspace"
    outside_dir = tmp_path / "outside"
    outside_dir.mkdir()
    outside_file = outside_dir / "victim.nii.gz"
    outside_file.write_bytes(b"UNTOUCHED")
    outside_series = outside_dir / "victim_series"
    outside_series.mkdir()

    ingester = VolumeIngester(azure_client=mock_azure, workspace=workspace)
    ingester.raw_volumes_dir.mkdir(parents=True, exist_ok=True)
    ingester.raw_series_dir.mkdir(parents=True, exist_ok=True)

    (ingester.raw_volumes_dir / "escaped.nii.gz").symlink_to(outside_file)
    (ingester.raw_series_dir / "escaped_series").symlink_to(outside_series)

    with pytest.raises(ValueError, match="escapes staging directory"):
        ingester.ingest(blob_path="inputs/escaped.nii.gz")
    with pytest.raises(ValueError, match="escapes staging directory"):
        ingester.ingest(series_prefix="dicom/escaped_series/")

    mock_azure.download_blob_to_file.assert_not_called()
    mock_azure.download_series_prefix.assert_not_called()


def test_azure_client_plan_series_downloads_and_path_validation(tmp_path: Path) -> None:
    """Verify _plan_series_downloads filters markers/non-strings and AzureBlobClient rejects whitespace-only paths."""
    from medical_segmentation.io.azure_client import _plan_series_downloads

    dest_dir = tmp_path.resolve()
    non_str_blob = MagicMock()
    non_str_blob.name = 123
    empty_blob = MagicMock()
    empty_blob.name = ""
    marker_blob = MagicMock()
    marker_blob.name = "series_01/sub/"
    valid_blob = MagicMock()
    valid_blob.name = "series_01/slice_001.dcm"

    planned = _plan_series_downloads(
        [non_str_blob, empty_blob, marker_blob, valid_blob],
        dest_dir=dest_dir,
        prefix="series_01/",
    )
    assert planned == [("series_01/slice_001.dcm", dest_dir / "slice_001.dcm")]

    client, _ = _make_connected_client()
    with pytest.raises(ValueError, match="destination_path cannot be empty"):
        client.download_blob_to_file("valid-container", "vol.nii.gz", "   ")
    with pytest.raises(ValueError, match="destination_dir cannot be empty"):
        client.download_series_prefix("valid-container", "series/", Path("   "))
    with pytest.raises(ValueError, match="source_path cannot be empty"):
        client.upload_file_to_blob("valid-container", "blob.txt", "   ")


def test_mask_writer_filename_containment_and_path_type_validation(tmp_path: Path) -> None:
    """Verify VolumetricMaskWriter blocks path traversal, symlink escapes, null bytes, and invalid path types."""
    out_dir = tmp_path / "masks"
    outside_dir = tmp_path / "outside"
    outside_dir.mkdir()
    writer = VolumetricMaskWriter(default_output_dir=out_dir)

    ref_img = sitk.GetImageFromArray(np.zeros((2, 4, 4), dtype=np.float32))
    mask_arr = np.zeros((2, 4, 4), dtype=np.uint8)

    with pytest.raises(TypeError, match="default_output_dir must be a string or Path"):
        VolumetricMaskWriter(default_output_dir=123)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="default_output_dir cannot contain null bytes"):
        VolumetricMaskWriter(default_output_dir=str(out_dir / "bad\x00dir"))

    with pytest.raises(TypeError, match="output_path must be a string or Path"):
        writer.write_mask(mask_arr, reference=ref_img, output_path=123)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="output_path cannot contain null bytes"):
        writer.write_mask(mask_arr, reference=ref_img, output_path=str(out_dir / "bad\x00.nii.gz"))

    with pytest.raises(TypeError, match="filename must be a string"):
        writer.write_mask(mask_arr, reference=ref_img, filename=123)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="filename cannot contain null bytes"):
        writer.write_mask(mask_arr, reference=ref_img, filename="bad\x00.nii.gz")

    for bad_name in (
        "../escape.nii.gz",
        "sub/mask.nii.gz",
        "sub\\mask.nii.gz",
        str(outside_dir / "abs.nii.gz"),
        ".",
        "..",
    ):
        with pytest.raises(ValueError, match="Unsafe or invalid mask filename"):
            writer.write_mask(mask_arr, reference=ref_img, filename=bad_name)

    # Symlink escape inside default_output_dir
    escaped_link = out_dir / "link_escape.nii.gz"
    escaped_link.symlink_to(outside_dir / "real.nii.gz")
    with pytest.raises(ValueError, match="escapes output directory"):
        writer.write_mask(mask_arr, reference=ref_img, filename="link_escape.nii.gz")

    # When default_output_dir is None, null bytes in filename are still rejected
    writer_no_dir = VolumetricMaskWriter(default_output_dir=None)
    with pytest.raises(ValueError, match="filename cannot contain null bytes"):
        writer_no_dir.write_mask(mask_arr, reference=ref_img, filename="bad\x00.nii.gz")


def test_save_mask_as_nifti_dtype_label_and_reference_geometry_validation(tmp_path: Path) -> None:
    """Verify save_mask_as_nifti validates mask dtypes, label bounds, and metadata geometry."""
    from medical_segmentation.io.mask_writer import _select_mask_dtype

    ref_img = sitk.GetImageFromArray(np.zeros((2, 4, 4), dtype=np.float32))
    out_file = tmp_path / "validated.nii.gz"

    # Boolean masks are valid and stored as uint8
    bool_mask = np.zeros((2, 4, 4), dtype=bool)
    bool_mask[0, 1, 2] = True
    saved_bool = save_mask_as_nifti(bool_mask, reference=ref_img, output_path=out_file)
    loaded_bool = sitk.GetArrayFromImage(sitk.ReadImage(str(saved_bool)))
    assert loaded_bool.dtype == np.uint8
    assert loaded_bool[0, 1, 2] == 1

    # Empty integer mask defaults cleanly to uint8
    assert _select_mask_dtype(np.zeros((0, 0, 0), dtype=np.int32)) is np.uint8

    # Reject floating-point masks
    with pytest.raises(TypeError, match="integer or boolean dtype"):
        save_mask_as_nifti(
            np.zeros((2, 4, 4), dtype=np.float32),
            reference=ref_img,
            output_path=out_file,
        )

    # Reject negative labels
    neg_mask = np.zeros((2, 4, 4), dtype=np.int16)
    neg_mask[0, 0, 0] = -1
    with pytest.raises(ValueError, match="non-negative"):
        save_mask_as_nifti(neg_mask, reference=ref_img, output_path=out_file)

    # Reject labels exceeding uint16 max
    overflow_mask = np.zeros((2, 4, 4), dtype=np.int32)
    overflow_mask[0, 0, 0] = 70000
    with pytest.raises(ValueError, match="exceeds maximum supported uint16"):
        save_mask_as_nifti(overflow_mask, reference=ref_img, output_path=out_file)

    # Reject malformed output_path types and null bytes
    valid_mask = np.zeros((2, 4, 4), dtype=np.uint8)
    with pytest.raises(TypeError, match="output_path must be a string or Path"):
        save_mask_as_nifti(valid_mask, reference=ref_img, output_path=99)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="output_path cannot contain null bytes"):
        save_mask_as_nifti(valid_mask, reference=ref_img, output_path=str(tmp_path / "a\x00b.nii.gz"))

    # Reject malformed VolumetricMetadata geometry
    bad_dims_meta = VolumetricMetadata(dimensions=(4, 4), spacing=(1.0, 1.0, 1.0), origin=(0.0, 0.0, 0.0))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="reference dimensions must contain exactly 3 values"):
        save_mask_as_nifti(valid_mask, reference=bad_dims_meta, output_path=out_file)

    bool_dims_meta = VolumetricMetadata(dimensions=(4, 4, True), spacing=(1.0, 1.0, 1.0), origin=(0.0, 0.0, 0.0))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="reference dimensions must contain integer values"):
        save_mask_as_nifti(valid_mask, reference=bool_dims_meta, output_path=out_file)

    bad_spacing_len = VolumetricMetadata(dimensions=(4, 4, 2), spacing=(1.0, 1.0), origin=(0.0, 0.0, 0.0))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="reference spacing must contain exactly 3 values"):
        save_mask_as_nifti(valid_mask, reference=bad_spacing_len, output_path=out_file)

    bool_spacing = VolumetricMetadata(dimensions=(4, 4, 2), spacing=(1.0, True, 1.0), origin=(0.0, 0.0, 0.0))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="reference spacing must contain numeric values"):
        save_mask_as_nifti(valid_mask, reference=bool_spacing, output_path=out_file)

    nan_spacing = VolumetricMetadata(dimensions=(4, 4, 2), spacing=(1.0, float("nan"), 1.0), origin=(0.0, 0.0, 0.0))
    with pytest.raises(ValueError, match="reference spacing values must be finite"):
        save_mask_as_nifti(valid_mask, reference=nan_spacing, output_path=out_file)

    zero_spacing = VolumetricMetadata(dimensions=(4, 4, 2), spacing=(1.0, 0.0, 1.0), origin=(0.0, 0.0, 0.0))
    with pytest.raises(ValueError, match="reference spacing values must be strictly positive"):
        save_mask_as_nifti(valid_mask, reference=zero_spacing, output_path=out_file)

    inf_origin = VolumetricMetadata(dimensions=(4, 4, 2), spacing=(1.0, 1.0, 1.0), origin=(0.0, float("inf"), 0.0))
    with pytest.raises(ValueError, match="reference origin values must be finite"):
        save_mask_as_nifti(valid_mask, reference=inf_origin, output_path=out_file)


