"""
Azure Blob Storage Client for Ingesting and Exporting 3D Volumetric Medical Images.
Provides resilient streaming downloads, batch series directory downloads, and chunked uploads.
"""

from __future__ import annotations

import io
import logging
import os
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple
from azure.core.exceptions import AzureError, ResourceNotFoundError
from azure.storage.blob import BlobServiceClient, ContentSettings

from medical_segmentation.config import AzureStorageSettings, validate_azure_container_name

logger = logging.getLogger(__name__)


def _validate_non_empty_str(value: Any, name: str) -> str:
    """Validate that value is a non-empty string and return its stripped form."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string.")
    return value.strip()


def _validate_non_empty_path(value: Any, name: str) -> Path:
    """Validate that a Path or string path is non-empty and return its resolved Path."""
    if not value or not str(value).strip():
        raise ValueError(f"{name} cannot be empty.")
    return Path(str(value).strip()).resolve()


def _plan_series_downloads(
    blobs: Iterable[Any],
    dest_dir: Path,
    prefix: str,
) -> List[Tuple[str, Path]]:
    """
    Validate listed Azure blobs under a series prefix and map them to safe,
    collision-free local destination paths strictly inside dest_dir.

    Skips virtual directory markers (empty or trailing-'/' names).
    Raises ValueError on unsafe filenames, symlink escapes, or duplicate basenames.
    """
    planned_downloads: List[Tuple[str, Path]] = []
    seen_destinations: Dict[str, str] = {}

    for blob_item in blobs:
        blob_name = getattr(blob_item, "name", "")
        if not isinstance(blob_name, str) or not blob_name or blob_name.endswith("/"):
            logger.debug("Skipping non-file or directory marker blob: %r", blob_name)
            continue

        filename = blob_name.rsplit("/", 1)[-1]
        if not filename or filename in (".", "..") or "\\" in filename:
            raise ValueError(
                f"Unsafe or invalid blob filename '{blob_name}' under prefix '{prefix}'."
            )

        dest_file = (dest_dir / filename).resolve()
        if dest_file.parent != dest_dir:
            raise ValueError(
                f"Resolved destination path for blob '{blob_name}' escapes target directory '{dest_dir}'."
            )

        if filename in seen_destinations:
            raise ValueError(
                f"Duplicate destination filename '{filename}' under prefix '{prefix}': "
                f"'{seen_destinations[filename]}' collides with '{blob_name}'."
            )

        seen_destinations[filename] = blob_name
        planned_downloads.append((blob_name, dest_file))

    return planned_downloads


class AzureBlobClient:
    """Production Azure Blob Storage manager with resilient error handling and stream I/O."""

    def __init__(self, settings: AzureStorageSettings):
        self.settings = settings
        self._client: Optional[BlobServiceClient] = None
        self._initialize_client()

    def _initialize_client(self) -> None:
        """Initialize the BlobServiceClient using connection string, account key, or fallback to mock mode."""
        if self.settings.connection_string:
            logger.info("Initializing Azure BlobServiceClient via connection string.")
            self._client = BlobServiceClient.from_connection_string(
                self.settings.connection_string,
                max_single_put_size=64 * 1024 * 1024,
                max_single_get_size=64 * 1024 * 1024,
            )
        elif self.settings.account_name and self.settings.account_key:
            account_url = f"https://{self.settings.account_name}.blob.core.windows.net"
            logger.info("Initializing Azure BlobServiceClient via account URL: %s", account_url)
            self._client = BlobServiceClient(
                account_url=account_url,
                credential=self.settings.account_key,
            )
        else:
            logger.warning(
                "No Azure Storage credentials provided. AzureBlobClient operating in offline/mock mode."
            )
            self._client = None

    @property
    def is_connected(self) -> bool:
        """Check whether a live Azure client is active."""
        return self._client is not None

    def _require_connected_container(self, valid_container: str) -> Any:
        """Ensure the client is connected and return the container client for valid_container."""
        if not self.is_connected or self._client is None:
            raise RuntimeError("Azure Blob Client is not connected to a live storage account.")
        return self._client.get_container_client(valid_container)

    def download_blob_to_stream(self, container_name: str, blob_name: str) -> io.BytesIO:
        """
        Download a single blob directly into an in-memory BytesIO stream without writing to disk.

        Args:
            container_name: Target Azure container.
            blob_name: Full blob name/path within the container.

        Returns:
            io.BytesIO containing the raw binary volume payload.
        """
        valid_container = validate_azure_container_name(container_name)
        clean_blob_name = _validate_non_empty_str(blob_name, "blob_name")
        container_client = self._require_connected_container(valid_container)

        logger.info("Streaming blob 'az://%s/%s' into memory...", valid_container, clean_blob_name)
        stream = io.BytesIO()
        try:
            blob_client = container_client.get_blob_client(clean_blob_name)
            download_stream = blob_client.download_blob(
                max_concurrency=self.settings.max_concurrency,
                timeout=self.settings.timeout_seconds,
            )
            download_stream.readinto(stream)
            stream.seek(0)
            logger.info(
                "Successfully streamed blob '%s' (%d bytes).", clean_blob_name, stream.getbuffer().nbytes
            )
            return stream
        except ResourceNotFoundError:
            logger.error("Blob '%s' not found in container '%s'.", clean_blob_name, valid_container)
            raise
        except AzureError as exc:
            logger.error("Azure Storage error while streaming blob '%s': %s", clean_blob_name, exc)
            raise

    def _download_blob_to_path(self, blob_client: Any, dest_path: Path) -> Path:
        """Stream a blob to dest_path atomically via a temporary file in the target directory."""
        blob_data = blob_client.download_blob(
            max_concurrency=self.settings.max_concurrency,
            timeout=self.settings.timeout_seconds,
        )
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_fd, tmp_name = tempfile.mkstemp(
            dir=dest_path.parent,
            prefix=".tmp_",
            suffix=".part",
        )
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(tmp_fd, "wb") as f:
                tmp_fd = -1
                blob_data.readinto(f)
            os.replace(tmp_path, dest_path)
            return dest_path
        except BaseException:
            if tmp_fd != -1:
                os.close(tmp_fd)
            tmp_path.unlink(missing_ok=True)
            raise

    def download_blob_to_file(
        self,
        container_name: str,
        blob_name: str,
        destination_path: Path | str,
    ) -> Path:
        """
        Download a blob directly to a specified local filesystem path atomically.

        Args:
            container_name: Target container.
            blob_name: Source blob path.
            destination_path: Local destination path (Path or str).
        """
        valid_container = validate_azure_container_name(container_name)
        clean_blob_name = _validate_non_empty_str(blob_name, "blob_name")
        dest_path = _validate_non_empty_path(destination_path, "destination_path")
        container_client = self._require_connected_container(valid_container)

        logger.info("Downloading 'az://%s/%s' -> '%s'...", valid_container, clean_blob_name, dest_path)

        try:
            blob_client = container_client.get_blob_client(clean_blob_name)
            self._download_blob_to_path(blob_client, dest_path)

            logger.info("Download complete: '%s' (%.2f MB)", dest_path, dest_path.stat().st_size / (1024 * 1024))
            return dest_path
        except AzureError as exc:
            logger.error("Failed downloading blob '%s': %s", clean_blob_name, exc)
            raise

    def download_series_prefix(
        self,
        container_name: str,
        prefix: str,
        destination_dir: Path | str,
    ) -> List[Path]:
        """
        Download an entire DICOM series folder/prefix (multiple .dcm slices) from Azure Blob Storage.

        Args:
            container_name: Target Azure container.
            prefix: Prefix directory in blob storage (e.g., 'studies/123/series_1/').
            destination_dir: Local staging directory to save slices into (Path or str).

        Returns:
            List of Path objects for downloaded DICOM slice files.
        """
        valid_container = validate_azure_container_name(container_name)
        clean_prefix = _validate_non_empty_str(prefix, "prefix")
        dest_dir = _validate_non_empty_path(destination_dir, "destination_dir")
        container_client = self._require_connected_container(valid_container)

        dest_dir.mkdir(parents=True, exist_ok=True)
        logger.info("Downloading DICOM series from prefix 'az://%s/%s' into '%s'...", valid_container, clean_prefix, dest_dir)

        try:
            blobs = list(container_client.list_blobs(name_starts_with=clean_prefix))

            if not blobs:
                logger.warning("No blobs found under prefix '%s' in container '%s'.", clean_prefix, valid_container)
                return []

            planned_downloads = _plan_series_downloads(blobs, dest_dir, clean_prefix)
            if not planned_downloads:
                logger.warning(
                    "No downloadable slice blobs found under prefix '%s' in container '%s'.",
                    clean_prefix,
                    valid_container,
                )
                return []

            logger.info(
                "Found %d slice blobs under prefix '%s'. Starting concurrent download.",
                len(planned_downloads),
                clean_prefix,
            )

            def _download_single_blob(item: Tuple[str, Path]) -> Path:
                b_name, target_file = item
                blob_client = container_client.get_blob_client(b_name)
                return self._download_blob_to_path(blob_client, target_file)

            with ThreadPoolExecutor(max_workers=self.settings.max_concurrency) as executor:
                downloaded_files = list(executor.map(_download_single_blob, planned_downloads))

            logger.info("Successfully downloaded %d DICOM slices to '%s'.", len(downloaded_files), dest_dir)
            return downloaded_files
        except AzureError as exc:
            logger.error("Failed downloading DICOM series prefix '%s': %s", clean_prefix, exc)
            raise

    def upload_file_to_blob(
        self,
        container_name: str,
        blob_name: str,
        source_path: Path | str,
        content_type: str = "application/octet-stream",
        overwrite: bool = True,
    ) -> str:
        """
        Upload a local 3D segmentation mask or metadata artifact to Azure Blob Storage.

        Args:
            container_name: Target container.
            blob_name: Destination blob name.
            source_path: Local file path to upload (Path or str).
            content_type: MIME content type (e.g. 'application/gzip' or 'application/octet-stream').
            overwrite: Whether to overwrite existing blob.

        Returns:
            The complete Azure Blob URI string.
        """
        valid_container = validate_azure_container_name(container_name)
        clean_blob_name = _validate_non_empty_str(blob_name, "blob_name")
        src_path = _validate_non_empty_path(source_path, "source_path")
        container_client = self._require_connected_container(valid_container)

        if not src_path.is_file():
            raise FileNotFoundError(f"Source file not found for upload: {src_path}")

        logger.info("Uploading '%s' -> 'az://%s/%s'...", src_path, valid_container, clean_blob_name)
        try:
            if not container_client.exists():
                logger.info("Container '%s' does not exist. Creating container...", valid_container)
                container_client.create_container()

            blob_client = container_client.get_blob_client(clean_blob_name)
            with open(src_path, "rb") as data:
                blob_client.upload_blob(
                    data=data,
                    length=src_path.stat().st_size,
                    overwrite=overwrite,
                    content_settings=ContentSettings(content_type=content_type),
                    max_concurrency=self.settings.max_concurrency,
                    timeout=self.settings.timeout_seconds,
                )

            blob_url = blob_client.url
            logger.info("Upload successful: %s", blob_url)
            return blob_url
        except AzureError as exc:
            logger.error("Failed uploading '%s' to Azure Blob Storage: %s", src_path, exc)
            raise

    def list_blobs(self, container_name: str, prefix: str = "") -> List[str]:
        """List all blob paths under an optional prefix."""
        valid_container = validate_azure_container_name(container_name)
        if not isinstance(prefix, str):
            raise TypeError(f"prefix must be a string, got {type(prefix).__name__}.")
        if not self.is_connected:
            return []
        try:
            container_client = self._require_connected_container(valid_container)
            return [b.name for b in container_client.list_blobs(name_starts_with=prefix)]
        except AzureError as exc:
            logger.error("Failed listing blobs in container '%s': %s", valid_container, exc)
            raise
