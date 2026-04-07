from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta
from io import BytesIO
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import pandas as pd
from google.cloud import storage

from agent_app.config import settings


ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class StorageObject:
    provider: str
    location: str
    bucket: str | None = None
    key: str | None = None


def is_gcs_uri(location: str | Path) -> bool:
    return str(location).startswith("gs://")


def resolve_data_uri(explicit_uri: str | None, default_local_path: Path) -> str:
    if explicit_uri:
        return explicit_uri
    return str(default_local_path)


def _gcs_client() -> storage.Client:
    if settings.gcp_project_id:
        return storage.Client(project=settings.gcp_project_id)
    return storage.Client()


def parse_storage_object(location: str | Path) -> StorageObject:
    value = str(location)
    if value.startswith("gs://"):
        parsed = urlparse(value)
        bucket = parsed.netloc
        key = parsed.path.lstrip("/")
        if not bucket or not key:
            raise ValueError(f"URI GCS invalida: {value}")
        return StorageObject(provider="gcs", location=value, bucket=bucket, key=key)
    return StorageObject(provider="local", location=str(Path(value)))


def read_bytes(location: str | Path) -> bytes:
    storage_object = parse_storage_object(location)
    if storage_object.provider == "gcs":
        client = _gcs_client()
        blob = client.bucket(storage_object.bucket).blob(storage_object.key)
        return blob.download_as_bytes()
    return Path(storage_object.location).read_bytes()


def read_text(location: str | Path, encoding: str = "utf-8") -> str:
    return read_bytes(location).decode(encoding)


def read_pickle(location: str | Path) -> Any:
    import pickle

    return pickle.loads(read_bytes(location))


def read_csv(location: str | Path) -> pd.DataFrame:
    if is_gcs_uri(location):
        return pd.read_csv(BytesIO(read_bytes(location)))
    return pd.read_csv(location)


def write_bytes(location: str | Path, payload: bytes, content_type: str = "application/octet-stream") -> StorageObject:
    storage_object = parse_storage_object(location)
    if storage_object.provider == "gcs":
        client = _gcs_client()
        blob = client.bucket(storage_object.bucket).blob(storage_object.key)
        blob.upload_from_string(payload, content_type=content_type)
        return storage_object

    path = Path(storage_object.location)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)
    return storage_object


def write_dataframe_csv(location: str | Path, dataframe: pd.DataFrame) -> StorageObject:
    csv_bytes = dataframe.to_csv(index=False).encode("utf-8")
    return write_bytes(location, csv_bytes, content_type="text/csv")


def build_export_uri(token: str, file_format: str = "csv") -> str:
    prefix = settings.exports_prefix.strip("/").replace("\\", "/")
    filename = f"{token}.{file_format}"

    if settings.export_storage_mode.lower() == "gcs":
        if not settings.gcs_bucket:
            raise ValueError("GCS_BUCKET es obligatorio cuando EXPORT_STORAGE_MODE=gcs.")
        key = f"{prefix}/{filename}" if prefix else filename
        return f"gs://{settings.gcs_bucket}/{key}"

    return str(settings.export_path / filename)


def generate_signed_url(location: str, content_type: str = "text/csv") -> str | None:
    storage_object = parse_storage_object(location)
    if storage_object.provider != "gcs":
        return None

    client = _gcs_client()
    blob = client.bucket(storage_object.bucket).blob(storage_object.key)
    return blob.generate_signed_url(
        version="v4",
        expiration=timedelta(minutes=settings.export_signed_url_minutes),
        method="GET",
        response_type=content_type,
    )
