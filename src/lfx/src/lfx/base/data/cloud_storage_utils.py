"""Shared utilities for cloud storage operations (AWS S3 and Google Drive).

This module provides common functionality used by both read and write file components
to avoid code duplication.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Any

from lfx.utils.secrets import secret_value_to_str


@dataclass(frozen=True, slots=True)
class S3Config:
    """Resolved AWS S3 settings without exposing credentials in representations."""

    access_key_id: str = field(repr=False)
    secret_access_key: str = field(repr=False)
    bucket_name: str
    region_name: str | None = None


def _non_empty_text(value: Any) -> str | None:
    value = secret_value_to_str(value, strip=True)
    return value or None


def _platform_s3_bucket_name() -> str | None:
    """Return the platform storage bucket when the S3 backend is active."""
    from lfx.services.deps import get_settings_service

    settings_service = get_settings_service()
    if settings_service is None:
        return None

    settings = settings_service.settings
    if _non_empty_text(getattr(settings, "storage_type", None)) != "s3":
        return None
    return _non_empty_text(getattr(settings, "object_storage_bucket_name", None))


def resolve_aws_s3_config(component: Any) -> S3Config:
    """Resolve external AWS S3 settings without exposing platform storage."""
    access_key_id = _non_empty_text(getattr(component, "aws_access_key_id", None))
    secret_access_key = _non_empty_text(getattr(component, "aws_secret_access_key", None))
    bucket_name = _non_empty_text(getattr(component, "bucket_name", None))
    region_name = (
        _non_empty_text(getattr(component, "aws_region", None))
        or _non_empty_text(os.getenv("AWS_DEFAULT_REGION"))
        or _non_empty_text(os.getenv("AWS_REGION"))
    )

    if not access_key_id:
        msg = "AWS Access Key ID is required for S3 storage. Provide it as a component input."
        raise ValueError(msg)
    if not secret_access_key:
        msg = "AWS Secret Key is required for S3 storage. Provide it as a component input."
        raise ValueError(msg)
    if not bucket_name:
        msg = "S3 Bucket Name is required for S3 storage. Provide it as a component input."
        raise ValueError(msg)
    if bucket_name == _platform_s3_bucket_name():
        msg = "Platform object storage is unavailable to components. Provide an external S3 bucket."
        raise ValueError(msg)

    return S3Config(
        access_key_id=access_key_id,
        secret_access_key=secret_access_key,
        bucket_name=bucket_name,
        region_name=region_name,
    )


def validate_aws_credentials(component: Any) -> None:
    """Validate that required AWS S3 credentials are present.

    Args:
        component: Component instance with AWS credential attributes

    Raises:
        ValueError: If any required credential is missing
    """
    resolve_aws_s3_config(component)


def create_s3_client(component: Any, *, config: S3Config | None = None) -> Any:
    """Create and return a configured boto3 S3 client.

    Args:
        component: Component instance with AWS credential attributes
        config: Previously resolved AWS S3 settings

    Returns:
        boto3 S3 client instance

    Raises:
        ImportError: If boto3 is not installed
    """
    try:
        import boto3
    except ImportError as e:
        msg = "boto3 is not installed. Please install it using `uv pip install boto3`."
        raise ImportError(msg) from e

    resolved = config or resolve_aws_s3_config(component)
    client_config = {
        "aws_access_key_id": resolved.access_key_id,
        "aws_secret_access_key": resolved.secret_access_key,
    }

    if resolved.region_name:
        client_config["region_name"] = resolved.region_name

    return boto3.client("s3", **client_config)


def parse_google_service_account_key(service_account_key: Any) -> dict:
    """Parse Google service account JSON key with multiple fallback strategies.

    This function handles various common formatting issues when users paste
    service account keys, including:
    - Control characters
    - Extra whitespace
    - Double-encoded JSON strings
    - Escaped newlines in private_key field

    Args:
        service_account_key: Service account JSON key as string

    Returns:
        dict: Parsed service account credentials

    Raises:
        ValueError: If all parsing strategies fail
    """
    service_account_key = secret_value_to_str(service_account_key) or ""

    credentials_dict = None
    parse_errors = []

    # Strategy 1: Parse as-is with strict=False to allow control characters
    try:
        credentials_dict = json.loads(service_account_key, strict=False)
    except json.JSONDecodeError as e:
        parse_errors.append(f"Standard parse: {e!s}")

    # Strategy 2: Strip whitespace and try again
    if credentials_dict is None:
        try:
            cleaned_key = service_account_key.strip()
            credentials_dict = json.loads(cleaned_key, strict=False)
        except json.JSONDecodeError as e:
            parse_errors.append(f"Stripped parse: {e!s}")

    # Strategy 3: Check if it's double-encoded (JSON string of a JSON string)
    if credentials_dict is None:
        try:
            decoded_once = json.loads(service_account_key, strict=False)
            credentials_dict = json.loads(decoded_once, strict=False) if isinstance(decoded_once, str) else decoded_once
        except json.JSONDecodeError as e:
            parse_errors.append(f"Double-encoded parse: {e!s}")

    # Strategy 4: Try to fix common issues with newlines in the private_key field
    if credentials_dict is None:
        try:
            # Replace literal \n with actual newlines which is common in pasted JSON
            fixed_key = service_account_key.replace("\\n", "\n")
            credentials_dict = json.loads(fixed_key, strict=False)
        except json.JSONDecodeError as e:
            parse_errors.append(f"Newline-fixed parse: {e!s}")

    if credentials_dict is None:
        error_details = "; ".join(parse_errors)
        msg = (
            f"Unable to parse service account key JSON. Tried multiple strategies: {error_details}. "
            "Please ensure you've copied the entire JSON content from your service account key file. "
            "The JSON should start with '{' and contain fields like 'type', 'project_id', 'private_key', etc."
        )
        raise ValueError(msg)

    return credentials_dict


def create_google_drive_service(service_account_key: str, scopes: list[str], *, return_credentials: bool = False):
    """Create and return a configured Google Drive API service.

    Args:
        service_account_key: Service account JSON key as string
        scopes: List of Google API scopes to request
        return_credentials: If True, return both service and credentials as tuple

    Returns:
        Google Drive API service instance, or tuple of (service, credentials) if return_credentials=True

    Raises:
        ImportError: If Google API client libraries are not installed
        ValueError: If credentials cannot be parsed
    """
    try:
        from google.oauth2 import service_account
        from googleapiclient.discovery import build
    except ImportError as e:
        msg = "Google API client libraries are not installed. Please install them."
        raise ImportError(msg) from e

    credentials_dict = parse_google_service_account_key(service_account_key)

    credentials = service_account.Credentials.from_service_account_info(credentials_dict, scopes=scopes)
    service = build("drive", "v3", credentials=credentials)

    if return_credentials:
        return service, credentials
    return service
