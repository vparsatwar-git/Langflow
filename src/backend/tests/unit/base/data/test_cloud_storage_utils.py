import sys
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from lfx.base.data.cloud_storage_utils import (
    S3Config,
    create_s3_client,
    resolve_aws_s3_config,
    validate_aws_credentials,
)
from pydantic import SecretStr


def _credential(label: str) -> str:
    return f"{label}-credential"


def test_component_s3_settings_override_environment_settings(monkeypatch):
    component = SimpleNamespace(
        aws_access_key_id=SecretStr("input-access"),
        aws_secret_access_key=SecretStr(_credential("input")),
        bucket_name=" input-bucket ",
        aws_region=" input-region ",
    )
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", " environment-access ")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", f" {_credential('environment')} ")
    monkeypatch.setenv("AWS_DEFAULT_REGION", "environment-region")

    config = resolve_aws_s3_config(component)

    assert config.access_key_id == "input-access"
    assert config.secret_access_key == _credential("input")
    assert config.bucket_name == "input-bucket"
    assert config.region_name == "input-region"
    assert "input-access" not in repr(config)
    assert _credential("input") not in repr(config)


def test_s3_region_falls_back_to_environment(monkeypatch):
    component = SimpleNamespace(
        aws_access_key_id=" input-access ",
        aws_secret_access_key=f" {_credential('input')} ",
        bucket_name=" external-bucket ",
        aws_region="",
    )
    monkeypatch.delenv("AWS_DEFAULT_REGION", raising=False)
    monkeypatch.setenv("AWS_REGION", " environment-region ")

    config = resolve_aws_s3_config(component)

    assert config == S3Config(
        access_key_id="input-access",
        secret_access_key=_credential("input"),
        bucket_name="external-bucket",
        region_name="environment-region",
    )


def test_s3_region_prefers_aws_default_region(monkeypatch):
    component = SimpleNamespace(
        aws_access_key_id="input-access",
        aws_secret_access_key=_credential("input"),
        bucket_name="external-bucket",
        aws_region="",
    )
    monkeypatch.setenv("AWS_DEFAULT_REGION", "default-region")
    monkeypatch.setenv("AWS_REGION", "fallback-region")

    assert resolve_aws_s3_config(component).region_name == "default-region"


@pytest.mark.parametrize(
    ("component", "expected_message"),
    [
        (
            SimpleNamespace(
                aws_access_key_id="",
                aws_secret_access_key=_credential("input"),
                bucket_name="input-bucket",
            ),
            "AWS Access Key ID is required",
        ),
        (
            SimpleNamespace(aws_access_key_id="input-access", aws_secret_access_key="", bucket_name="input-bucket"),
            "AWS Secret Key is required",
        ),
        (
            SimpleNamespace(
                aws_access_key_id="input-access",
                aws_secret_access_key=_credential("input"),
                bucket_name="",
            ),
            "S3 Bucket Name is required",
        ),
    ],
)
def test_s3_settings_report_missing_values(
    monkeypatch,
    component,
    expected_message,
):
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "platform-access")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", _credential("platform"))

    with pytest.raises(ValueError, match=expected_message):
        resolve_aws_s3_config(component)


def test_validate_aws_credentials_accepts_explicit_credentials():
    component = SimpleNamespace(
        aws_access_key_id="input-access",
        aws_secret_access_key=_credential("input"),
        bucket_name="external-bucket",
    )

    result = validate_aws_credentials(component)

    assert result is None


def test_s3_settings_reject_platform_storage_bucket():
    component = SimpleNamespace(
        aws_access_key_id="input-access",
        aws_secret_access_key=_credential("input"),
        bucket_name="platform-bucket",
    )
    settings_service = SimpleNamespace(
        settings=SimpleNamespace(storage_type="s3", object_storage_bucket_name=" platform-bucket ")
    )

    with (
        patch("lfx.services.deps.get_settings_service", return_value=settings_service),
        pytest.raises(ValueError, match="Platform object storage is unavailable"),
    ):
        resolve_aws_s3_config(component)


@pytest.mark.parametrize(
    ("region_name", "expected_kwargs"),
    [
        (
            "eu-west-1",
            {
                "aws_access_key_id": "input-access",
                "aws_secret_access_key": _credential("input"),
                "region_name": "eu-west-1",
            },
        ),
        (
            None,
            {
                "aws_access_key_id": "input-access",
                "aws_secret_access_key": _credential("input"),
            },
        ),
    ],
)
def test_create_s3_client_uses_resolved_config(region_name, expected_kwargs):
    client = MagicMock()
    boto3_client = MagicMock(return_value=client)
    fake_boto3 = SimpleNamespace(client=boto3_client)
    config = S3Config(
        access_key_id="input-access",
        secret_access_key=_credential("input"),
        bucket_name="input-bucket",
        region_name=region_name,
    )

    with patch.dict(sys.modules, {"boto3": fake_boto3}):
        result = create_s3_client(SimpleNamespace(), config=config)

    assert result is client
    boto3_client.assert_called_once_with("s3", **expected_kwargs)


def test_create_s3_client_resolves_component_settings(monkeypatch):
    client = MagicMock()
    boto3_client = MagicMock(return_value=client)
    fake_boto3 = SimpleNamespace(client=boto3_client)
    component = SimpleNamespace(
        aws_access_key_id="input-access",
        aws_secret_access_key=_credential("input"),
        bucket_name="input-bucket",
    )
    monkeypatch.delenv("AWS_DEFAULT_REGION", raising=False)
    monkeypatch.delenv("AWS_REGION", raising=False)

    with patch.dict(sys.modules, {"boto3": fake_boto3}):
        result = create_s3_client(component)

    assert result is client
    boto3_client.assert_called_once_with(
        "s3",
        aws_access_key_id="input-access",
        aws_secret_access_key=_credential("input"),
    )


def test_create_s3_client_reports_missing_boto3():
    config = S3Config(
        access_key_id="input-access",
        secret_access_key=_credential("input"),
        bucket_name="input-bucket",
    )

    with (
        patch.dict(sys.modules, {"boto3": None}),
        pytest.raises(ImportError, match="boto3 is not installed"),
    ):
        create_s3_client(SimpleNamespace(), config=config)
