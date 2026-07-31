"""Tests for distinguishing platform storage keys from downloaded files."""

from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pandas as pd
import pytest
from lfx.base.data.base_file import BaseFileComponent
from lfx.components.files_and_knowledge.file import FileComponent
from lfx.schema.data import Data

from tests.base import ComponentTestBaseWithoutClient


def _s3_settings_service() -> MagicMock:
    settings_service = MagicMock()
    settings_service.settings.storage_type = "s3"
    return settings_service


def _image_file(image_path: Path, *, delete_after_processing: bool) -> BaseFileComponent.BaseFile:
    return BaseFileComponent.BaseFile(
        data=Data(data={"file_path": str(image_path)}),
        path=image_path,
        delete_after_processing=delete_after_processing,
    )


def _external_file(
    component: FileComponent,
    temp_path: Path,
    source_path: str,
) -> BaseFileComponent.BaseFile:
    return BaseFileComponent.BaseFile(
        data=Data(
            data={
                component.SERVER_FILE_PATH_FIELDNAME: str(temp_path),
                component._SOURCE_FILE_PATH_FIELDNAME: source_path,
            }
        ),
        path=temp_path,
        delete_after_processing=True,
    )


class TestFileComponentStorageOrigin(ComponentTestBaseWithoutClient):
    """Test storage-origin handling through the required component test base."""

    @pytest.fixture
    def component_class(self):
        """Return the component class under test."""
        return FileComponent

    @pytest.fixture
    def default_kwargs(self, tmp_path):
        """Provide a readable local file for the base execution test."""
        file_path = tmp_path / "default.txt"
        file_path.write_text("default content", encoding="utf-8")
        return {
            "advanced_mode": False,
            "path": str(file_path),
            "silent_errors": False,
            "storage_location": [{"name": "Local"}],
        }

    @pytest.fixture
    def file_names_mapping(self):
        """Return no legacy mappings for this current component test."""
        return []

    @pytest.mark.parametrize("storage_location", ["AWS", "Google Drive"])
    def test_external_temp_file_bypasses_platform_storage_for_docling(
        self,
        component_class,
        storage_location,
        tmp_path,
    ):
        """Keep external cloud downloads on Docling's direct local path."""
        external_file = tmp_path / "external.pdf"
        external_file.write_bytes(b"external")
        component = component_class()
        component.storage_location = [{"name": storage_location}]

        with (
            patch(
                "lfx.components.files_and_knowledge.file.get_settings_service",
                return_value=_s3_settings_service(),
            ),
            patch.object(component, "_get_local_file_for_docling", new=AsyncMock()) as platform_download,
            patch.object(component, "_process_docling_subprocess_impl", return_value=None) as process_docling,
        ):
            result = component._process_docling_in_subprocess(str(external_file))

        assert result is None
        platform_download.assert_not_awaited()
        process_docling.assert_called_once_with(str(external_file), str(external_file))

    @pytest.mark.parametrize("storage_location", ["Local", "", "Unexpected"])
    def test_existing_platform_path_still_uses_platform_storage_for_docling(
        self,
        component_class,
        storage_location,
        tmp_path,
    ):
        """Do not let filesystem existence or invalid selection bypass platform S3."""
        platform_path = tmp_path / "platform.pdf"
        platform_path.write_bytes(b"untrusted-host-file")
        downloaded_path = tmp_path / "downloaded.pdf"
        component = component_class()
        component.storage_location = [{"name": storage_location}]
        component.file_path_str = None

        with (
            patch(
                "lfx.components.files_and_knowledge.file.get_settings_service",
                return_value=_s3_settings_service(),
            ),
            patch.object(
                component,
                "_get_local_file_for_docling",
                new=AsyncMock(return_value=(str(downloaded_path), False)),
            ) as platform_download,
            patch.object(component, "_process_docling_subprocess_impl", return_value=None) as process_docling,
        ):
            result = component._process_docling_in_subprocess(str(platform_path))

        assert result is None
        platform_download.assert_awaited_once_with(str(platform_path))
        process_docling.assert_called_once_with(str(downloaded_path), str(platform_path))

    @pytest.mark.parametrize("storage_location", ["AWS", "Google Drive"])
    def test_external_image_reads_local_bytes_with_platform_s3(
        self,
        component_class,
        storage_location,
        tmp_path,
    ):
        """Validate downloaded cloud images without re-reading platform storage."""
        image_content = b"\x89PNG\r\n\x1a\n" + b"\x00" * 32
        image_path = tmp_path / "external.png"
        image_path.write_bytes(image_content)
        component = component_class()
        component.storage_location = [{"name": storage_location}]
        component.advanced_mode = True
        component.silent_errors = False

        with (
            patch(
                "lfx.components.files_and_knowledge.file.get_settings_service",
                return_value=_s3_settings_service(),
            ),
            patch(
                "lfx.components.files_and_knowledge.file.read_file_bytes",
                new=AsyncMock(return_value=b"platform"),
            ) as platform_read,
            patch(
                "lfx.components.files_and_knowledge.file.validate_image_content_type",
                return_value=(True, None),
            ) as validate_image,
            patch.object(
                component,
                "_process_docling_in_subprocess",
                return_value=Data(data={"doc": [{"text": "image"}]}),
            ),
        ):
            result = component.process_files([_image_file(image_path, delete_after_processing=True)])

        assert len(result) == 1
        platform_read.assert_not_awaited()
        validate_image.assert_called_once_with(str(image_path), content=image_content)

    def test_platform_image_still_reads_platform_storage(self, component_class):
        """Keep platform upload keys on the platform image read path."""
        image_content = b"\x89PNG\r\n\x1a\n" + b"\x00" * 32
        image_path = Path("flow-id/platform.png")
        component = component_class()
        component.storage_location = [{"name": "Local"}]
        component.file_path_str = None
        component.advanced_mode = True
        component.silent_errors = False

        with (
            patch(
                "lfx.components.files_and_knowledge.file.get_settings_service",
                return_value=_s3_settings_service(),
            ),
            patch(
                "lfx.components.files_and_knowledge.file.read_file_bytes",
                new=AsyncMock(return_value=image_content),
            ) as platform_read,
            patch(
                "lfx.components.files_and_knowledge.file.validate_image_content_type",
                return_value=(True, None),
            ) as validate_image,
            patch.object(
                component,
                "_process_docling_in_subprocess",
                return_value=Data(data={"doc": [{"text": "image"}]}),
            ),
        ):
            result = component.process_files([_image_file(image_path, delete_after_processing=False)])

        assert len(result) == 1
        platform_read.assert_awaited_once_with(str(image_path))
        validate_image.assert_called_once_with(str(image_path), content=image_content)

    @pytest.mark.parametrize("source_path", ["folder/report.pdf", "drive-file-id"])
    def test_rollup_restores_external_source_identity(self, component_class, source_path, tmp_path):
        """Replace temporary paths with the original connector identity."""
        temp_path = tmp_path / "downloaded.pdf"
        temp_path.write_bytes(b"content")
        component = component_class()
        base_file = _external_file(component, temp_path, source_path)
        parsed = Data(data={"file_path": str(temp_path), "text": "content"})

        result = component._rollup_with_source_paths([base_file], [parsed])

        assert result[0].path == temp_path
        assert result[0].data[0].data["file_path"] == source_path
        assert component._SOURCE_FILE_PATH_FIELDNAME not in result[0].data[0].data

    @pytest.mark.parametrize("source_path", ["folder/report.pdf", "drive-file-id"])
    def test_path_output_hides_and_cleans_external_temp_file(self, component_class, source_path, tmp_path):
        """Return connector identities and clean their downloaded temporary files."""
        temp_path = tmp_path / "downloaded.pdf"
        temp_path.write_bytes(b"content")
        component = component_class()
        base_file = _external_file(component, temp_path, source_path)

        with patch.object(component, "_validate_and_resolve_paths", return_value=[base_file]):
            result = component.load_files_path()

        assert result.text == source_path
        assert not temp_path.exists()

    @pytest.mark.parametrize(
        ("storage_location", "source_path"),
        [("AWS", "folder/report.xlsx"), ("Google Drive", "drive-file-id")],
    )
    def test_external_xlsx_uses_temp_content_and_returns_source_identity(
        self,
        component_class,
        storage_location,
        source_path,
        tmp_path,
    ):
        """Parse external XLSX content before cleanup without exposing its temp path."""
        temp_path = tmp_path / "downloaded.xlsx"
        pd.DataFrame([{"name": "Ada", "score": 9}]).to_excel(temp_path, index=False)
        component = component_class(
            advanced_mode=False,
            silent_errors=False,
            storage_location=[{"name": storage_location}],
        )
        base_file = _external_file(component, temp_path, source_path)

        with (
            patch(
                "lfx.components.files_and_knowledge.file.get_settings_service",
                return_value=_s3_settings_service(),
            ),
            patch.object(component, "_validate_and_resolve_paths", return_value=[base_file]),
        ):
            result = component.load_files_structured()

        assert result.to_dict("records") == [{"name": "Ada", "score": 9}]
        assert result.attrs["source_file_path"] == source_path
        assert str(temp_path) not in result.to_json()
        assert not temp_path.exists()
