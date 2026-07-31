import asyncio
import json
import subprocess
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest
from langflow.io import Output
from lfx.base.data.base_file import BaseFileComponent
from lfx.components.files_and_knowledge.file import FileComponent
from lfx.schema.data import Data

from tests.base import ComponentTestBaseWithoutClient


class FileComponentTestBase(ComponentTestBaseWithoutClient):
    @pytest.fixture
    def component_class(self):
        return FileComponent

    @pytest.fixture
    def default_kwargs(self, tmp_path):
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
        return []


class TestFileComponentFrontendMetadata:
    def test_file_types_are_serialized_for_frontend(self):
        component = FileComponent()

        frontend_node = component.to_frontend_node()
        path_template = frontend_node["data"]["node"]["template"]["path"]

        assert path_template["fileTypes"][:3] == ["csv", "json", "pdf"]
        assert "zip" in path_template["fileTypes"]


class TestFileComponentDynamicOutputs(FileComponentTestBase):
    def test_update_outputs_single_csv_file(self):
        """Test single CSV file shows structured + raw outputs."""
        component = FileComponent()
        frontend_node = {"outputs": [], "template": {"path": {"file_path": ["test.csv"]}}}

        result = component.update_outputs(frontend_node, "path", ["test.csv"])

        assert len(result["outputs"]) == 3
        output_names = [output.name for output in result["outputs"]]
        assert "dataframe" in output_names  # Structured content
        assert "message" in output_names  # Raw content
        assert "path" in output_names  # File path

    def test_update_outputs_single_json_file(self):
        """Test single JSON file shows JSON + raw outputs."""
        component = FileComponent()
        frontend_node = {"outputs": [], "template": {"path": {"file_path": ["data.json"]}}}

        result = component.update_outputs(frontend_node, "path", ["data.json"])

        assert len(result["outputs"]) == 3
        output_names = [output.name for output in result["outputs"]]
        assert "json" in output_names  # JSON content
        assert "message" in output_names  # Raw content
        assert "path" in output_names  # File path

    def test_update_outputs_multiple_files(self):
        """Test multiple files show only Files output."""
        component = FileComponent()
        frontend_node = {"outputs": [], "template": {"path": {"file_path": ["file1.txt", "file2.txt"]}}}

        result = component.update_outputs(frontend_node, "path", ["file1.txt", "file2.txt"])

        assert len(result["outputs"]) == 1
        assert result["outputs"][0].name == "dataframe"
        assert result["outputs"][0].display_name == "Files"

    def test_update_outputs_empty_path(self):
        """Test empty path results in no outputs."""
        component = FileComponent()
        frontend_node = {"outputs": [], "template": {"path": {"file_path": []}}}

        result = component.update_outputs(frontend_node, "path", [])

        assert len(result["outputs"]) == 0

    def test_update_outputs_non_path_field(self):
        """Test non-path fields don't affect outputs."""
        component = FileComponent()
        original_outputs = [Output(display_name="Test", name="test", method="test_method")]
        frontend_node = {"outputs": original_outputs, "template": {"path": {"file_path": ["value"]}}}

        result = component.update_outputs(frontend_node, "other_field", "value")

        assert result["outputs"] == original_outputs

    def test_update_outputs_advanced_mode_enabled_single_pdf(self):
        """Test advanced mode enabled for single PDF shows advanced outputs."""
        component = FileComponent()
        frontend_node = {
            "outputs": [],
            "template": {
                "path": {"file_path": ["document.pdf"]},
                "advanced_mode": {"value": True},
            },
        }

        result = component.update_outputs(frontend_node, "advanced_mode", field_value=True)

        assert len(result["outputs"]) == 3
        output_names = [output.name for output in result["outputs"]]
        assert "advanced_dataframe" in output_names
        assert "advanced_markdown" in output_names
        assert "path" in output_names

    def test_update_outputs_advanced_mode_disabled(self):
        """Test advanced mode disabled shows standard outputs."""
        component = FileComponent()
        frontend_node = {
            "outputs": [],
            "template": {
                "path": {"file_path": ["document.pdf"]},
                "advanced_mode": {"value": False},
            },
        }

        result = component.update_outputs(frontend_node, "advanced_mode", field_value=False)

        assert len(result["outputs"]) == 2
        output_names = [output.name for output in result["outputs"]]
        assert "message" in output_names
        assert "path" in output_names

    def test_advanced_mode_not_available_for_csv(self):
        """Test advanced mode is hidden for CSV files."""
        component = FileComponent()
        build_config = {
            "advanced_mode": {"show": True, "value": False},
            "pipeline": {"show": False},
            "ocr_engine": {"show": False},
            "path": {"file_path": ["test.csv"]},
        }

        result = component.update_build_config(build_config, ["test.csv"], "path")

        assert result["advanced_mode"]["show"] is False
        assert result["advanced_mode"]["value"] is False

    def test_xlsx_uses_standard_structured_processing(self, component_class, tmp_path):
        """Keep XLSX usable through its dedicated structured parser."""
        workbook = tmp_path / "report.xlsx"
        pd.DataFrame([{"name": "Ada", "score": 9}, {"name": "Grace", "score": None}]).to_excel(
            workbook,
            index=False,
        )
        component = component_class(
            path=[str(workbook)],
            advanced_mode=True,
            silent_errors=False,
            storage_location=[{"name": "Local"}],
        )

        with patch.object(component, "_process_docling_in_subprocess") as process_docling:
            result = component.load_files_structured()
        serialized = component._load_standard_structured_data(str(workbook))

        assert "xlsx" in component.VALID_EXTENSIONS
        assert "xlsx" not in component.DOCLING_ONLY_EXTENSIONS
        assert component._is_docling_compatible(str(workbook)) is False
        process_docling.assert_not_called()
        assert result.iloc[0].to_dict() == {"name": "Ada", "score": 9}
        assert result.attrs["source_file_path"] == str(workbook)
        assert json.loads(serialized.data["text"])[1] == {"name": "Grace", "score": None}

    def test_xlsx_errors_respect_silent_errors(self, component_class, tmp_path):
        """Suppress structured parser failures only when silent errors are enabled."""
        workbook = tmp_path / "corrupt.xlsx"
        workbook.write_text("not an XLSX workbook", encoding="utf-8")
        data = Data(data={FileComponent.SERVER_FILE_PATH_FIELDNAME: str(workbook)})
        base_file = BaseFileComponent.BaseFile(data, workbook, delete_after_processing=False)
        component = component_class(
            advanced_mode=False,
            concurrency_multithreading=1,
            silent_errors=True,
            storage_location=[{"name": "Local"}],
        )

        with (
            patch.object(component, "_load_standard_structured_data", side_effect=OSError("unreadable workbook")),
            patch.object(component, "log") as log,
        ):
            result = component.process_files([base_file])

        assert result[0].path == workbook
        assert result[0].data == []
        assert any("Unexpected error processing" in call.args[0] for call in log.call_args_list)

        strict_component = component_class(
            advanced_mode=False,
            concurrency_multithreading=1,
            silent_errors=False,
            storage_location=[{"name": "Local"}],
        )
        with (
            patch.object(
                strict_component, "_load_standard_structured_data", side_effect=OSError("unreadable workbook")
            ),
            patch.object(strict_component, "log"),
            pytest.raises(OSError, match="unreadable workbook"),
        ):
            strict_component.process_files([base_file])

    @patch("subprocess.Popen")
    def test_process_docling_subprocess_success(self, mock_popen, component_class):
        """Test successful Docling execution for a valid path containing shell punctuation."""
        component = component_class()
        component.markdown = False
        file_path = "invoice;final.pdf"

        # Mock successful subprocess response
        mock_result = {
            "ok": True,
            "mode": "structured",
            "doc": [
                {"page_no": 1, "label": "title", "text": "Test Document", "level": 1},
                {"page_no": 1, "label": "paragraph", "text": "Content here", "level": 0},
            ],
            "meta": {"file_path": file_path},
        }
        stdout_bytes = json.dumps(mock_result).encode("utf-8")

        mock_proc = MagicMock()
        mock_proc.communicate.return_value = (stdout_bytes, b"")
        mock_popen.return_value = mock_proc

        result = component._process_docling_in_subprocess(file_path)

        assert result is not None
        assert result.data["doc"] == mock_result["doc"]
        assert result.data["file_path"] == file_path
        mock_proc.communicate.assert_called_once()
        child_script = mock_popen.call_args.args[0][3]
        assert child_script.count('fmt[getattr(input_format, "IMAGE")] = ImageFormatOption(') == 2
        assert 'fmt[getattr(input_format, "IMAGE")] = PdfFormatOption(' not in child_script

    @patch("subprocess.Popen")
    def test_process_docling_subprocess_drains_output_between_heartbeats(self, mock_popen):
        component = FileComponent()
        component.markdown = False
        mock_result = {"ok": True, "mode": "structured", "doc": [], "meta": {"file_path": "test.pdf"}}
        mock_proc = MagicMock()
        mock_proc.communicate.side_effect = [
            subprocess.TimeoutExpired(cmd="docling", timeout=5),
            (json.dumps(mock_result).encode("utf-8"), b""),
        ]
        mock_popen.return_value = mock_proc

        result = component._process_docling_in_subprocess("test.pdf")

        assert result is not None
        assert result.data["doc"] == []
        assert mock_proc.communicate.call_count == 2
        assert mock_proc.communicate.call_args_list[0].kwargs["input"] is not None
        assert mock_proc.communicate.call_args_list[1].kwargs["input"] is None

    def test_dynamic_outputs_have_tool_mode_enabled(self):
        """Test that all dynamically created outputs have tool_mode=True."""
        component = FileComponent()

        # Test single CSV file
        frontend_node = {"outputs": [], "template": {"path": {"file_path": ["test.csv"]}}}
        result = component.update_outputs(frontend_node, "path", ["test.csv"])
        for output in result["outputs"]:
            assert output.tool_mode is True, f"Output {output.name} should have tool_mode=True"

        # Test single JSON file
        frontend_node = {"outputs": [], "template": {"path": {"file_path": ["data.json"]}}}
        result = component.update_outputs(frontend_node, "path", ["data.json"])
        for output in result["outputs"]:
            assert output.tool_mode is True, f"Output {output.name} should have tool_mode=True"

        # Test multiple files
        frontend_node = {"outputs": [], "template": {"path": {"file_path": ["file1.txt", "file2.txt"]}}}
        result = component.update_outputs(frontend_node, "path", ["file1.txt", "file2.txt"])
        for output in result["outputs"]:
            assert output.tool_mode is True, f"Output {output.name} should have tool_mode=True"

        # Test advanced mode enabled
        frontend_node = {
            "outputs": [],
            "template": {
                "path": {"file_path": ["document.pdf"]},
                "advanced_mode": {"value": True},
            },
        }
        result = component.update_outputs(frontend_node, "advanced_mode", field_value=True)
        for output in result["outputs"]:
            assert output.tool_mode is True, f"Output {output.name} should have tool_mode=True"

        # Test advanced mode disabled
        frontend_node = {
            "outputs": [],
            "template": {
                "path": {"file_path": ["document.pdf"]},
                "advanced_mode": {"value": False},
            },
        }
        result = component.update_outputs(frontend_node, "advanced_mode", field_value=False)
        for output in result["outputs"]:
            assert output.tool_mode is True, f"Output {output.name} should have tool_mode=True"

    def test_file_path_str_input_exists_for_tool_mode(self):
        """Test that file_path_str input exists for tool mode."""
        component = FileComponent()

        # Find the file_path_str input
        file_path_str_input = None
        for input_field in component.inputs:
            if input_field.name == "file_path_str":
                file_path_str_input = input_field
                break

        assert file_path_str_input is not None, "file_path_str input should exist"
        assert file_path_str_input.tool_mode is True, "file_path_str should have tool_mode=True"

        # Check that the path FileInput has tool_mode=False
        path_input = None
        for input_field in component.inputs:
            if input_field.name == "path":
                path_input = input_field
                break

        assert path_input is not None, "path input should exist"
        assert path_input.tool_mode is False, "path FileInput should have tool_mode=False"

    def test_read_file_using_file_path_str(self, tmp_path):
        """Test reading a file using file_path_str parameter (tool mode)."""
        # Create a test file
        test_file = tmp_path / "test.txt"
        test_content = "Hello from tool mode!"
        test_file.write_text(test_content)

        # Create component and set file_path_str
        component = FileComponent()
        component.file_path_str = str(test_file)

        # Load the file
        result = component.load_files_message()

        assert result.text == test_content, f"Expected '{test_content}', got '{result.text}'"

    def test_read_file_using_path_when_file_path_str_not_provided(self, tmp_path):
        """Test that component falls back to uploaded file when file_path_str is not provided.

        This simulates the scenario where a file is uploaded via UI and then the Agent
        calls the component as a tool without providing file_path_str.
        When a file is uploaded via UI, the FileInput populates the file_path attribute.
        """
        # Create a test file
        test_file = tmp_path / "test_from_ui.txt"
        test_content = "Hello from uploaded file!"
        test_file.write_text(test_content)

        # Create component and simulate uploaded file
        component = FileComponent()
        # When user uploads file via UI, the FileInput sets the path attribute
        # which populates the file_path list (from FileMixin)
        component.path = str(test_file)  # Simulate FileInput value

        # DO NOT set file_path_str (simulating Agent calling tool without this parameter)
        # component.file_path_str should be None or empty

        # Load the file - should use path since file_path_str is not provided
        result = component.load_files_message()

        assert result.text == test_content, f"Expected '{test_content}', got '{result.text}'"

    def test_file_path_str_takes_priority_over_path(self, tmp_path):
        """Test that file_path_str takes priority when both are provided."""
        # Create two test files
        file1 = tmp_path / "file1.txt"
        file1.write_text("Content from path")

        file2 = tmp_path / "file2.txt"
        file2.write_text("Content from file_path_str")

        # Create component with both inputs set
        component = FileComponent()
        component.path = str(file1)  # Uploaded file via UI
        component.file_path_str = str(file2)  # Provided by Agent tool call

        # Load the file - should use file_path_str (priority)
        result = component.load_files_message()

        assert result.text == "Content from file_path_str", "file_path_str should take priority over path"


class TestFileComponentToolMode(FileComponentTestBase):
    """Tests for the tool mode functionality of FileComponent."""

    def test_get_tool_description_without_files(self):
        """Test tool description when no files are uploaded."""
        component = FileComponent()
        component._attributes["path"] = None

        description = component.get_tool_description()

        assert description == "Loads and returns the content from uploaded files."

    def test_get_tool_description_with_single_file(self):
        """Test tool description includes single file name."""
        component = FileComponent()
        component._attributes["path"] = ["flow123/document.pdf"]

        description = component.get_tool_description()

        assert "document.pdf" in description
        assert "Available files:" in description

    def test_get_tool_description_with_multiple_files(self):
        """Test tool description includes all file names."""
        component = FileComponent()
        component._attributes["path"] = [
            "flow123/report.pdf",
            "flow123/data.csv",
            "flow123/notes.txt",
        ]

        description = component.get_tool_description()

        assert "report.pdf" in description
        assert "data.csv" in description
        assert "notes.txt" in description
        assert "Available files:" in description

    def test_get_tool_description_with_empty_list(self):
        """Test tool description with empty file list."""
        component = FileComponent()
        component._attributes["path"] = []

        description = component.get_tool_description()

        assert description == "Loads and returns the content from uploaded files."

    def test_description_property_returns_dynamic_description(self):
        """Test that description property returns dynamic description."""
        component = FileComponent()
        component._attributes["path"] = ["flow123/test.pdf"]

        # Access via property
        description = component.description

        assert "test.pdf" in description

    # ==================== Edge Cases: File Names ====================

    def test_get_tool_description_filename_with_spaces(self):
        """Test handling of filenames with spaces."""
        component = FileComponent()
        component._attributes["path"] = ["flow123/my document with spaces.pdf"]

        description = component.get_tool_description()

        assert "my document with spaces.pdf" in description

    def test_get_tool_description_filename_with_comma(self):
        """Test handling of filenames with commas."""
        component = FileComponent()
        component._attributes["path"] = ["flow123/file,with,commas.txt"]

        description = component.get_tool_description()

        assert "file,with,commas.txt" in description

    def test_get_tool_description_filename_with_multiple_dots(self):
        """Test handling of filenames with multiple dots."""
        component = FileComponent()
        component._attributes["path"] = ["flow123/file.name.with.dots.pdf"]

        description = component.get_tool_description()

        assert "file.name.with.dots.pdf" in description

    def test_get_tool_description_filename_with_special_characters(self):
        """Test handling of filenames with special characters."""
        component = FileComponent()
        component._attributes["path"] = [
            "flow123/file-with-dashes.pdf",
            "flow123/file_with_underscores.txt",
            "flow123/file (with) parentheses.doc",
        ]

        description = component.get_tool_description()

        assert "file-with-dashes.pdf" in description
        assert "file_with_underscores.txt" in description
        assert "file (with) parentheses.doc" in description

    def test_get_tool_description_filename_with_unicode(self):
        """Test handling of filenames with unicode characters."""
        component = FileComponent()
        component._attributes["path"] = [
            "flow123/文档.pdf",
            "flow123/документ.txt",
            "flow123/arquivo_português.pdf",
        ]

        description = component.get_tool_description()

        assert "文档.pdf" in description
        assert "документ.txt" in description
        assert "arquivo_português.pdf" in description

    def test_get_tool_description_filename_with_numbers(self):
        """Test handling of filenames with numbers."""
        component = FileComponent()
        component._attributes["path"] = [
            "flow123/report_2024_01_15.pdf",
            "flow123/v1.2.3_release_notes.txt",
        ]

        description = component.get_tool_description()

        assert "report_2024_01_15.pdf" in description
        assert "v1.2.3_release_notes.txt" in description

    def test_get_tool_description_very_long_filename(self):
        """Test handling of very long filenames."""
        component = FileComponent()
        long_name = "a" * 200 + ".pdf"
        component._attributes["path"] = [f"flow123/{long_name}"]

        description = component.get_tool_description()

        assert long_name in description

    def test_get_tool_description_filters_empty_paths(self):
        """Test that empty paths are filtered out."""
        component = FileComponent()
        component._attributes["path"] = ["flow123/valid.pdf", "", None, "flow123/another.txt"]

        description = component.get_tool_description()

        assert "valid.pdf" in description
        assert "another.txt" in description
        # Should not crash or include empty entries

    # ==================== _get_tools() Tests ====================

    @pytest.mark.asyncio
    async def test_get_tools_exposes_optional_file_path(self, component_class):
        """Test that _get_tools() exposes an optional file path."""
        component = component_class()
        component._attributes["path"] = ["flow123/test.pdf"]

        tools = await component._get_tools()

        assert len(tools) == 1
        tool = tools[0]
        assert tool.name == "load_files_message"

        schema = tool.args_schema.model_json_schema()
        properties = schema.get("properties", {})
        assert set(properties) == {"file_path_str"}
        assert schema.get("required", []) == []

    @pytest.mark.asyncio
    async def test_get_tools_description_includes_filenames(self):
        """Test that tool description includes uploaded filenames."""
        component = FileComponent()
        component._attributes["path"] = ["flow123/important_document.pdf"]

        tools = await component._get_tools()

        assert len(tools) == 1
        tool = tools[0]
        assert "important_document.pdf" in tool.description

    @pytest.mark.asyncio
    async def test_get_tools_works_with_no_files(self):
        """Test that _get_tools() works even when no files are uploaded."""
        component = FileComponent()
        component._attributes["path"] = None

        tools = await component._get_tools()

        assert len(tools) == 1
        tool = tools[0]
        assert tool.name == "load_files_message"
        assert "Loads and returns the content from uploaded files" in tool.description

    @pytest.mark.asyncio
    async def test_get_tools_metadata(self):
        """Test that tool has correct metadata."""
        component = FileComponent()
        component._attributes["path"] = ["flow123/test.pdf"]

        tools = await component._get_tools()

        tool = tools[0]
        assert tool.metadata["display_name"] == "Read File"
        assert "test.pdf" in tool.metadata["display_description"]

    @pytest.mark.asyncio
    async def test_tool_execution_reads_uploaded_file(self, tmp_path):
        """Test that the tool correctly reads the uploaded file when executed."""
        # Create a test file
        test_file = tmp_path / "test_content.txt"
        test_content = "This is the file content for tool test."
        test_file.write_text(test_content)

        component = FileComponent()
        component._attributes["path"] = [str(test_file)]
        component.path = [str(test_file)]

        tools = await component._get_tools()
        tool = tools[0]

        # Execute the tool (it should read the file without any arguments)
        result = await tool.coroutine()

        assert test_content in result

    @pytest.mark.asyncio
    async def test_tool_execution_reads_supplied_file_path(self, component_class, tmp_path):
        """Test that a tool call can supply the optional file path."""
        test_file = tmp_path / "tool_path.txt"
        test_file.write_text("Content from the tool path.")
        component = component_class()
        component._attributes["path"] = []
        previous_file_path = component.file_path_str

        tools = await component._get_tools()
        result = await tools[0].coroutine(file_path_str=str(test_file))

        assert result == "Content from the tool path."
        assert component.file_path_str == previous_file_path

    @pytest.mark.asyncio
    async def test_concurrent_tool_calls_isolate_file_paths(self, component_class, tmp_path):
        """Keep concurrent tool paths isolated on independent component copies."""
        component = component_class()
        component._attributes["path"] = []
        tools = await component._get_tools()
        tool = tools[0]
        first_path = str(tmp_path / "first.txt")
        second_path = str(tmp_path / "second.txt")
        entered_loader = threading.Barrier(2, timeout=5)
        captured_path = threading.Barrier(2, timeout=5)

        def load_files_message(invocation):
            entered_loader.wait()
            result = Data(text=invocation.file_path_str)
            captured_path.wait()
            return result

        def invoke_tool(file_path: str) -> str:
            return asyncio.run(tool.coroutine(file_path_str=file_path))

        with (
            patch.object(component_class, "load_files_message", load_files_message),
            ThreadPoolExecutor(max_workers=2) as executor,
        ):
            first = executor.submit(invoke_tool, first_path)
            second = executor.submit(invoke_tool, second_path)
            results = {first.result(timeout=10), second.result(timeout=10)}

        assert results == {first_path, second_path}
        assert component.file_path_str == ""

    @pytest.mark.asyncio
    async def test_advanced_tool_execution_restores_markdown_mode(self, component_class):
        """Restore the configured output mode after an advanced tool call."""
        component = component_class()
        component._attributes["path"] = []
        component.advanced_mode = True
        component.markdown = False
        advanced_result = MagicMock()
        advanced_result.get_text.return_value = "Advanced content"

        with patch.object(component_class, "load_files_markdown", return_value=advanced_result):
            tools = await component._get_tools()
            result = await tools[0].coroutine()

        assert result == "Advanced content"
        assert component.markdown is False

    @pytest.mark.asyncio
    async def test_tool_execution_confines_supplied_file_path_when_restricted(self, component_class, tmp_path):
        """Keep tool-supplied paths inside the authenticated storage scope."""
        config_dir = tmp_path / "config"
        config_dir.mkdir()
        outside_file = tmp_path / "outside.txt"
        outside_file.write_text("private")
        settings_service = MagicMock()
        settings_service.settings.restrict_local_file_access = True
        settings_service.settings.config_dir = config_dir
        settings_service.settings.database_url = ""
        component = component_class(_user_id="user-1")
        previous_file_path = component.file_path_str

        tools = await component._get_tools()
        with patch("lfx.utils.file_path_security.get_settings_service", return_value=settings_service):
            result = await tools[0].coroutine(file_path_str=str(outside_file))

        assert "outside the authenticated user's storage scope" in result
        assert component.file_path_str == previous_file_path

    # ==================== Error Handling Tests ====================

    @pytest.mark.asyncio
    async def test_tool_execution_handles_missing_file(self):
        """Test that tool handles missing file gracefully."""
        component = FileComponent()
        component._attributes["path"] = ["/nonexistent/path/file.txt"]
        component.path = ["/nonexistent/path/file.txt"]

        tools = await component._get_tools()
        tool = tools[0]

        # Execute the tool - should return error message, not crash
        result = await tool.coroutine()

        assert "Error" in result or "not found" in result.lower()

    @pytest.mark.asyncio
    async def test_tool_execution_handles_empty_file_list(self):
        """Test that tool handles empty file list."""
        component = FileComponent()
        component._attributes["path"] = []
        component.path = []

        tools = await component._get_tools()
        tool = tools[0]

        # Execute the tool - should handle gracefully
        result = await tool.coroutine()

        # Should return an error or empty result, not crash
        assert result is not None

    def test_add_tool_output_is_enabled(self):
        """Test that add_tool_output is True for FileComponent."""
        component = FileComponent()

        assert hasattr(component, "add_tool_output")
        # Note: add_tool_output is a class attribute
        assert FileComponent.add_tool_output is True

    # ==================== Integration Tests ====================

    def test_file_path_str_input_has_tool_mode_true(self):
        """Verify file_path_str input has tool_mode=True for Toolset toggle."""
        component = FileComponent()

        file_path_str_input = None
        for input_field in component.inputs:
            if input_field.name == "file_path_str":
                file_path_str_input = input_field
                break

        assert file_path_str_input is not None
        assert file_path_str_input.tool_mode is True

    def test_output_has_tool_mode_true(self):
        """Verify the main output has tool_mode=True."""
        component = FileComponent()

        # Check static outputs
        for output in component.outputs:
            if output.name == "message":
                assert output.tool_mode is True
                break
        else:
            pytest.fail("Output 'message' not found in component outputs")

    # ==================== Cloud Storage Temp File Cleanup Tests ====================

    @patch("lfx.base.data.cloud_storage_utils.create_s3_client")
    @patch("lfx.base.data.cloud_storage_utils.resolve_aws_s3_config")
    def test_s3_temp_file_cleanup_on_download_failure(
        self,
        mock_resolve_config,
        mock_create_client,
        component_class,
        monkeypatch,
        tmp_path,
    ):
        """Test that temp file is cleaned up when S3 download fails."""
        component = component_class()
        component.set_attributes(
            {
                "storage_location": [{"name": "AWS"}],
                "aws_access_key_id": "test_key",
                "aws_secret_access_key": "test_secret",
                "bucket_name": "test-bucket",
                "s3_file_key": "test-file.txt",
            }
        )

        # Mock S3 client to raise an exception during download
        mock_s3_client = MagicMock()
        mock_s3_client.download_fileobj.side_effect = Exception("S3 download failed")
        mock_create_client.return_value = mock_s3_client
        mock_resolve_config.return_value.bucket_name = "test-bucket"

        monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
        temp_files_before = set(tmp_path.glob("tmp*.txt"))

        # Attempt to read from S3 - should fail and clean up temp file
        with pytest.raises(RuntimeError, match="Failed to download file from S3"):
            component._read_from_aws_s3()

        temp_files_after = set(tmp_path.glob("tmp*.txt"))
        new_temp_files = temp_files_after - temp_files_before
        assert len(new_temp_files) == 0, f"Temp files not cleaned up: {new_temp_files}"

    def test_s3_inputs_require_external_credentials(self, component_class):
        """Require explicit external credentials while allowing an environment region."""
        inputs_by_name = {component_input.name: component_input for component_input in component_class.inputs}

        for input_name in ("aws_access_key_id", "aws_secret_access_key"):
            assert inputs_by_name[input_name].required is True
            assert "external bucket" in inputs_by_name[input_name].info
        assert inputs_by_name["bucket_name"].required is True
        assert "Platform storage" in inputs_by_name["bucket_name"].info
        assert "AWS_DEFAULT_REGION" in inputs_by_name["aws_region"].info

    def test_read_from_s3_uses_explicit_credentials(self, component_class, monkeypatch):
        """Use explicit external credentials and an environment region."""
        component = component_class()
        credential = f"input-credential-{id(component)}"
        component.set_attributes(
            {
                "aws_access_key_id": "input-access",
                "aws_secret_access_key": credential,
                "bucket_name": "external-bucket",
                "aws_region": "",
                "s3_file_key": "folder/test-file.txt",
            }
        )
        monkeypatch.setenv("AWS_ACCESS_KEY_ID", "platform-access")
        monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", f"platform-credential-{id(component)}")
        monkeypatch.setenv("AWS_DEFAULT_REGION", "eu-west-1")
        s3_client = MagicMock()

        with patch("lfx.base.data.cloud_storage_utils.create_s3_client", return_value=s3_client) as mock_create_client:
            files = component._read_from_aws_s3()

        try:
            config = mock_create_client.call_args.kwargs["config"]
            assert config.access_key_id == "input-access"
            assert config.secret_access_key == credential
            assert config.bucket_name == "external-bucket"
            assert config.region_name == "eu-west-1"
            s3_client.download_fileobj.assert_called_once()
            assert s3_client.download_fileobj.call_args.args[:2] == ("external-bucket", "folder/test-file.txt")
            assert files[0].data[0].data[component._SOURCE_FILE_PATH_FIELDNAME] == "folder/test-file.txt"
        finally:
            files[0].path.unlink(missing_ok=True)

    @patch("lfx.base.data.cloud_storage_utils.create_google_drive_service")
    @pytest.mark.usefixtures("fake_googleapiclient")
    def test_google_drive_temp_file_cleanup_on_download_failure(self, mock_create_service):
        """Test that temp file is cleaned up when Google Drive download fails."""
        from pathlib import Path

        component = FileComponent()
        component.set_attributes(
            {
                "storage_location": [{"name": "Google Drive"}],
                "service_account_key": '{"type": "service_account", "project_id": "test"}',
                "file_id": "test-file-id",
            }
        )

        # Mock Google Drive service
        mock_drive_service = MagicMock()
        # Metadata call succeeds
        mock_drive_service.files().get().execute.return_value = {"name": "test-file.txt"}
        # Media download fails
        mock_drive_service.files().get_media.side_effect = Exception("Drive download failed")
        mock_create_service.return_value = mock_drive_service

        # Track temp files created
        temp_files_before = (
            set(Path(tempfile.gettempdir()).glob("tmp*.txt")) if Path(tempfile.gettempdir()).exists() else set()
        )

        # Attempt to read from Google Drive - should fail and clean up temp file
        with pytest.raises(RuntimeError, match="Failed to download file from Google Drive"):
            component._read_from_google_drive()

        # Verify no new temp files are left behind
        temp_files_after = (
            set(Path(tempfile.gettempdir()).glob("tmp*.txt")) if Path(tempfile.gettempdir()).exists() else set()
        )
        new_temp_files = temp_files_after - temp_files_before
        assert len(new_temp_files) == 0, f"Temp files not cleaned up: {new_temp_files}"


class TestFileComponentCloudEnvironment(FileComponentTestBase):
    """Test FileComponent behavior in cloud environments."""

    def test_initial_storage_fields_match_cloud_default(self, monkeypatch):
        """Render Astra's default AWS selection with matching field visibility."""
        import importlib

        from lfx.components.files_and_knowledge import file as file_module

        try:
            with monkeypatch.context() as cloud_environment:
                cloud_environment.setenv("ASTRA_CLOUD_DISABLE_COMPONENT", "true")
                cloud_file_module = importlib.reload(file_module)
                inputs_by_name = {
                    component_input.name: component_input for component_input in cloud_file_module.FileComponent.inputs
                }

                assert inputs_by_name["storage_location"].value == [{"name": "AWS", "icon": "Amazon"}]
                assert inputs_by_name["path"].show is False
                for input_name in (
                    "aws_access_key_id",
                    "aws_secret_access_key",
                    "bucket_name",
                    "aws_region",
                    "s3_file_key",
                ):
                    assert inputs_by_name[input_name].show is True
                    assert inputs_by_name[input_name].advanced is False
                assert inputs_by_name["service_account_key"].show is False
                assert inputs_by_name["file_id"].show is False
        finally:
            importlib.reload(file_module)

    def test_advanced_mode_disabled_in_cloud(self, monkeypatch):
        """Test that advanced_mode and all Docling fields are disabled when ASTRA_CLOUD_DISABLE_COMPONENT is set."""
        # Set the environment variable to simulate cloud environment
        monkeypatch.setenv("ASTRA_CLOUD_DISABLE_COMPONENT", "true")

        component = FileComponent()
        build_config = {
            "advanced_mode": {"show": True, "value": False},
            "pipeline": {"show": False},
            "ocr_engine": {"show": False},
            "doc_key": {"show": False},
            "md_image_placeholder": {"show": False},
            "md_page_break_placeholder": {"show": False},
            "path": {"file_path": ["document.pdf"]},
        }

        result = component.update_build_config(build_config, ["document.pdf"], "path")

        # In cloud, advanced_mode should be hidden regardless of file type
        assert result["advanced_mode"]["show"] is False, "advanced_mode should be hidden in cloud"
        assert result["advanced_mode"]["value"] is False, "advanced_mode value should be False in cloud"
        # All related fields should be hidden
        assert result["pipeline"]["show"] is False
        assert result["ocr_engine"]["show"] is False
        assert result["ocr_engine"]["value"] == "None"
        assert result["doc_key"]["show"] is False
        assert result["md_image_placeholder"]["show"] is False
        assert result["md_page_break_placeholder"]["show"] is False

    def test_advanced_mode_toggle_disabled_in_cloud(self, monkeypatch):
        """Test that toggling advanced_mode in cloud doesn't show Docling fields."""
        monkeypatch.setenv("ASTRA_CLOUD_DISABLE_COMPONENT", "true")

        component = FileComponent()
        build_config = {
            "advanced_mode": {"show": True, "value": True},
            "pipeline": {"show": False},
            "ocr_engine": {"show": False},
            "doc_key": {"show": False},
            "md_image_placeholder": {"show": False},
            "md_page_break_placeholder": {"show": False},
        }

        result = component.update_build_config(build_config, field_value=True, field_name="advanced_mode")

        # Even if advanced_mode is toggled to True, it should be disabled in cloud
        assert result["advanced_mode"]["show"] is False
        assert result["advanced_mode"]["value"] is False
        # All Docling fields should remain hidden
        assert result["pipeline"]["show"] is False
        assert result["ocr_engine"]["show"] is False
        assert result["ocr_engine"]["value"] == "None"

    def test_pipeline_change_disabled_in_cloud(self, monkeypatch):
        """Test that changing pipeline in cloud doesn't show OCR engine."""
        monkeypatch.setenv("ASTRA_CLOUD_DISABLE_COMPONENT", "true")

        component = FileComponent()
        build_config = {
            "advanced_mode": {"show": False, "value": False},
            "pipeline": {"show": False},
            "ocr_engine": {"show": False, "value": "easyocr"},
        }

        result = component.update_build_config(build_config, "standard", "pipeline")

        # Even if pipeline is set to "standard", OCR engine should be disabled in cloud
        assert result["ocr_engine"]["show"] is False
        assert result["ocr_engine"]["value"] == "None"

    def test_local_storage_selection_is_replaced_in_cloud(self, component_class, monkeypatch):
        """Replace stale Local selections and disable Docling in cloud metadata."""
        monkeypatch.setenv("ASTRA_CLOUD_DISABLE_COMPONENT", "true")
        component = component_class()
        build_config = {
            "storage_location": {
                "options": [],
                "value": [{"name": "Local", "icon": "hard-drive"}],
            },
            "advanced_mode": {"show": True, "value": True},
            "pipeline": {"show": True},
            "ocr_engine": {"show": True, "value": "easyocr"},
            "path": {"show": True},
            "aws_access_key_id": {"show": False},
            "aws_secret_access_key": {"show": False},
            "bucket_name": {"show": False},
            "aws_region": {"show": False},
            "s3_file_key": {"show": False},
        }

        result = component.update_build_config(
            build_config,
            [{"name": "Local", "icon": "hard-drive"}],
            "storage_location",
        )

        assert result["storage_location"]["value"] == [{"name": "AWS", "icon": "Amazon"}]
        assert result["advanced_mode"] == {"show": False, "value": False}
        assert result["ocr_engine"] == {"show": False, "value": "None"}
        assert result["path"]["show"] is False
        assert result["bucket_name"]["show"] is True

    def test_runtime_rejects_saved_local_selection_in_cloud(self, component_class, monkeypatch):
        """Reject saved or API-provided Local storage values in cloud."""
        monkeypatch.setenv("ASTRA_CLOUD_DISABLE_COMPONENT", "true")
        component = component_class()
        component.storage_location = [{"name": "Local", "icon": "hard-drive"}]
        component.advanced_mode = True

        with pytest.raises(ValueError, match="Local storage is not available"):
            component._validate_and_resolve_paths()

        assert component.advanced_mode is False

    def test_runtime_disables_docling_for_cloud_storage(self, component_class, monkeypatch):
        """Disable saved or API-provided Docling values before cloud reads."""
        monkeypatch.setenv("ASTRA_CLOUD_DISABLE_COMPONENT", "true")
        component = component_class()
        component.storage_location = [{"name": "AWS", "icon": "Amazon"}]
        component.advanced_mode = True

        with patch.object(component, "_read_from_aws_s3", return_value=[]) as read_from_s3:
            result = component._validate_and_resolve_paths()

        assert result == []
        assert component.advanced_mode is False
        read_from_s3.assert_called_once_with()


class TestFileComponentStorageLocation:
    """Tests for default Local storage and Storage Location in advanced controls."""

    def test_storage_location_defaults_to_local(self):
        """Test that storage_location input defaults to Local when component is dropped."""
        storage_input = next(i for i in FileComponent.inputs if i.name == "storage_location")
        assert storage_input.value == [{"name": "Local", "icon": "hard-drive"}]

    def test_storage_location_is_advanced(self):
        """Test that storage_location is in advanced controls."""
        storage_input = next(i for i in FileComponent.inputs if i.name == "storage_location")
        assert storage_input.advanced is True
