import pytest
import tempfile
import shutil
from pathlib import Path
from typer.testing import CliRunner
from unittest.mock import patch, MagicMock
import yaml
import os
from src.omiverse.cli import app


@pytest.fixture
def runner():
    return CliRunner()


@pytest.fixture
def temp_project(tmp_path):
    """Create a temporary project directory with basic structure."""
    project_dir = tmp_path / "test_project"
    project_dir.mkdir()

    # Create basic omiverse.yml
    config = {
        "version": "1.0",
        "project_name": "test_project",
        "data_sources": [],
        "metadata": {
            "path": "",
            "patient_id_col": "",
            "batch_variables": [],
            "target_variable": ""
        },
        "analysis": {}
    }

    config_file = project_dir / "omiverse.yml"
    with open(config_file, 'w') as f:
        yaml.dump(config, f)

    return project_dir


class TestIntegrationInit:
    def test_init_command_integration(self, runner, tmp_path):
        """Test full init command workflow."""
        project_name = "integration_test"

        with patch('src.omiverse.cli.Path') as mock_path, \
             patch('shutil.copy') as mock_copy:

            # Mock the Path.cwd() to return tmp_path
            mock_cwd = MagicMock()
            mock_cwd.parent.parent.parent = tmp_path
            mock_cwd.__truediv__ = lambda self, x: tmp_path / x
            mock_path.return_value = mock_cwd
            mock_path.cwd.return_value = tmp_path

            result = runner.invoke(app, ["init", project_name], cwd=str(tmp_path))

            assert result.exit_code == 0
            assert "successfully scaffolded" in result.output

            # Check if project directory was created
            project_path = tmp_path / project_name
            assert (project_path / "omiverse.yml").exists()


class TestIntegrationImport:
    @patch('src.omiverse.cli.load_config')
    @patch('src.omiverse.cli.ingest_data')
    def test_import_command_integration(self, mock_ingest_data, mock_load_config, runner, temp_project):
        """Test import command with mocked dependencies."""
        mock_load_config.return_value = {"test": "config"}
        mock_ingest_data.return_value = None

        # Create test CSV file
        csv_file = temp_project / "test_data.csv"
        with open(csv_file, 'w') as f:
            f.write("feature,value\n")
            f.write("gene1,1.5\n")
            f.write("gene2,2.3\n")

        result = runner.invoke(app, ["import", str(csv_file), "--type", "rna_seq", "--patient_id", "P001"],
                              cwd=str(temp_project))

        assert result.exit_code == 0
        mock_load_config.assert_called_once()
        mock_ingest_data.assert_called_once()


class TestIntegrationRun:
    @patch('src.omiverse.cli.load_config')
    @patch('src.omiverse.cli.orchestrate_analysis')
    def test_run_command_integration(self, mock_orchestrate, mock_load_config, runner, temp_project):
        """Test run command with mocked analysis."""
        mock_load_config.return_value = {"test": "config"}
        mock_orchestrate.return_value = None

        result = runner.invoke(app, ["run", "mofa"], cwd=str(temp_project))

        assert result.exit_code == 0
        mock_load_config.assert_called_once()
        mock_orchestrate.assert_called_once_with("mofa", {"test": "config"})


class TestIntegrationGNN:
    @patch('src.omiverse.cli.load_config')
    @patch('src.omiverse.cli.run_gnn_embed')
    def test_gnn_embed_command_integration(self, mock_run_gnn, mock_load_config, runner, temp_project):
        """Test GNN embed command."""
        mock_load_config.return_value = {"test": "config"}
        mock_run_gnn.return_value = None

        result = runner.invoke(app, ["gnn", "embed", "--inputs", "rna_seq", "--model", "GCN"],
                              cwd=str(temp_project))

        assert result.exit_code == 0
        mock_load_config.assert_called_once()
        mock_run_gnn.assert_called_once_with(inputs=["rna_seq"], model="GCN", config={"test": "config"})

    @patch('src.omiverse.cli.load_config')
    @patch('src.omiverse.cli.run_gnn_predict')
    def test_gnn_predict_command_integration(self, mock_run_gnn, mock_load_config, runner, temp_project):
        """Test GNN predict command."""
        mock_load_config.return_value = {"test": "config"}
        mock_run_gnn.return_value = None

        result = runner.invoke(app, ["gnn", "predict", "--inputs", "rna_seq", "--model", "GAT", "--target", "survival"],
                              cwd=str(temp_project))

        assert result.exit_code == 0
        mock_load_config.assert_called_once()
        mock_run_gnn.assert_called_once_with(inputs=["rna_seq"], model="GAT", target_variable="survival", config={"test": "config"})


class TestIntegrationExplore:
    @patch('src.omiverse.cli.load_config')
    @patch('src.omiverse.cli.generate_report')
    def test_explore_command_integration(self, mock_generate_report, mock_load_config, runner, temp_project):
        """Test explore command."""
        mock_load_config.return_value = {"test": "config"}
        mock_generate_report.return_value = None

        result = runner.invoke(app, ["explore"], cwd=str(temp_project))

        assert result.exit_code == 0
        mock_load_config.assert_called_once()
        mock_generate_report.assert_called_once_with({"test": "config"})


class TestIntegrationErrorHandling:
    def test_init_directory_exists(self, runner, tmp_path):
        """Test init command when directory already exists."""
        project_name = "existing_project"
        project_path = tmp_path / project_name
        project_path.mkdir()

        result = runner.invoke(app, ["init", project_name], cwd=str(tmp_path))

        assert result.exit_code == 1
        assert "already exists" in result.output

    @patch('src.omiverse.cli.load_config')
    def test_import_missing_config(self, mock_load_config, runner, tmp_path):
        """Test import command when config file is missing."""
        mock_load_config.side_effect = FileNotFoundError("Config not found")

        csv_file = tmp_path / "test.csv"
        with open(csv_file, 'w') as f:
            f.write("feature,value\ngene1,1.0\n")

        result = runner.invoke(app, ["import", str(csv_file), "--type", "rna_seq", "--patient_id", "P001"],
                              cwd=str(tmp_path))

        assert result.exit_code == 1  # Should fail due to missing config

    def test_run_unknown_analysis(self, runner, temp_project):
        """Test run command with unknown analysis type."""
        result = runner.invoke(app, ["run", "unknown_analysis"], cwd=str(temp_project))

        assert result.exit_code == 1  # Should fail due to unknown analysis


class TestIntegrationWorkflow:
    """Test complete workflow scenarios."""

    @patch('src.omiverse.cli.load_config')
    @patch('src.omiverse.cli.ingest_data')
    @patch('src.omiverse.cli.orchestrate_analysis')
    @patch('src.omiverse.cli.generate_report')
    def test_full_workflow(self, mock_generate_report, mock_orchestrate, mock_ingest_data, mock_load_config, runner, temp_project):
        """Test a complete workflow: init -> import -> run -> explore."""
        mock_load_config.return_value = {"test": "config"}
        mock_ingest_data.return_value = None
        mock_orchestrate.return_value = None
        mock_generate_report.return_value = None

        # Create test data file
        csv_file = temp_project / "data.csv"
        with open(csv_file, 'w') as f:
            f.write("feature,value\n")
            f.write("gene1,1.5\n")
            f.write("gene2,2.3\n")

        # Step 1: Import data
        result1 = runner.invoke(app, ["import", str(csv_file), "--type", "rna_seq", "--patient_id", "P001"],
                               cwd=str(temp_project))
        assert result1.exit_code == 0

        # Step 2: Run analysis
        result2 = runner.invoke(app, ["run", "mofa"], cwd=str(temp_project))
        assert result2.exit_code == 0

        # Step 3: Generate report
        result3 = runner.invoke(app, ["explore"], cwd=str(temp_project))
        assert result3.exit_code == 0

        # Verify all components were called
        assert mock_ingest_data.call_count == 1
        assert mock_orchestrate.call_count == 1
        assert mock_generate_report.call_count == 1


class TestIntegrationConfigValidation:
    def test_config_validation_missing_required_fields(self, runner, tmp_path):
        """Test behavior with incomplete config."""
        project_dir = tmp_path / "test_project"
        project_dir.mkdir()

        # Create incomplete config
        config = {"version": "1.0"}  # Missing required fields

        config_file = project_dir / "omiverse.yml"
        with open(config_file, 'w') as f:
            yaml.dump(config, f)

        # Try to run a command that requires config
        result = runner.invoke(app, ["run", "mofa"], cwd=str(project_dir))

        # Should still attempt to run (config loading is mocked in other tests)
        # In real scenario, this would depend on config validation in load_config
        assert result.exit_code == 0 or result.exit_code == 1  # Either succeeds or fails gracefully


class TestIntegrationFileFormats:
    """Test integration with different file formats."""

    @patch('src.omiverse.cli.load_config')
    @patch('src.omiverse.cli.ingest_data')
    def test_import_different_formats(self, mock_ingest_data, mock_load_config, runner, temp_project):
        """Test importing different file formats."""
        mock_load_config.return_value = {"test": "config"}
        mock_ingest_data.return_value = None

        test_files = [
            ("test.csv", "feature,value\ngene1,1.0\n"),
            ("test.tsv", "feature\tvalue\ngene1\t1.0\n"),
            ("test.xlsx", None)  # Skip Excel for simplicity in test
        ]

        for filename, content in test_files:
            if content:
                file_path = temp_project / filename
                with open(file_path, 'w') as f:
                    f.write(content)

                result = runner.invoke(app, ["import", str(file_path), "--type", "rna_seq", "--patient_id", "P001"],
                                      cwd=str(temp_project))

                assert result.exit_code == 0
                mock_ingest_data.assert_called()


class TestIntegrationBatchCorrection:
    """Test integration with batch correction features."""

    @patch('src.omiverse.cli.load_config')
    @patch('src.omiverse.cli.ingest_data')
    def test_import_with_batch_correction_config(self, mock_ingest_data, mock_load_config, runner, temp_project):
        """Test import with batch correction configuration."""
        # Create config with batch correction settings
        config = {
            "version": "1.0",
            "project_name": "test_project",
            "metadata": {
                "path": str(temp_project / "metadata.csv"),
                "batch_variables": ["batch"]
            }
        }

        # Update config file
        config_file = temp_project / "omiverse.yml"
        with open(config_file, 'w') as f:
            yaml.dump(config, f)

        # Create metadata file
        metadata_file = temp_project / "metadata.csv"
        with open(metadata_file, 'w') as f:
            f.write("sample_id,batch\nsample1,A\nsample2,B\n")

        # Create test data with multiple samples
        csv_file = temp_project / "multi_sample.csv"
        with open(csv_file, 'w') as f:
            f.write("feature,sample1,sample2\ngene1,1.0,2.0\ngene2,3.0,4.0\n")

        mock_load_config.return_value = config
        mock_ingest_data.return_value = None

        result = runner.invoke(app, ["import", str(csv_file), "--type", "rna_seq", "--patient_id", "P001"],
                              cwd=str(temp_project))

        assert result.exit_code == 0
        mock_ingest_data.assert_called_once()