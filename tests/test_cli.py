import pytest
from typer.testing import CliRunner
from unittest.mock import patch, MagicMock
from pathlib import Path
import tempfile
import shutil
from src.omiverse.cli import app

runner = CliRunner()

def test_hello_command():
    result = runner.invoke(app, ["hello"])
    assert result.exit_code == 0
    assert "Hello from Omiverse!" in result.output

def test_init_command_success(tmp_path):
    project_name = "test_project"
    project_path = tmp_path / project_name

    # Mock the current directory to point to tmp_path
    with patch('src.omiverse.cli.Path') as mock_path:
        mock_path.return_value.parent.parent.parent = tmp_path
        mock_path.return_value.__truediv__ = lambda self, other: tmp_path / other
        mock_path.__truediv__ = lambda self, other: tmp_path / other

        # Mock shutil.copy to avoid copying docker-compose.yml
        with patch('shutil.copy') as mock_copy:
            result = runner.invoke(app, ["init", project_name], cwd=str(tmp_path))

    assert result.exit_code == 0
    assert f"Omiverse project '{project_name}' successfully scaffolded!" in result.output

    # Check if directories were created
    assert (project_path / "data").exists()
    assert (project_path / "results").exists()
    assert (project_path / "notebooks").exists()

    # Check if omiverse.yml was created
    omiverse_yml = project_path / "omiverse.yml"
    assert omiverse_yml.exists()
    content = omiverse_yml.read_text()
    assert f"project_name: '{project_name}'" in content

def test_init_command_directory_exists(tmp_path):
    project_name = "existing_project"
    project_path = tmp_path / project_name
    project_path.mkdir()

    result = runner.invoke(app, ["init", project_name], cwd=str(tmp_path))
    assert result.exit_code == 1
    assert f"Directory '{project_name}' already exists. Aborting." in result.output

@patch('src.omiverse.cli.load_config')
@patch('src.omiverse.cli.ingest_data')
def test_import_command(mock_ingest_data, mock_load_config):
    mock_load_config.return_value = {"test": "config"}
    mock_ingest_data.return_value = None

    result = runner.invoke(app, ["import", "test_file.csv", "--type", "rna_seq", "--patient_id", "P001"])
    assert result.exit_code == 0
    mock_load_config.assert_called_once()
    mock_ingest_data.assert_called_once_with(file_path=Path("test_file.csv"), omics_type="rna_seq", patient_id="P001", config={"test": "config"})

@patch('src.omiverse.cli.load_config')
@patch('src.omiverse.cli.orchestrate_analysis')
def test_run_command(mock_orchestrate_analysis, mock_load_config):
    mock_load_config.return_value = {"test": "config"}
    mock_orchestrate_analysis.return_value = None

    result = runner.invoke(app, ["run", "test_analysis"])
    assert result.exit_code == 0
    mock_load_config.assert_called_once()
    mock_orchestrate_analysis.assert_called_once_with("test_analysis", {"test": "config"})

@patch('src.omiverse.cli.load_config')
@patch('src.omiverse.cli.run_gnn_embed')
def test_gnn_embed_command(mock_run_gnn_embed, mock_load_config):
    mock_load_config.return_value = {"test": "config"}
    mock_run_gnn_embed.return_value = None

    result = runner.invoke(app, ["gnn", "embed", "--inputs", "rna_seq", "metabolomics", "--model", "GCN"])
    assert result.exit_code == 0
    mock_load_config.assert_called_once()
    mock_run_gnn_embed.assert_called_once_with(inputs=["rna_seq", "metabolomics"], model="GCN", config={"test": "config"})

@patch('src.omiverse.cli.load_config')
@patch('src.omiverse.cli.run_gnn_predict')
def test_gnn_predict_command(mock_run_gnn_predict, mock_load_config):
    mock_load_config.return_value = {"test": "config"}
    mock_run_gnn_predict.return_value = None

    result = runner.invoke(app, ["gnn", "predict", "--inputs", "rna_seq", "metabolomics", "--model", "GAT", "--target", "survival"])
    assert result.exit_code == 0
    mock_load_config.assert_called_once()
    mock_run_gnn_predict.assert_called_once_with(inputs=["rna_seq", "metabolomics"], model="GAT", target_variable="survival", config={"test": "config"})

@patch('src.omiverse.cli.load_config')
@patch('src.omiverse.cli.generate_report')
def test_explore_command(mock_generate_report, mock_load_config):
    mock_load_config.return_value = {"test": "config"}
    mock_generate_report.return_value = None

    result = runner.invoke(app, ["explore"])
    assert result.exit_code == 0
    mock_load_config.assert_called_once()
    mock_generate_report.assert_called_once_with({"test": "config"})