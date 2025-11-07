import pytest
import pandas as pd
import numpy as np
from pathlib import Path
from unittest.mock import patch, MagicMock, mock_open
import plotly.graph_objects as go
from src.omiverse.reporting import (
    generate_report,
    create_mofa_plot,
    create_diablo_placeholder,
    create_gnn_embeddings_plot,
    create_causal_graph_placeholder,
    create_reproducibility_manifest,
    serve_report
)


class TestGenerateReport:
    @patch('src.omiverse.reporting.Path')
    @patch('src.omiverse.reporting.logger')
    def test_generate_report_no_results(self, mock_logger, mock_path):
        # Mock results directory
        mock_results_dir = MagicMock()
        mock_path.return_value = mock_results_dir
        mock_results_dir.mkdir = MagicMock()
        mock_results_dir.__truediv__ = lambda self, x: MagicMock()

        config = {"project_name": "test"}

        with patch('builtins.open', mock_open()) as mock_file:
            generate_report(config)

        # Verify HTML was written
        mock_file.assert_called()
        mock_logger.info.assert_called_with("Report generated and saved to results/omiverse_report.html")

    @patch('src.omiverse.reporting.Path')
    @patch('src.omiverse.reporting.logger')
    @patch('src.omiverse.reporting.np.load')
    def test_generate_report_with_mofa(self, mock_np_load, mock_logger, mock_path):
        # Mock results directory and files
        mock_results_dir = MagicMock()
        mock_path.return_value = mock_results_dir
        mock_results_dir.mkdir = MagicMock()
        mock_results_dir.__truediv__.side_effect = lambda x: MagicMock(exists=lambda: x == "mofa_factors.npy")

        # Mock MOFA factors
        mock_np_load.return_value = np.random.rand(10, 5)

        config = {"project_name": "test"}

        with patch('builtins.open', mock_open()) as mock_file, \
             patch('src.omiverse.reporting.create_mofa_plot') as mock_create_plot:

            mock_fig = MagicMock()
            mock_fig.to_html.return_value = "<div>MOFA Plot</div>"
            mock_create_plot.return_value = mock_fig

            generate_report(config)

            mock_create_plot.assert_called_once()
            mock_file.assert_called()

    @patch('src.omiverse.reporting.Path')
    @patch('src.omiverse.reporting.logger')
    @patch('pandas.read_csv')
    def test_generate_report_with_gnn(self, mock_read_csv, mock_logger, mock_path):
        # Mock results directory and files
        mock_results_dir = MagicMock()
        mock_path.return_value = mock_results_dir
        mock_results_dir.mkdir = MagicMock()
        mock_results_dir.glob.return_value = [MagicMock()]

        # Mock GNN embeddings DataFrame
        mock_df = pd.DataFrame({
            'emb_0': [1.0, 2.0],
            'emb_1': [3.0, 4.0],
            'node_label': ['Gene', 'Protein']
        })
        mock_read_csv.return_value = mock_df

        config = {"project_name": "test"}

        with patch('builtins.open', mock_open()) as mock_file, \
             patch('src.omiverse.reporting.create_gnn_embeddings_plot') as mock_create_plot:

            mock_fig = MagicMock()
            mock_fig.to_html.return_value = "<div>GNN Plot</div>"
            mock_create_plot.return_value = mock_fig

            generate_report(config)

            mock_create_plot.assert_called_once_with(mock_df)


class TestCreateMofaPlot:
    def test_create_mofa_plot(self):
        factors = np.random.rand(10, 5)
        fig = create_mofa_plot(factors)

        assert isinstance(fig, go.Figure)
        assert len(fig.data) == 2  # Heatmap and bar chart

    def test_create_mofa_plot_empty(self):
        factors = np.array([]).reshape(0, 0)
        fig = create_mofa_plot(factors)

        assert isinstance(fig, go.Figure)


class TestCreateDiabloPlaceholder:
    def test_create_diablo_placeholder(self):
        fig = create_diablo_placeholder()

        assert isinstance(fig, go.Figure)
        assert len(fig.data) == 1  # Should have annotation


class TestCreateGnnEmbeddingsPlot:
    def test_create_gnn_embeddings_plot_2d(self):
        df = pd.DataFrame({
            'emb_0': [1.0, 2.0, 3.0],
            'emb_1': [4.0, 5.0, 6.0],
            'node_label': ['Gene', 'Protein', 'Metabolite']
        })

        fig = create_gnn_embeddings_plot(df)

        assert isinstance(fig, go.Figure)
        assert fig.data[0].type == 'scatter'

    def test_create_gnn_embeddings_plot_insufficient_dims(self):
        df = pd.DataFrame({
            'node_label': ['Gene', 'Protein']
        })

        fig = create_gnn_embeddings_plot(df)

        assert isinstance(fig, go.Figure)
        assert len(fig.data) == 1  # Should have annotation


class TestCreateCausalGraphPlaceholder:
    def test_create_causal_graph_placeholder(self):
        fig = create_causal_graph_placeholder()

        assert isinstance(fig, go.Figure)
        assert len(fig.data) == 1  # Should have annotation


class TestCreateReproducibilityManifest:
    @patch('src.omiverse.reporting.importlib.metadata.version')
    @patch('src.omiverse.reporting.pd.Timestamp')
    def test_create_reproducibility_manifest(self, mock_timestamp, mock_version):
        mock_timestamp.now.return_value.isoformat.return_value = "2023-01-01T00:00:00"
        mock_version.side_effect = lambda pkg: {
            "omiverse": "1.0.0",
            "plotly": "5.0.0",
            "pandas": "1.5.0"
        }.get(pkg, "Not installed")

        config = {
            "project_name": "Test Project",
            "version": "1.0"
        }

        manifest = create_reproducibility_manifest(config)

        assert manifest["project_name"] == "Test Project"
        assert manifest["timestamp"] == "2023-01-01T00:00:00"
        assert manifest["config"] == config
        assert "omiverse" in manifest["package_versions"]
        assert manifest["package_versions"]["omiverse"] == "1.0.0"

    @patch('src.omiverse.reporting.importlib.metadata.version')
    @patch('src.omiverse.reporting.pd.Timestamp')
    def test_create_reproducibility_manifest_missing_package(self, mock_timestamp, mock_version):
        mock_timestamp.now.return_value.isoformat.return_value = "2023-01-01T00:00:00"
        from importlib.metadata import PackageNotFoundError
        mock_version.side_effect = PackageNotFoundError("Package not found")

        config = {"project_name": "Test"}

        manifest = create_reproducibility_manifest(config)

        assert manifest["package_versions"]["omiverse"] == "Not installed"


@patch('src.omiverse.reporting.Flask')
@patch('src.omiverse.reporting.threading.Thread')
@patch('src.omiverse.reporting.logger')
def test_serve_report(mock_logger, mock_thread, mock_flask):
    mock_app = MagicMock()
    mock_flask.return_value = mock_app

    mock_server_thread = MagicMock()
    mock_thread.return_value = mock_server_thread

    serve_report(port=8080)

    mock_flask.assert_called_once()
    mock_app.route.assert_called()
    mock_thread.assert_called_once()
    call_args = mock_thread.call_args
    assert 'app.run' in str(call_args[1]['target'])
    assert call_args[1]['kwargs'] == {'host': '0.0.0.0', 'port': 8080, 'debug': False}


@patch('src.omiverse.reporting.Path')
@patch('src.omiverse.reporting.logger')
def test_generate_report_creates_directory(self, mock_logger, mock_path):
    mock_results_dir = MagicMock()
    mock_path.return_value = mock_results_dir
    mock_results_dir.__truediv__ = MagicMock()

    config = {}

    with patch('builtins.open', mock_open()):
        generate_report(config)

    mock_results_dir.mkdir.assert_called_once_with(exist_ok=True)


@patch('src.omiverse.reporting.Path')
@patch('src.omiverse.reporting.logger')
def test_generate_report_writes_html_structure(self, mock_logger, mock_path):
    mock_results_dir = MagicMock()
    mock_path.return_value = mock_results_dir
    mock_results_dir.mkdir = MagicMock()
    mock_report_path = MagicMock()
    mock_results_dir.__truediv__.return_value = mock_report_path

    config = {"project_name": "Test Project"}

    with patch('builtins.open', mock_open()) as mock_file:
        generate_report(config)

    # Verify file was opened for writing
    mock_file.assert_called_with(mock_report_path, 'w')

    # Verify the write call includes expected HTML structure
    write_calls = mock_file().write.call_args_list
    html_content = ''.join(call[0][0] for call in write_calls)

    assert "<!DOCTYPE html>" in html_content
    assert "<title>Omiverse Multi-Omic Analysis Report</title>" in html_content
    assert "Test Project" in html_content
    assert "</html>" in html_content