import pytest
import torch
import numpy as np
import pandas as pd
from pathlib import Path
from unittest.mock import patch, MagicMock
from src.omiverse.gnn_analysis import GNNModel, load_graph_from_neo4j, run_gnn_embed, run_gnn_predict


class TestGNNModel:
    def test_gnn_model_gcn(self):
        model = GNNModel('GCN', 10, 16, 2)
        assert isinstance(model.conv1, torch.nn.Module)
        assert isinstance(model.conv2, torch.nn.Module)
        assert model.model_type == 'GCN'

    def test_gnn_model_gat(self):
        model = GNNModel('GAT', 10, 16, 2, num_heads=4)
        assert isinstance(model.conv1, torch.nn.Module)
        assert isinstance(model.conv2, torch.nn.Module)
        assert model.model_type == 'GAT'

    def test_forward_gcn(self):
        model = GNNModel('GCN', 10, 16, 2)
        x = torch.randn(5, 10)
        edge_index = torch.tensor([[0, 1, 1, 2], [1, 0, 2, 1]], dtype=torch.long)
        output = model(x, edge_index)
        assert output.shape == (5, 2)

    def test_forward_gat(self):
        model = GNNModel('GAT', 10, 16, 2, num_heads=4)
        x = torch.randn(5, 10)
        edge_index = torch.tensor([[0, 1, 1, 2], [1, 0, 2, 1]], dtype=torch.long)
        output = model(x, edge_index)
        assert output.shape == (5, 2)


@patch('src.omiverse.gnn_analysis.GraphDB')
def test_load_graph_from_neo4j(mock_graph_db):
    mock_db_instance = MagicMock()
    mock_graph_db.return_value = mock_db_instance

    # Mock query results
    mock_db_instance.query.side_effect = [
        [  # nodes
            {'node_id': 1, 'labels': ['Gene'], 'properties': {'name': 'Gene1', 'id': 'ENSG001'}},
            {'node_id': 2, 'labels': ['Patient'], 'properties': {'name': 'Patient1', 'id': 'P1'}}
        ],
        [  # edges
            {'source': 1, 'target': 2, 'relation_type': 'EXPRESSED_IN', 'properties': {}}
        ]
    ]

    data, node_labels = load_graph_from_neo4j({})

    assert data.x.shape[0] == 2  # 2 nodes
    assert data.edge_index.shape[1] == 1  # 1 edge
    assert len(node_labels) == 2
    assert node_labels == ['Gene', 'Patient']


@patch('src.omiverse.gnn_analysis.load_graph_from_neo4j')
@patch('src.omiverse.gnn_analysis.logger')
def test_run_gnn_embed(mock_logger, mock_load_graph):
    # Mock graph data
    mock_data = MagicMock()
    mock_data.x = torch.randn(10, 5)
    mock_data.edge_index = torch.tensor([[0, 1], [1, 0]], dtype=torch.long)
    mock_load_graph.return_value = (mock_data, ['Gene'] * 10)

    config = {
        'gnn': {
            'hidden_channels': 16,
            'embedding_dim': 8,
            'epochs': 5,
            'learning_rate': 0.01
        }
    }

    with patch('torch.optim.Adam'), \
         patch('torch.nn.functional.dropout'), \
         patch('torch.nn.functional.relu'), \
         patch('torch.nn.functional.mse_loss') as mock_loss, \
         patch('pandas.DataFrame.to_csv') as mock_to_csv:

        mock_loss.return_value = MagicMock()
        mock_loss.return_value.item.return_value = 0.5
        mock_loss.return_value.backward = MagicMock()

        run_gnn_embed(['rna_seq'], 'GCN', config)

        mock_load_graph.assert_called_once_with(config)
        mock_logger.info.assert_any_call("Embeddings saved to results/gnn_embeddings_GCN.csv")


@patch('src.omiverse.gnn_analysis.load_graph_from_neo4j')
@patch('src.omiverse.gnn_analysis.logger')
def test_run_gnn_predict(mock_logger, mock_load_graph):
    # Mock graph data
    mock_data = MagicMock()
    mock_data.x = torch.randn(10, 5)
    mock_data.edge_index = torch.tensor([[0, 1], [1, 0]], dtype=torch.long)
    mock_load_graph.return_value = (mock_data, ['Patient'] * 10)

    config = {
        'gnn': {
            'hidden_channels': 16,
            'epochs': 5,
            'learning_rate': 0.01
        }
    }

    with patch('sklearn.model_selection.train_test_split') as mock_split, \
         patch('torch.optim.Adam'), \
         patch('torch.nn.MSELoss') as mock_criterion, \
         patch('torch.nn.functional.dropout'), \
         patch('torch.nn.functional.relu'), \
         patch('pandas.DataFrame.to_csv') as mock_to_csv:

        mock_split.return_value = (np.arange(8), np.arange(8, 10))
        mock_criterion.return_value = MagicMock()
        mock_criterion.return_value.item.return_value = 0.3
        mock_criterion.return_value.backward = MagicMock()

        run_gnn_predict(['rna_seq'], 'GCN', 'survival', config)

        mock_load_graph.assert_called_once_with(config)
        mock_logger.info.assert_any_call("Predictions saved to results/gnn_predictions_GCN_survival.csv")


@patch('src.omiverse.gnn_analysis.load_graph_from_neo4j')
@patch('src.omiverse.gnn_analysis.logger')
def test_run_gnn_embed_custom_config(mock_logger, mock_load_graph):
    # Test with custom config values
    mock_data = MagicMock()
    mock_data.x = torch.randn(5, 3)
    mock_data.edge_index = torch.empty(2, 0, dtype=torch.long)
    mock_load_graph.return_value = (mock_data, ['Gene'] * 5)

    config = {
        'gnn': {
            'hidden_channels': 8,
            'embedding_dim': 4,
            'epochs': 2,
            'learning_rate': 0.001
        }
    }

    with patch('torch.optim.Adam') as mock_optimizer, \
         patch('torch.nn.functional.dropout'), \
         patch('torch.nn.functional.relu'), \
         patch('torch.nn.functional.mse_loss') as mock_loss, \
         patch('pandas.DataFrame.to_csv'):

        mock_loss.return_value = MagicMock()
        mock_loss.return_value.item.return_value = 0.1
        mock_loss.return_value.backward = MagicMock()

        run_gnn_embed(['rna_seq'], 'GAT', config)

        # Verify optimizer was created with correct learning rate
        mock_optimizer.assert_called_once()
        call_args = mock_optimizer.call_args
        assert call_args[1]['lr'] == 0.001


@patch('src.omiverse.gnn_analysis.load_graph_from_neo4j')
@patch('src.omiverse.gnn_analysis.logger')
def test_run_gnn_predict_no_targets(mock_logger, mock_load_graph):
    # Test prediction without proper target setup (should still run but with dummy targets)
    mock_data = MagicMock()
    mock_data.x = torch.randn(5, 3)
    mock_data.edge_index = torch.empty(2, 0, dtype=torch.long)
    mock_load_graph.return_value = (mock_data, ['Patient'] * 5)

    config = {}

    with patch('sklearn.model_selection.train_test_split') as mock_split, \
         patch('torch.optim.Adam'), \
         patch('torch.nn.MSELoss') as mock_criterion, \
         patch('torch.nn.functional.dropout'), \
         patch('torch.nn.functional.relu'), \
         patch('pandas.DataFrame.to_csv'):

        mock_split.return_value = (np.arange(4), np.arange(4, 5))
        mock_criterion.return_value = MagicMock()
        mock_criterion.return_value.item.return_value = 0.2
        mock_criterion.return_value.backward = MagicMock()

        run_gnn_predict(['rna_seq'], 'GCN', 'outcome', config)

        # Should complete without errors despite dummy targets
        mock_logger.info.assert_any_call("Starting GNN prediction with model: GCN, target: outcome")


def test_gnn_model_training_modes():
    """Test that models can be set to training/eval modes"""
    model = GNNModel('GCN', 5, 8, 2)

    # Test training mode
    model.train()
    assert model.training == True

    # Test eval mode
    model.eval()
    assert model.training == False


@patch('src.omiverse.gnn_analysis.Path')
@patch('src.omiverse.gnn_analysis.load_graph_from_neo4j')
@patch('src.omiverse.gnn_analysis.logger')
def test_run_gnn_embed_results_dir_creation(mock_logger, mock_load_graph, mock_path):
    # Test that results directory is created
    mock_data = MagicMock()
    mock_data.x = torch.randn(3, 2)
    mock_data.edge_index = torch.empty(2, 0, dtype=torch.long)
    mock_load_graph.return_value = (mock_data, ['Gene'] * 3)

    mock_results_dir = MagicMock()
    mock_path.return_value = mock_results_dir

    config = {'results_dir': 'custom_results'}

    with patch('torch.optim.Adam'), \
         patch('torch.nn.functional.dropout'), \
         patch('torch.nn.functional.relu'), \
         patch('torch.nn.functional.mse_loss') as mock_loss, \
         patch('pandas.DataFrame.to_csv'):

        mock_loss.return_value = MagicMock()
        mock_loss.return_value.item.return_value = 0.0
        mock_loss.return_value.backward = MagicMock()

        run_gnn_embed(['rna_seq'], 'GCN', config)

        mock_results_dir.mkdir.assert_called_once_with(exist_ok=True)