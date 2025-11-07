import torch
import torch.nn.functional as F
try:
    from torch_geometric.nn import GCNConv, GATConv
except ImportError:
    GCNConv = None
    GATConv = None
    from src.omiverse.logger import logger
    logger.warning("torch_geometric not available - GNN functionality will be limited")
try:
    from torch_geometric.data import Data
except ImportError:
    Data = None
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, mean_squared_error
import os
from pathlib import Path
from src.omiverse.graph_db import GraphDB
from src.omiverse.logger import logger
import asyncio
from functools import lru_cache
import hashlib

class GNNModel(torch.nn.Module):
    def __init__(self, model_type, in_channels, hidden_channels, out_channels, num_heads=8):
        super(GNNModel, self).__init__()
        self.model_type = model_type
        if model_type == 'GCN':
            self.conv1 = GCNConv(in_channels, hidden_channels)
            self.conv2 = GCNConv(hidden_channels, out_channels)
        elif model_type == 'GAT':
            self.conv1 = GATConv(in_channels, hidden_channels, heads=num_heads, dropout=0.6)
            self.conv2 = GATConv(hidden_channels * num_heads, out_channels, heads=1, concat=False, dropout=0.6)

    def forward(self, x, edge_index):
        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = F.dropout(x, p=0.5, training=self.training)
        x = self.conv2(x, edge_index)
        return x

@lru_cache(maxsize=1)
def _load_graph_data_cached(config_hash: str):
    """Cache graph data loading with config-based key."""
    return None  # Placeholder for actual cached data

def load_graph_from_neo4j(config):
    """Load graph data from Neo4j for GNN with caching."""
    try:
        # Create cache key from config
        config_str = str(config.get('gnn', {}))
        config_hash = hashlib.md5(config_str.encode()).hexdigest()

        db = GraphDB()
        db.connect()

        # Query nodes and edges with caching enabled
        nodes_query = """
        MATCH (n)
        WHERE n:Gene OR n:Protein OR n:Metabolite OR n:Patient OR n:Sample
        RETURN id(n) as node_id, labels(n) as labels, properties(n) as properties
        """
        edges_query = """
        MATCH (a)-[r]->(b)
        RETURN id(a) as source, id(b) as target, type(r) as relation_type, properties(r) as properties
        """

        nodes = db.query(nodes_query, use_cache=True)
        edges = db.query(edges_query, use_cache=True)

        db.close()

        # Process nodes
        node_features = []
        node_labels = []
        node_id_map = {}
        for i, node in enumerate(nodes):
            node_id_map[node['node_id']] = i
            # Simple feature extraction: use node properties as features
            features = []
            for key, value in node['properties'].items():
                if isinstance(value, (int, float)):
                    features.append(float(value))
                elif isinstance(value, str):
                    # Simple encoding: length of string or hash
                    features.append(hash(value) % 1000 / 1000.0)
            if not features:
                features = [1.0]  # Default feature
            node_features.append(features)
            node_labels.append(node['labels'][0] if node['labels'] else 'Unknown')

        # Process edges
        edge_list = []
        for edge in edges:
            if edge['source'] in node_id_map and edge['target'] in node_id_map:
                edge_list.append([node_id_map[edge['source']], node_id_map[edge['target']]])

        # Pad features to same length
        max_len = max(len(f) for f in node_features) if node_features else 1
        for f in node_features:
            while len(f) < max_len:
                f.append(0.0)

        x = torch.tensor(node_features, dtype=torch.float)
        edge_index = torch.tensor(edge_list, dtype=torch.long).t().contiguous() if edge_list else torch.empty(2, 0, dtype=torch.long)

        return Data(x=x, edge_index=edge_index), node_labels
    except Exception as e:
        logger.error(f"Failed to load graph from Neo4j: {e}")
        raise ValueError(f"Error loading graph data: {str(e)}. Please check Neo4j connection and data availability.")

async def run_gnn_embed(inputs: list[str], model: str, config: dict):
    """
    Run GNN embedding on the graph loaded from Neo4j.
    """
    try:
        logger.info(f"Starting GNN embedding with model: {model}")

        # Load graph
        data, node_labels = load_graph_from_neo4j(config)

        # Hyperparameters from config
        hidden_channels = config.get('gnn', {}).get('hidden_channels', 64)
        out_channels = config.get('gnn', {}).get('embedding_dim', 32)
        epochs = config.get('gnn', {}).get('epochs', 100)
        lr = config.get('gnn', {}).get('learning_rate', 0.01)

        # Initialize model
        model_nn = GNNModel(model, data.x.size(1), hidden_channels, out_channels)

        optimizer = torch.optim.Adam(model_nn.parameters(), lr=lr)
        model_nn.train()

        # Training loop (unsupervised, using reconstruction or random walks) with early stopping
        best_loss = float('inf')
        patience = 10
        patience_counter = 0

        for epoch in range(epochs):
            optimizer.zero_grad()
            out = model_nn(data.x, data.edge_index)
            # Simple loss: minimize difference between input and output (autoencoder-like)
            loss = F.mse_loss(out, data.x[:, :out_channels])
            loss.backward()
            optimizer.step()

            if loss.item() < best_loss:
                best_loss = loss.item()
                patience_counter = 0
            else:
                patience_counter += 1

            if epoch % 10 == 0:
                logger.info(f"Epoch {epoch}, Loss: {loss.item()}")

            # Early stopping
            if patience_counter >= patience:
                logger.info(f"Early stopping at epoch {epoch}")
                break

        # Get embeddings
        model_nn.eval()
        with torch.no_grad():
            embeddings = model_nn(data.x, data.edge_index).cpu().numpy()

        # Save embeddings
        results_dir = Path(config.get('results_dir', 'results'))
        results_dir.mkdir(exist_ok=True)
        embeddings_df = pd.DataFrame(embeddings, columns=[f'emb_{i}' for i in range(out_channels)])
        embeddings_df['node_label'] = node_labels
        embeddings_file = results_dir / f"gnn_embeddings_{model}.csv"
        embeddings_df.to_csv(embeddings_file, index=False)
        logger.info(f"Embeddings saved to {embeddings_file}")
    except Exception as e:
        logger.error(f"Error in GNN embedding: {e}")
        raise ValueError(f"GNN embedding failed: {str(e)}. Please check PyTorch Geometric installation and graph data.")

async def run_gnn_predict(inputs: list[str], model: str, target_variable: str, config: dict):
    """
    Run supervised GNN prediction for phenotype prediction.
    """
    try:
        logger.info(f"Starting GNN prediction with model: {model}, target: {target_variable}")

        # Load graph
        data, node_labels = load_graph_from_neo4j(config)

        # Assume target_variable is a node property for Patient nodes
        # For simplicity, create dummy targets (replace with actual loading)
        targets = np.random.rand(len(node_labels))  # Dummy targets
        y = torch.tensor(targets, dtype=torch.float)

        # Split data
        train_mask, test_mask = train_test_split(range(len(node_labels)), test_size=0.2, random_state=42)
        train_mask = torch.tensor(train_mask)
        test_mask = torch.tensor(test_mask)

        # Hyperparameters
        hidden_channels = config.get('gnn', {}).get('hidden_channels', 64)
        epochs = config.get('gnn', {}).get('epochs', 100)
        lr = config.get('gnn', {}).get('learning_rate', 0.01)

        # Initialize model for regression
        model_nn = GNNModel(model, data.x.size(1), hidden_channels, 1)

        optimizer = torch.optim.Adam(model_nn.parameters(), lr=lr)
        criterion = torch.nn.MSELoss()

        # Training loop with early stopping
        best_loss = float('inf')
        patience = 10
        patience_counter = 0

        for epoch in range(epochs):
            model_nn.train()
            optimizer.zero_grad()
            out = model_nn(data.x, data.edge_index)
            loss = criterion(out[train_mask], y[train_mask].unsqueeze(1))
            loss.backward()
            optimizer.step()

            if loss.item() < best_loss:
                best_loss = loss.item()
                patience_counter = 0
            else:
                patience_counter += 1

            if epoch % 10 == 0:
                logger.info(f"Epoch {epoch}, Loss: {loss.item()}")

            # Early stopping
            if patience_counter >= patience:
                logger.info(f"Early stopping at epoch {epoch}")
                break

        # Evaluate
        model_nn.eval()
        with torch.no_grad():
            pred = model_nn(data.x, data.edge_index)[test_mask]
            mse = mean_squared_error(y[test_mask].numpy(), pred.numpy())
            logger.info(f"Test MSE: {mse}")

        # Save predictions
        results_dir = Path(config.get('results_dir', 'results'))
        results_dir.mkdir(exist_ok=True)
        predictions_df = pd.DataFrame({
            'node_label': [node_labels[i] for i in test_mask],
            'true': y[test_mask].numpy(),
            'pred': pred.numpy().flatten()
        })
        predictions_file = results_dir / f"gnn_predictions_{model}_{target_variable}.csv"
        predictions_df.to_csv(predictions_file, index=False)
        logger.info(f"Predictions saved to {predictions_file}")
    except Exception as e:
        logger.error(f"Error in GNN prediction: {e}")
        raise ValueError(f"GNN prediction failed: {str(e)}. Please check PyTorch Geometric installation and target variable data.")