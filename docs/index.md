# Omiverse CLI API Documentation

Welcome to the comprehensive API documentation for the Omiverse CLI, a graph-native multi-omics data analysis and integration tool.

## Overview

Omiverse CLI provides a command-line interface for multi-omics data integration and analysis using graph databases (Neo4j) and graph neural networks (GNNs). This documentation covers all public APIs and modules.

## Architecture

The Omiverse CLI is organized into several key modules:

- **CLI Module** (`omiverse.cli`): Command-line interface and user interaction
- **Configuration Module** (`omiverse.config`): YAML-based declarative configuration management
- **Logger Module** (`omiverse.logger`): Structured logging with JSON formatting support
- **Data Ingestion Module** (`omiverse.data_ingestion`): Multi-format data parsing and harmonization
- **Analysis Module** (`omiverse.analysis`): Orchestration of various multi-omics analysis methods
- **GNN Analysis Module** (`omiverse.gnn_analysis`): Graph neural network operations
- **Graph Database Module** (`omiverse.graph_db`): Neo4j integration and graph operations
- **Reporting Module** (`omiverse.reporting`): Interactive visualization and reporting

## Getting Started

### Installation

```bash
pip install -e .
```

### Basic Usage

```bash
# Initialize a new project
omiverse init my_project

# Import data
omiverse import data.csv --type rna_seq --patient patient_001

# Run analysis
omiverse run mofa

# Generate report
omiverse explore --serve
```

## API Reference

Navigate through the API reference sections to explore detailed documentation for each module, including function signatures, parameters, return values, and usage examples.

## Support

For issues, feature requests, or questions, please visit our [GitHub repository](https://github.com/your-org/omiverse).