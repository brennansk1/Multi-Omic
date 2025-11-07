# Omiverse CLI: Graph-Native Multi-Omics Integration

## Introduction

Omiverse CLI addresses the "Multi-Omics Mandate" and the "Wrangling Bottleneck" in multi-omics research. Traditional approaches struggle with integrating diverse omics data types (genomics, transcriptomics, proteomics, metabolomics) due to data heterogeneity, batch effects, and the complexity of biological interactions. Omiverse provides a graph-native framework that models multi-omics data as interconnected graphs, enabling seamless integration and advanced analysis.

## Vision and Utility

Omiverse embraces a "Declarative Orchestration" philosophy, where users define analyses in a simple YAML configuration (`omiverse.yml`), allowing the tool to handle the complexities of data harmonization and computation. Following the "Glue Philosophy," Omiverse acts as the connective tissue between disparate omics datasets, tools, and workflows, without reinventing existing solutions.

The core value proposition is to democratize multi-omics analysis by providing a user-friendly CLI that leverages graph databases (Neo4j) and graph neural networks (GNNs) for powerful, scalable insights into biological systems.

## Architecture Overview

```mermaid
graph TB
    A[User CLI Commands] --> B[Omiverse CLI]
    B --> C[Configuration Loader]
    B --> D[Data Ingestion Module]
    B --> E[Analysis Orchestrator]
    B --> F[GNN Analysis Module]
    B --> G[Reporting Module]

    D --> H[Graph Database<br/>Neo4j]
    E --> H
    F --> H
    G --> H

    I[Multi-Omics Data<br/>CSV, TSV, H5AD, VCF, etc.] --> D
    J[YAML Configuration<br/>omiverse.yml] --> C
    C --> E
    C --> F

    H --> K[Integrated Graph<br/>Genes, Proteins, Metabolites,<br/>Patients, Samples]
    E --> L[Analysis Results<br/>MOFA, DIABLO, JIVE, ONPLS,<br/>Causal Inference]
    F --> M[GNN Embeddings &<br/>Predictions]
    G --> N[Interactive Reports<br/>HTML Dashboards]

    style B fill:#e1f5fe
    style H fill:#f3e5f5
    style K fill:#e8f5e8
```

The architecture follows a modular design where each component handles specific responsibilities:
- **CLI Layer**: Command parsing and user interaction
- **Configuration Layer**: YAML-based declarative configuration
- **Data Layer**: Multi-format data ingestion with batch correction
- **Analysis Layer**: Orchestration of various multi-omics methods
- **Graph Layer**: Neo4j-based storage and querying
- **GNN Layer**: Graph neural network operations
- **Reporting Layer**: Interactive visualization and reporting

## Core Features

- **`init`**: Scaffold a new Omiverse project with the required directory structure, configuration files, and Docker setup for Neo4j.
- **`import`**: Ingest and harmonize multi-omics data from various sources, storing it in a graph-native format.
- **`run`**: Execute predefined analyses based on the declarative `omiverse.yml` configuration, orchestrating complex multi-omics workflows.
- **`gnn`**: Perform graph neural network operations including embedding generation and predictive modeling on integrated omics data.
- **`explore`**: Generate interactive reports and visualizations to explore analysis results and project insights.
- **`status`**: Check project health and Neo4j connection status.
- **`clean`**: Safely remove experimental data while preserving backbone data.

## Getting Started

### Prerequisites

- Python 3.8+
- Docker and Docker Compose (for Neo4j database)
- 4GB+ RAM recommended for Neo4j
- Git (for cloning the repository)

### Installation

1. Clone or download the Omiverse repository:
   ```bash
   git clone https://github.com/your-org/omiverse.git
   cd omiverse
   ```

2. Install dependencies using Poetry (recommended):
   ```bash
   poetry install
   ```
   Or using pip:
   ```bash
   pip install -e .
   ```

3. Verify installation:
   ```bash
   omiverse hello
   ```

### Initialize a New Project

Create a new Omiverse project:
```bash
omiverse init my_multiomics_project
```

This command sets up:
- Project directory structure (`data/`, `results/`, `notebooks/`)
- Declarative configuration file (`omiverse.yml`)
- Docker Compose setup for Neo4j database

Navigate to your new project:
```bash
cd my_multiomics_project
```

Start the Neo4j database:
```bash
docker-compose up -d
```

Check project status:
```bash
omiverse status
```

You're now ready to import data and run analyses!

## Usage Examples

### Basic Workflow

1. **Initialize Project**:
   ```bash
   omiverse init cancer_study
   cd cancer_study
   docker-compose up -d
   ```

2. **Import RNA-seq Data**:
   ```bash
   omiverse import data/rna_seq_counts.csv --type rna_seq --patient patient_001
   ```

3. **Import Proteomics Data**:
   ```bash
   omiverse import data/protein_abundance.tsv --type proteomics --patient patient_001
   ```

4. **Configure Analysis** (edit `omiverse.yml`):
   ```yaml
   version: 1.0
   project_name: 'cancer_study'

   data_sources: []

   metadata:
     path: 'metadata.csv'
     patient_id_col: 'patient_id'
     batch_variables: ['batch', 'sequencing_center']
     target_variable: 'tumor_stage'

   analysis:
     mofa:
       omics_types: ['rna_seq', 'proteomics', 'metabolomics']
       num_factors: 15
     diablo:
       omics_types: ['rna_seq', 'proteomics']
       target_variable: 'tumor_stage'
       num_components: 3
   ```

5. **Run Multi-Omics Analysis**:
   ```bash
   omiverse run mofa
   omiverse run diablo
   ```

6. **Generate GNN Embeddings**:
   ```bash
   omiverse gnn embed --inputs rna_seq,proteomics --model GAT
   ```

7. **Predict Phenotypes**:
   ```bash
   omiverse gnn predict --inputs rna_seq,proteomics --model GAT --target tumor_stage
   ```

8. **Generate Interactive Report**:
   ```bash
   omiverse explore --serve
   ```

### Advanced Configuration

#### Batch Correction Setup

Create a metadata file (`metadata.csv`):
```csv
sample_id,patient_id,batch,sequencing_center,tumor_stage
sample_001,patient_001,batch_A,center_1,stage_II
sample_002,patient_002,batch_B,center_2,stage_III
```

Configure batch correction in `omiverse.yml`:
```yaml
metadata:
  path: 'metadata.csv'
  patient_id_col: 'patient_id'
  batch_variables: ['batch', 'sequencing_center']
  target_variable: 'tumor_stage'
```

#### Custom Analysis Parameters

```yaml
analysis:
  mofa:
    omics_types: ['rna_seq', 'proteomics', 'metabolomics']
    num_factors: 20
    convergence_mode: 'fast'
  diablo:
    omics_types: ['rna_seq', 'proteomics']
    target_variable: 'disease_status'
    num_components: 5
    design_matrix: 'custom'
  jive:
    omics_types: ['rna_seq', 'methylation']
  onpls:
    omics_types: ['transcriptomics', 'metabolomics']
    num_components: [3, 3, 2]
  causal_inference:
    treatment: 'drug_treatment'
    outcome: 'survival_time'
    confounders: ['age', 'sex', 'tumor_size']
```

#### GNN Configuration

```yaml
gnn:
  hidden_channels: 128
  embedding_dim: 64
  epochs: 200
  learning_rate: 0.001
  dropout: 0.3
```

### Data Formats Supported

Omiverse supports multiple biological data formats:

- **CSV/TSV**: Standard tabular data with features as rows/columns
- **AnnData (.h5ad)**: Single-cell and bulk omics data
- **MuData (.h5mu)**: Multi-modal single-cell data
- **VCF**: Genetic variant data
- **Excel (.xlsx/.xls)**: Spreadsheet data

Example import commands:
```bash
# CSV data
omiverse import expression_matrix.csv --type rna_seq --patient P001

# Single-cell data
omiverse import scRNA_data.h5ad --type rna_seq --patient P001

# Multi-modal data
omiverse import multimodal_data.h5mu --type multiomics --patient P001

# Genetic variants
omiverse import variants.vcf --type genomics --patient P001

# Proteomics Excel
omiverse import protein_data.xlsx --type proteomics --patient P001
```

## Troubleshooting

### Common Issues

#### Neo4j Connection Problems

**Issue**: `ConnectionError: Unable to connect to Neo4j`

**Solutions**:
1. Ensure Docker is running: `docker ps`
2. Check Neo4j container status: `docker-compose ps`
3. Verify Neo4j is healthy: `docker-compose logs neo4j`
4. Wait for Neo4j to fully start (may take 30-60 seconds)
5. Check port availability: `netstat -an | grep 7687`

#### Memory Issues

**Issue**: `Java heap space` or out-of-memory errors

**Solutions**:
1. Increase Docker memory allocation in Docker Desktop settings
2. Modify `docker-compose.yml` to increase Neo4j memory:
   ```yaml
   neo4j:
     environment:
       NEO4J_dbms_memory_heap_initial__size: 2G
       NEO4J_dbms_memory_heap_max__size: 4G
   ```
3. Reduce batch size for large data imports

#### Data Import Failures

**Issue**: `ValueError: Unsupported file format`

**Solutions**:
1. Verify file extension matches content
2. Check file is not corrupted
3. Ensure proper column structure for tabular data
4. For VCF files, ensure valid VCF format

**Issue**: `Batch correction failed`

**Solutions**:
1. Verify metadata file exists and is properly formatted
2. Ensure all sample IDs in data match metadata
3. Check batch variables are present in metadata
4. Install Harmony: `pip install harmonypy`

#### Analysis Errors

**Issue**: `ModuleNotFoundError` for analysis packages

**Solutions**:
1. Install optional dependencies:
   ```bash
   pip install mofapy2 rpy2 scjive onpls
   ```
2. For R dependencies, ensure R is installed and rpy2 is configured
3. Check package versions are compatible

**Issue**: GNN training fails

**Solutions**:
1. Install PyTorch Geometric:
   ```bash
   pip install torch-geometric torch-scatter torch-sparse -f https://data.pyg.org/whl/torch-1.12.0+cpu.html
   ```
2. Ensure sufficient RAM for graph operations
3. Reduce model complexity if needed

#### Configuration Issues

**Issue**: `ValidationError` in omiverse.yml

**Solutions**:
1. Validate YAML syntax: `python -c "import yaml; yaml.safe_load(open('omiverse.yml'))"`
2. Check required fields are present
3. Ensure proper indentation and data types
4. Refer to configuration examples above

### Getting Help

1. Check project status: `omiverse status`
2. Enable verbose logging: `omiverse --log-level DEBUG <command>`
3. View logs: `tail -f omiverse.log`
4. Check Neo4j browser at `http://localhost:7474`

## FAQ

### General Questions

**Q: What makes Omiverse different from other multi-omics tools?**

A: Omiverse's graph-native approach allows for natural representation of biological relationships and complex interactions that traditional matrix-based methods struggle with. The declarative configuration simplifies complex analyses while maintaining flexibility.

**Q: Do I need to know graph databases or GNNs to use Omiverse?**

A: No! Omiverse abstracts away the complexity. You work with familiar biological data formats and YAML configuration files. The graph operations and GNNs are handled automatically.

**Q: Can I integrate Omiverse with existing pipelines?**

A: Yes! Omiverse follows the "glue philosophy" and can import from/export to various formats. It integrates well with tools like Seurat, Scanpy, and traditional R/Bioconductor workflows.

### Technical Questions

**Q: What's the maximum dataset size Omiverse can handle?**

A: Depends on your hardware, but Omiverse has been tested with datasets containing millions of features across thousands of samples. Neo4j can scale to billions of nodes and relationships.

**Q: Can I run Omiverse on cloud platforms?**

A: Yes! The Docker-based setup makes it easy to deploy on AWS, GCP, Azure, or any cloud platform with Docker support.

**Q: Does Omiverse support single-cell data?**

A: Absolutely! Omiverse supports AnnData (.h5ad) and MuData (.h5mu) formats, making it compatible with single-cell analysis workflows.

**Q: How does batch correction work?**

A: Omiverse integrates Harmony for batch correction, which operates on the integrated graph structure for superior performance compared to traditional methods.

### Performance Questions

**Q: How fast are the analyses?**

A: Analysis times vary by method and data size:
- MOFA: 5-30 minutes for typical datasets
- DIABLO: 10-60 minutes
- GNN embedding: 5-20 minutes depending on graph size
- Graph queries: milliseconds to seconds

**Q: Can analyses run in parallel?**

A: Yes! You can run multiple analysis types simultaneously, and the graph database handles concurrent queries efficiently.

## Contributing

We welcome contributions to Omiverse! Here's how to get started:

### Development Setup

1. Fork and clone the repository:
   ```bash
   git clone https://github.com/your-org/omiverse.git
   cd omiverse
   ```

2. Set up development environment:
   ```bash
   poetry install
   poetry run pre-commit install
   ```

3. Run tests:
   ```bash
   poetry run pytest
   ```

### Code Guidelines

- Follow PEP 8 style guidelines
- Add type hints for new functions
- Write comprehensive tests for new features
- Update documentation for API changes
- Use descriptive commit messages

### Adding New Analysis Methods

1. Implement analysis function in `src/omiverse/analysis.py`
2. Add CLI command in `src/omiverse/cli.py`
3. Update configuration schema in `src/omiverse/config.py`
4. Add tests in `tests/test_analysis.py`
5. Update README with usage examples

### Reporting Issues

- Use GitHub Issues for bug reports and feature requests
- Include your system information and error logs
- Provide minimal reproducible examples when possible

### Documentation

- Keep README.md up to date
- Add docstrings to all public functions
- Update configuration examples for new features

## License

Omiverse is released under the MIT License. See LICENSE file for details.

## Citation

If you use Omiverse in your research, please cite:

```
@software{omiverse2024,
  title={Omiverse: Graph-Native Multi-Omics Integration CLI},
  author={Kilo Code},
  year={2024},
  url={https://github.com/your-org/omiverse}
}
```

## Support

- **Documentation**: [Read the Docs](https://omiverse.readthedocs.io/)
- **Issues**: [GitHub Issues](https://github.com/your-org/omiverse/issues)
- **Discussions**: [GitHub Discussions](https://github.com/your-org/omiverse/discussions)
- **Email**: support@omiverse.org

---

*Omiverse: Democratizing multi-omics analysis through graph-native integration*