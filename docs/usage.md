# Usage Examples

This section provides practical examples of using the Omiverse CLI API programmatically and through the command line.

## Command Line Usage

### Project Initialization

```bash
# Initialize a new Omiverse project
omiverse init cancer_study

# Navigate to project directory
cd cancer_study

# Start Neo4j database
docker-compose up -d

# Check project status
omiverse status
```

### Data Import

```bash
# Import RNA-seq data
omiverse import data/rna_seq_counts.csv --type rna_seq --patient patient_001

# Import proteomics data
omiverse import data/protein_abundance.tsv --type proteomics --patient patient_001

# Import single-cell RNA-seq data
omiverse import data/scRNA_data.h5ad --type rna_seq --patient patient_001

# Import genetic variants
omiverse import data/variants.vcf --type genomics --patient patient_001
```

### Analysis Execution

```bash
# Run MOFA analysis
omiverse run mofa

# Run DIABLO analysis
omiverse run diablo

# Run JIVE analysis
omiverse run jive

# Run ONPLS analysis
omiverse run onpls

# Run causal inference
omiverse run causal_inference
```

### GNN Operations

```bash
# Generate GNN embeddings
omiverse gnn embed --inputs rna_seq,proteomics --model GAT

# Run predictive modeling
omiverse gnn predict --inputs rna_seq,proteomics --model GAT --target tumor_stage
```

### Reporting

```bash
# Generate interactive report
omiverse explore --serve

# Clean experimental data (preserves backbone)
omiverse clean --confirm
```

## Programmatic Usage

### Basic Configuration Loading

```python
from omiverse.config import load_config

# Load configuration from omiverse.yml
config = load_config()
print(f"Project: {config['project_name']}")
```

### Data Ingestion

```python
from omiverse.data_ingestion import ingest_data
from pathlib import Path

# Ingest CSV data
file_path = Path("data/expression_matrix.csv")
result = ingest_data(
    file_path=file_path,
    omics_type="rna_seq",
    patient_id="patient_001",
    config=config
)
```

### Graph Database Operations

```python
from omiverse.graph_db import GraphDB

# Initialize database connection
db = GraphDB(uri="bolt://localhost:7687", user="neo4j", password="password")

# Query experimental data
query = """
MATCH (p:Patient {id: $patient_id})-[:HAS_SAMPLE]->(s:Sample)
-[:HAS_EXPRESSION]->(e:Expression)
RETURN p.id, s.id, e.gene, e.value
"""
results = db.query(query, parameters={"patient_id": "patient_001"})
```

### Analysis Execution

```python
import asyncio
from omiverse.analysis import orchestrate_analysis

# Run MOFA analysis
async def run_analysis():
    result = await orchestrate_analysis("mofa", config)
    print("MOFA analysis completed")

asyncio.run(run_analysis())
```

### GNN Operations

```python
import asyncio
from omiverse.gnn_analysis import run_gnn_embed

# Generate embeddings
async def generate_embeddings():
    embeddings = await run_gnn_embed(
        inputs=["rna_seq", "proteomics"],
        model="GAT",
        config=config
    )
    print(f"Generated embeddings shape: {embeddings.shape}")

asyncio.run(generate_embeddings())
```

### Logging Setup

```python
from omiverse.logger import setup_logging

# Configure structured logging
logger = setup_logging(
    log_level="INFO",
    log_file="omiverse.log",
    structured=True
)

logger.info("Analysis started", extra={"analysis_type": "mofa"})
```

### Report Generation

```python
from omiverse.reporting import generate_report

# Generate HTML report
report_path = generate_report(config)
print(f"Report generated at: {report_path}")
```

## Configuration Examples

### Basic omiverse.yml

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

### Advanced Configuration

```yaml
version: 1.0
project_name: 'multi_cancer_study'

data_sources:
  - type: 'api'
    url: 'https://api.example.com/data'
    format: 'json'

metadata:
  path: 'metadata.csv'
  patient_id_col: 'patient_id'
  batch_variables: ['batch', 'center', 'platform']
  target_variable: 'cancer_type'

analysis:
  mofa:
    omics_types: ['rna_seq', 'proteomics', 'metabolomics', 'methylation']
    num_factors: 20
    convergence_mode: 'fast'
  diablo:
    omics_types: ['rna_seq', 'proteomics']
    target_variable: 'cancer_type'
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

gnn:
  hidden_channels: 128
  embedding_dim: 64
  epochs: 200
  learning_rate: 0.001
  dropout: 0.3
```

## Error Handling

```python
from omiverse.graph_db import GraphDB
from omiverse.logger import setup_logging

logger = setup_logging()

try:
    db = GraphDB()
    # Perform database operations
    results = db.query("MATCH (n) RETURN count(n) as node_count")
except Exception as e:
    logger.error(f"Database operation failed: {e}")
    raise
```

## Best Practices

1. **Always check project status** before running analyses
2. **Use structured logging** for better debugging
3. **Validate configuration** before starting long-running processes
4. **Monitor memory usage** during GNN operations
5. **Backup data** before running destructive operations
6. **Use batch processing** for large datasets
7. **Configure appropriate timeouts** for long-running analyses