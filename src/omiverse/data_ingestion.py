from pathlib import Path
import pandas as pd
from src.omiverse.graph_db import GraphDB
from src.omiverse.logger import logger
from src.omiverse.security import sanitize_file_path, validate_omics_type, validate_patient_id
import anndata as ad
import mudata as md
try:
    import pysam
except ImportError:
    pysam = None
    logger.warning("pysam not available - VCF parsing will be limited")

try:
    import cyvcf2
except ImportError:
    cyvcf2 = None
    logger.warning("cyvcf2 not available - VCF parsing will be limited")
import openpyxl
try:
    import harmonypy
except ImportError:
    harmonypy = None
    logger.warning("harmonypy not available - batch correction will be skipped")
import datetime
import uuid
import hashlib
from typing import Dict, Any, Optional


class FAIRProvenanceTracker:
    """Tracks provenance information for FAIR compliance."""

    def __init__(self):
        self.provenance_data = {}

    def create_provenance_record(self, file_path: Path, omics_type: str, patient_id: str) -> str:
        """Create a provenance record for data ingestion."""
        # Validate inputs
        sanitized_path = sanitize_file_path(file_path)
        validated_omics_type = validate_omics_type(omics_type)
        validated_patient_id = validate_patient_id(patient_id)

        record_id = str(uuid.uuid4())
        timestamp = datetime.datetime.now(datetime.timezone.utc).isoformat()

        # Calculate file hash for integrity
        file_hash = self._calculate_file_hash(sanitized_path)

        record = {
            'id': record_id,
            'timestamp': timestamp,
            'file_path': str(sanitized_path),
            'file_hash': file_hash,
            'omics_type': validated_omics_type,
            'patient_id': validated_patient_id,
            'transformations': [],
            'data_lineage': []
        }

        self.provenance_data[record_id] = record
        logger.info(f"Created provenance record {record_id} for {file_path}")
        return record_id

    def add_transformation(self, record_id: str, transformation_type: str, parameters: Dict[str, Any]):
        """Add a transformation step to the provenance record."""
        if record_id in self.provenance_data:
            transformation = {
                'type': transformation_type,
                'timestamp': datetime.datetime.now(datetime.timezone.utc).isoformat(),
                'parameters': parameters
            }
            self.provenance_data[record_id]['transformations'].append(transformation)
            logger.info(f"Added transformation {transformation_type} to provenance record {record_id}")

    def add_lineage_entry(self, record_id: str, source_id: str, relationship: str):
        """Add a lineage entry for data traceability."""
        if record_id in self.provenance_data:
            lineage_entry = {
                'source_id': source_id,
                'relationship': relationship,
                'timestamp': datetime.datetime.now(datetime.timezone.utc).isoformat()
            }
            self.provenance_data[record_id]['data_lineage'].append(lineage_entry)
            logger.info(f"Added lineage entry to provenance record {record_id}")

    def get_provenance_record(self, record_id: str) -> Optional[Dict[str, Any]]:
        """Retrieve a provenance record."""
        return self.provenance_data.get(record_id)

    def _calculate_file_hash(self, file_path: Path) -> str:
        """Calculate SHA256 hash of the file."""
        hash_sha256 = hashlib.sha256()
        with open(file_path, "rb") as f:
            for chunk in iter(lambda: f.read(4096), b""):
                hash_sha256.update(chunk)
        return hash_sha256.hexdigest()


# Global provenance tracker instance
provenance_tracker = FAIRProvenanceTracker()


def detect_file_format(file_path: Path) -> str:
    """
    Detects the file format based on extension or content.

    Args:
        file_path: Path to the input data file.

    Returns:
        str: Detected format ('csv', 'tsv', 'h5ad', 'h5mu', 'vcf', 'xlsx', 'xls').
    """
    suffix = file_path.suffix.lower()
    if suffix in ['.csv', '.tsv']:
        return 'csv' if suffix == '.csv' else 'tsv'
    elif suffix == '.h5ad':
        return 'h5ad'
    elif suffix == '.h5mu':
        return 'h5mu'
    elif suffix == '.vcf':
        return 'vcf'
    elif suffix in ['.xlsx', '.xls']:
        return 'excel'
    else:
        # Fallback to content detection if needed
        logger.warning(f"Unknown file extension: {suffix}, assuming CSV")
        return 'csv'


def parse_anndata(file_path: Path) -> pd.DataFrame:
    """
    Parses AnnData (.h5ad) file into a pandas DataFrame.

    Args:
        file_path: Path to the .h5ad file.

    Returns:
        pd.DataFrame: Normalized data.
    """
    try:
        logger.info("Parsing AnnData file")
        adata = ad.read_h5ad(file_path)
        # Convert to DataFrame (simplified: use X matrix with var_names as columns)
        df = pd.DataFrame(adata.X.toarray(), index=adata.obs_names, columns=adata.var_names)
        logger.info(f"Parsed AnnData with shape: {df.shape}")
        return df
    except Exception as e:
        logger.error(f"Failed to parse AnnData file {file_path}: {e}")
        raise ValueError(f"Error parsing AnnData file: {str(e)}. Please ensure the file is a valid .h5ad format.")


def parse_mudata(file_path: Path) -> pd.DataFrame:
    """
    Parses MuData (.h5mu) file into a pandas DataFrame.

    Args:
        file_path: Path to the .h5mu file.

    Returns:
        pd.DataFrame: Normalized data.
    """
    try:
        logger.info("Parsing MuData file")
        mdata = md.read_h5mu(file_path)
        # Simplified: concatenate all modalities into one DataFrame
        dfs = []
        for mod_name, mod in mdata.mod.items():
            df_mod = pd.DataFrame(mod.X.toarray(), index=mod.obs_names, columns=mod.var_names)
            df_mod['modality'] = mod_name
            dfs.append(df_mod)
        df = pd.concat(dfs, axis=0)
        logger.info(f"Parsed MuData with shape: {df.shape}")
        return df
    except Exception as e:
        logger.error(f"Failed to parse MuData file {file_path}: {e}")
        raise ValueError(f"Error parsing MuData file: {str(e)}. Please ensure the file is a valid .h5mu format.")


def parse_vcf(file_path: Path) -> pd.DataFrame:
    """
    Parses VCF file into a pandas DataFrame.

    Args:
        file_path: Path to the .vcf file.

    Returns:
        pd.DataFrame: Normalized variant data.
    """
    try:
        logger.info("Parsing VCF file")
        variants = []
        for variant in cyvcf2.VCF(str(file_path)):
            variants.append({
                'chrom': variant.CHROM,
                'pos': variant.POS,
                'id': variant.ID,
                'ref': variant.REF,
                'alt': ','.join(variant.ALT),
                'qual': variant.QUAL,
                'filter': ','.join(variant.FILTER),
                'info': str(variant.INFO),
                'format': variant.FORMAT,
                # Simplified: assume one sample
                'sample_data': str(variant.genotypes) if variant.genotypes else None
            })
        df = pd.DataFrame(variants)
        logger.info(f"Parsed VCF with {len(df)} variants")
        return df
    except Exception as e:
        logger.error(f"Failed to parse VCF file {file_path}: {e}")
        raise ValueError(f"Error parsing VCF file: {str(e)}. Please ensure the file is a valid VCF format.")


def parse_excel(file_path: Path) -> pd.DataFrame:
    """
    Parses Excel file into a pandas DataFrame.

    Args:
        file_path: Path to the .xlsx or .xls file.

    Returns:
        pd.DataFrame: Normalized data.
    """
    try:
        logger.info("Parsing Excel file")
        df = pd.read_excel(file_path, engine='openpyxl' if file_path.suffix == '.xlsx' else None)
        logger.info(f"Parsed Excel with shape: {df.shape}")
        return df
    except Exception as e:
        logger.error(f"Failed to parse Excel file {file_path}: {e}")
        raise ValueError(f"Error parsing Excel file: {str(e)}. Please ensure the file is a valid Excel format and not corrupted.")


def normalize_data(df: pd.DataFrame, format_type: str) -> pd.DataFrame:
    """
    Normalizes parsed data into a common format.

    Args:
        df: Parsed DataFrame.
        format_type: Original format type.

    Returns:
        pd.DataFrame: Normalized DataFrame with 'feature_id', 'sample_id', and 'value' columns.
    """
    if format_type in ['csv', 'tsv', 'excel']:
        if len(df.columns) == 2:
            df.columns = ['feature_id', 'value']
            df['sample_id'] = 'sample_1'  # Default for single sample
        elif len(df.columns) > 2:
            df = df.melt(id_vars='feature_id', var_name='sample_id', value_name='value')
        else:
            raise ValueError("Data file must have at least two columns")
    elif format_type == 'h5ad':
        # Melt to long format
        df = df.reset_index().melt(id_vars='index', var_name='feature_id', value_name='value')
        df.rename(columns={'index': 'sample_id'}, inplace=True)
    elif format_type == 'h5mu':
        # Similar to h5ad, but with modality
        df = df.reset_index().melt(id_vars=['index', 'modality'], var_name='feature_id', value_name='value')
        df.rename(columns={'index': 'sample_id'}, inplace=True)
    elif format_type == 'vcf':
        # For VCF, create a simple feature_id from chrom:pos
        df['feature_id'] = df['chrom'] + ':' + df['pos'].astype(str)
        df['value'] = df['qual']  # Use QUAL as value for simplicity
        df['sample_id'] = 'sample_1'  # Default
        df = df[['feature_id', 'sample_id', 'value']]
    return df


def ingest_data(file_path: Path, omics_type: str, patient_id: str, config: dict):
    """
    Ingests and harmonizes multi-omic data, then imports into Neo4j graph with FAIR compliance.

    Args:
        file_path: Path to the input data file.
        omics_type: Type of omics data (e.g., rna_seq, metabolomics).
        patient_id: Patient ID associated with the data.
        config: The project configuration loaded from omiverse.yml.
    """
    # Sanitize and validate inputs
    sanitized_file_path = sanitize_file_path(file_path)
    validated_omics_type = validate_omics_type(omics_type)
    validated_patient_id = validate_patient_id(patient_id)

    logger.info(f"Ingesting data for file: {sanitized_file_path}")
    logger.info(f"Omics Type: {validated_omics_type}, Patient ID: {validated_patient_id}")

    # Create provenance record for FAIR compliance
    provenance_id = provenance_tracker.create_provenance_record(sanitized_file_path, validated_omics_type, validated_patient_id)

    try:
        # Detect file format
        format_type = detect_file_format(sanitized_file_path)
        logger.info(f"Detected format: {format_type}")

        # Parse based on format
        try:
            if format_type in ['csv', 'tsv']:
                df = pd.read_csv(sanitized_file_path, sep=',' if format_type == 'csv' else '\t')
            elif format_type == 'h5ad':
                df = parse_anndata(sanitized_file_path)
            elif format_type == 'h5mu':
                df = parse_mudata(sanitized_file_path)
            elif format_type == 'vcf':
                df = parse_vcf(sanitized_file_path)
            elif format_type == 'excel':
                df = parse_excel(sanitized_file_path)
            else:
                raise ValueError(f"Unsupported format: {format_type}")
        except Exception as e:
            logger.error(f"Failed to parse file {sanitized_file_path} of format {format_type}: {e}")
            raise ValueError(f"Error parsing {format_type} file: {str(e)}. Please check the file format and contents.")

        logger.info(f"Loaded data with shape: {df.shape}")

        # Batch correction
        batch_vars = config.get('metadata', {}).get('batch_variables', [])
        batch_corrected = False
        if batch_vars:
            try:
                logger.info("Batch correction required, applying Harmony")
                metadata_path = config['metadata'].get('path')
                if not metadata_path:
                    raise ValueError("Batch variables specified but no metadata path provided")
                metadata_df = pd.read_csv(metadata_path)

                # Record batch correction transformation in provenance
                provenance_tracker.add_transformation(provenance_id, 'batch_correction', {
                    'method': 'harmony',
                    'batch_variables': batch_vars,
                    'metadata_path': metadata_path
                })

                # Parse to matrix
                if format_type == 'h5ad':
                    data_matrix = df.values
                    sample_ids = df.index.tolist()
                    feature_ids = df.columns.tolist()
                elif format_type == 'h5mu':
                    raise ValueError("Batch correction for MuData not implemented")
                elif format_type in ['csv', 'tsv', 'excel']:
                    if len(df.columns) <= 2:
                        raise ValueError("Insufficient columns for batch correction, need multiple samples")
                    feature_ids = df.iloc[:, 0].tolist()
                    sample_ids = df.columns[1:].tolist()
                    data_matrix = df.iloc[:, 1:].values.T
                elif format_type == 'vcf':
                    raise ValueError("Batch correction not applicable for VCF data")
                else:
                    raise ValueError(f"Batch correction not supported for {format_type}")
                if not all(s in metadata_df['sample_id'].values for s in sample_ids):
                    raise ValueError("Some sample_ids not found in metadata")
                meta_data = metadata_df.set_index('sample_id').loc[sample_ids]
                for batch_var in batch_vars:
                    if batch_var not in meta_data.columns:
                        raise ValueError(f"Batch variable {batch_var} not in metadata")
                    logger.info(f"Applying Harmony for batch variable: {batch_var}")
                    harmony_result = harmonypy.run_harmony(data_matrix, meta_data, vars_use=[batch_var])
                    data_matrix = harmony_result.Z_corr.T
                # Reconstruct df
                if format_type == 'h5ad':
                    df = pd.DataFrame(data_matrix, index=sample_ids, columns=feature_ids)
                elif format_type in ['csv', 'tsv', 'excel']:
                    df = pd.DataFrame(data_matrix.T, columns=sample_ids)
                    df.insert(0, 'feature_id', feature_ids)
                batch_corrected = True
                logger.info("Batch correction completed successfully")
            except Exception as e:
                logger.error(f"Batch correction failed: {e}")
                raise ValueError(f"Error during batch correction: {str(e)}. Please check metadata file and batch variables.")
        else:
            batch_corrected = False

        # Normalize to common format
        df_normalized = normalize_data(df, format_type)
        logger.info(f"Normalized data with shape: {df_normalized.shape}")

        # Record normalization transformation in provenance
        provenance_tracker.add_transformation(provenance_id, 'normalization', {
            'format_type': format_type,
            'original_shape': df.shape,
            'normalized_shape': df_normalized.shape
        })

        # Prepare data for graph import
        # Group by feature_id and take mean value if multiple samples
        data = df_normalized.groupby('feature_id')['value'].mean().to_dict()

        # Connect to Neo4j
        try:
            graph_db = GraphDB()
            graph_db.connect()

            # Generate sample_id (simplified)
            sample_id = f"{validated_patient_id}_{validated_omics_type}"

            # Import into graph with provenance tracking
            graph_db.import_experimental_data(
                patient_id=validated_patient_id,
                sample_id=sample_id,
                omics_type=validated_omics_type,
                data=data,
                batch_corrected=batch_corrected,
                provenance_id=provenance_id
            )

            graph_db.close()
            logger.info("Data ingestion and graph import completed successfully.")
        except Exception as e:
            logger.error(f"Failed to import data into graph database: {e}")
            raise ValueError(f"Error importing data to Neo4j: {str(e)}. Please check Neo4j connection and database state.")

    except Exception as e:
        logger.error(f"Error during data ingestion: {e}")
        raise