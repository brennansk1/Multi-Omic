import pytest
import pandas as pd
import tempfile
import os
from pathlib import Path
from unittest.mock import patch, MagicMock
import anndata as ad
import mudata as md
import numpy as np
from src.omiverse.data_ingestion import (
    detect_file_format,
    parse_anndata,
    parse_mudata,
    parse_vcf,
    parse_excel,
    normalize_data,
    ingest_data,
    FAIRProvenanceTracker,
    provenance_tracker
)


class TestDetectFileFormat:
    def test_detect_csv(self):
        with tempfile.NamedTemporaryFile(suffix='.csv', delete=False) as f:
            f.write(b'test')
            path = Path(f.name)
        try:
            assert detect_file_format(path) == 'csv'
        finally:
            os.unlink(path)

    def test_detect_tsv(self):
        with tempfile.NamedTemporaryFile(suffix='.tsv', delete=False) as f:
            f.write(b'test')
            path = Path(f.name)
        try:
            assert detect_file_format(path) == 'tsv'
        finally:
            os.unlink(path)

    def test_detect_h5ad(self):
        with tempfile.NamedTemporaryFile(suffix='.h5ad', delete=False) as f:
            f.write(b'test')
            path = Path(f.name)
        try:
            assert detect_file_format(path) == 'h5ad'
        finally:
            os.unlink(path)

    def test_detect_h5mu(self):
        with tempfile.NamedTemporaryFile(suffix='.h5mu', delete=False) as f:
            f.write(b'test')
            path = Path(f.name)
        try:
            assert detect_file_format(path) == 'h5mu'
        finally:
            os.unlink(path)

    def test_detect_vcf(self):
        with tempfile.NamedTemporaryFile(suffix='.vcf', delete=False) as f:
            f.write(b'test')
            path = Path(f.name)
        try:
            assert detect_file_format(path) == 'vcf'
        finally:
            os.unlink(path)

    def test_detect_excel(self):
        with tempfile.NamedTemporaryFile(suffix='.xlsx', delete=False) as f:
            f.write(b'test')
            path = Path(f.name)
        try:
            assert detect_file_format(path) == 'excel'
        finally:
            os.unlink(path)

    def test_detect_unknown(self):
        with tempfile.NamedTemporaryFile(suffix='.unknown', delete=False) as f:
            f.write(b'test')
            path = Path(f.name)
        try:
            assert detect_file_format(path) == 'csv'  # fallback
        finally:
            os.unlink(path)


class TestParseAnndata:
    def test_parse_anndata_basic(self):
        # Create a simple AnnData object
        X = np.random.rand(10, 5)
        obs_names = [f'cell_{i}' for i in range(10)]
        var_names = [f'gene_{i}' for i in range(5)]
        adata = ad.AnnData(X=X, obs=pd.DataFrame(index=obs_names), var=pd.DataFrame(index=var_names))

        with tempfile.NamedTemporaryFile(suffix='.h5ad', delete=False) as f:
            adata.write(f.name)
            path = Path(f.name)
        try:
            df = parse_anndata(path)
            assert isinstance(df, pd.DataFrame)
            assert df.shape == (10, 5)
            assert list(df.columns) == var_names
            assert list(df.index) == obs_names
        finally:
            os.unlink(path)


class TestParseMudata:
    def test_parse_mudata_basic(self):
        # Create a simple MuData object
        X1 = np.random.rand(10, 5)
        X2 = np.random.rand(10, 3)
        obs_names = [f'cell_{i}' for i in range(10)]
        var_names1 = [f'gene_{i}' for i in range(5)]
        var_names2 = [f'prot_{i}' for i in range(3)]

        adata1 = ad.AnnData(X=X1, obs=pd.DataFrame(index=obs_names), var=pd.DataFrame(index=var_names1))
        adata2 = ad.AnnData(X=X2, obs=pd.DataFrame(index=obs_names), var=pd.DataFrame(index=var_names2))

        mdata = md.MuData({'rna': adata1, 'prot': adata2})

        with tempfile.NamedTemporaryFile(suffix='.h5mu', delete=False) as f:
            mdata.write(f.name)
            path = Path(f.name)
        try:
            df = parse_mudata(path)
            assert isinstance(df, pd.DataFrame)
            assert df.shape[0] == 20  # 10 cells * 2 modalities
            assert 'modality' in df.columns
        finally:
            os.unlink(path)


class TestParseVCF:
    def test_parse_vcf_basic(self):
        # Mock VCF content (simplified)
        vcf_content = """##fileformat=VCFv4.2
#CHROM	POS	ID	REF	ALT	QUAL	FILTER	INFO	FORMAT	sample1
1	100	rs1	A	T	30	PASS	.	GT	0/1
1	200	rs2	C	G	40	PASS	.	GT	1/1
"""

        with tempfile.NamedTemporaryFile(suffix='.vcf', mode='w', delete=False) as f:
            f.write(vcf_content)
            path = Path(f.name)
        try:
            df = parse_vcf(path)
            assert isinstance(df, pd.DataFrame)
            assert len(df) == 2
            assert 'chrom' in df.columns
            assert 'pos' in df.columns
            assert 'feature_id' in df.columns
        finally:
            os.unlink(path)


class TestParseExcel:
    def test_parse_excel_basic(self):
        # Create test data
        df_test = pd.DataFrame({
            'gene': ['gene1', 'gene2', 'gene3'],
            'sample1': [1.0, 2.0, 3.0],
            'sample2': [4.0, 5.0, 6.0]
        })

        with tempfile.NamedTemporaryFile(suffix='.xlsx', delete=False) as f:
            df_test.to_excel(f.name, index=False)
            path = Path(f.name)
        try:
            df = parse_excel(path)
            assert isinstance(df, pd.DataFrame)
            assert df.shape == (3, 3)
        finally:
            os.unlink(path)


class TestNormalizeData:
    def test_normalize_csv_two_columns(self):
        df = pd.DataFrame({'feature': ['g1', 'g2'], 'value': [1.0, 2.0]})
        normalized = normalize_data(df, 'csv')
        assert 'feature_id' in normalized.columns
        assert 'sample_id' in normalized.columns
        assert 'value' in normalized.columns
        assert normalized.iloc[0]['sample_id'] == 'sample_1'

    def test_normalize_csv_multiple_columns(self):
        df = pd.DataFrame({
            'feature': ['g1', 'g2'],
            's1': [1.0, 2.0],
            's2': [3.0, 4.0]
        })
        normalized = normalize_data(df, 'csv')
        assert normalized.shape[0] == 4  # 2 features * 2 samples
        assert set(normalized['sample_id']) == {'s1', 's2'}

    def test_normalize_h5ad(self):
        df = pd.DataFrame(
            [[1.0, 2.0], [3.0, 4.0]],
            index=['cell1', 'cell2'],
            columns=['gene1', 'gene2']
        )
        normalized = normalize_data(df, 'h5ad')
        assert normalized.shape[0] == 4  # 2 cells * 2 genes
        assert set(normalized['sample_id']) == {'cell1', 'cell2'}
        assert set(normalized['feature_id']) == {'gene1', 'gene2'}

    def test_normalize_vcf(self):
        df = pd.DataFrame({
            'chrom': ['1', '2'],
            'pos': [100, 200],
            'qual': [30.0, 40.0]
        })
        normalized = normalize_data(df, 'vcf')
        assert 'feature_id' in normalized.columns
        assert normalized.iloc[0]['feature_id'] == '1:100'
        assert normalized.iloc[0]['value'] == 30.0


@patch('src.omiverse.data_ingestion.GraphDB')
@patch('src.omiverse.data_ingestion.logger')
def test_ingest_data_basic(mock_logger, mock_graph_db):
    # Mock GraphDB
    mock_db_instance = MagicMock()
    mock_graph_db.return_value = mock_db_instance

    # Create test CSV file
    df_test = pd.DataFrame({
        'feature': ['gene1', 'gene2'],
        'value': [1.0, 2.0]
    })

    with tempfile.NamedTemporaryFile(suffix='.csv', mode='w', delete=False) as f:
        df_test.to_csv(f.name, index=False)
        path = Path(f.name)

    config = {'metadata': {}}

    try:
        ingest_data(path, 'rna_seq', 'P001', config)

        # Verify GraphDB was used
        mock_graph_db.assert_called_once()
        mock_db_instance.connect.assert_called_once()
        mock_db_instance.import_experimental_data.assert_called_once()
        mock_db_instance.close.assert_called_once()

        # Check the call arguments
        call_args = mock_db_instance.import_experimental_data.call_args
        assert call_args[1]['patient_id'] == 'P001'
        assert call_args[1]['sample_id'] == 'P001_rna_seq'
        assert call_args[1]['omics_type'] == 'rna_seq'
        assert isinstance(call_args[1]['data'], dict)

    finally:
        os.unlink(path)


@patch('src.omiverse.data_ingestion.GraphDB')
@patch('src.omiverse.data_ingestion.logger')
def test_ingest_data_with_batch_correction(mock_logger, mock_graph_db):
    # Mock GraphDB
    mock_db_instance = MagicMock()
    mock_graph_db.return_value = mock_db_instance

    # Create test CSV file with multiple samples
    df_test = pd.DataFrame({
        'feature': ['gene1', 'gene2'],
        'sample1': [1.0, 2.0],
        'sample2': [3.0, 4.0]
    })

    with tempfile.NamedTemporaryFile(suffix='.csv', mode='w', delete=False) as f:
        df_test.to_csv(f.name, index=False)
        path = Path(f.name)

    # Create metadata file
    metadata_df = pd.DataFrame({
        'sample_id': ['sample1', 'sample2'],
        'batch': ['A', 'B']
    })

    with tempfile.NamedTemporaryFile(suffix='.csv', mode='w', delete=False) as f_meta:
        metadata_df.to_csv(f_meta.name, index=False)
        meta_path = Path(f_meta.name)

    config = {
        'metadata': {
            'path': str(meta_path),
            'batch_variables': ['batch']
        }
    }

    try:
        with patch('pandas.read_csv') as mock_read_csv, \
             patch('harmonypy.run_harmony') as mock_harmony:

            mock_read_csv.return_value = metadata_df
            mock_harmony.return_value.Z_corr = np.array([[1.0, 2.0], [3.0, 4.0]])

            ingest_data(path, 'rna_seq', 'P001', config)

            # Verify batch correction was attempted
            mock_harmony.assert_called_once()

    finally:
        os.unlink(path)
        os.unlink(meta_path)


class TestFAIRProvenanceTracker:
    def test_create_provenance_record(self):
        tracker = FAIRProvenanceTracker()
        test_path = Path("test_file.csv")

        record_id = tracker.create_provenance_record(test_path, "rna_seq", "P001")

        assert record_id in tracker.provenance_data
        record = tracker.provenance_data[record_id]
        assert record['file_path'] == str(test_path)
        assert record['omics_type'] == "rna_seq"
        assert record['patient_id'] == "P001"
        assert 'transformations' in record
        assert 'data_lineage' in record

    def test_add_transformation(self):
        tracker = FAIRProvenanceTracker()
        record_id = tracker.create_provenance_record(Path("test.csv"), "rna_seq", "P001")

        transformation_params = {'method': 'normalization', 'format': 'csv'}
        tracker.add_transformation(record_id, 'data_normalization', transformation_params)

        record = tracker.provenance_data[record_id]
        assert len(record['transformations']) == 1
        assert record['transformations'][0]['type'] == 'data_normalization'
        assert record['transformations'][0]['parameters'] == transformation_params

    def test_add_lineage_entry(self):
        tracker = FAIRProvenanceTracker()
        record_id = tracker.create_provenance_record(Path("test.csv"), "rna_seq", "P001")

        tracker.add_lineage_entry(record_id, "source_record_123", "derived_from")

        record = tracker.provenance_data[record_id]
        assert len(record['data_lineage']) == 1
        assert record['data_lineage'][0]['source_id'] == "source_record_123"
        assert record['data_lineage'][0]['relationship'] == "derived_from"

    def test_get_provenance_record(self):
        tracker = FAIRProvenanceTracker()
        record_id = tracker.create_provenance_record(Path("test.csv"), "rna_seq", "P001")

        record = tracker.get_provenance_record(record_id)
        assert record is not None
        assert record['omics_type'] == "rna_seq"

        # Test non-existent record
        assert tracker.get_provenance_record("non_existent") is None

    def test_calculate_file_hash(self):
        tracker = FAIRProvenanceTracker()

        # Create a test file
        with tempfile.NamedTemporaryFile(mode='w', delete=False) as f:
            f.write("test content")
            test_path = Path(f.name)

        try:
            file_hash = tracker._calculate_file_hash(test_path)
            assert isinstance(file_hash, str)
            assert len(file_hash) == 64  # SHA256 hex length

            # Hash should be consistent
            file_hash2 = tracker._calculate_file_hash(test_path)
            assert file_hash == file_hash2

        finally:
            os.unlink(test_path)


@patch('src.omiverse.data_ingestion.GraphDB')
@patch('src.omiverse.data_ingestion.logger')
def test_ingest_data_with_provenance_tracking(mock_logger, mock_graph_db):
    """Test that ingest_data creates and tracks provenance information."""
    # Mock GraphDB
    mock_db_instance = MagicMock()
    mock_graph_db.return_value = mock_db_instance

    # Create test CSV file
    df_test = pd.DataFrame({
        'feature': ['gene1', 'gene2'],
        'value': [1.0, 2.0]
    })

    with tempfile.NamedTemporaryFile(suffix='.csv', mode='w', delete=False) as f:
        df_test.to_csv(f.name, index=False)
        path = Path(f.name)

    config = {'metadata': {}}

    try:
        # Clear any existing provenance data
        provenance_tracker.provenance_data.clear()

        ingest_data(path, 'rna_seq', 'P001', config)

        # Verify provenance was created
        assert len(provenance_tracker.provenance_data) == 1

        # Get the provenance record
        record_id = list(provenance_tracker.provenance_data.keys())[0]
        record = provenance_tracker.provenance_data[record_id]

        assert record['omics_type'] == 'rna_seq'
        assert record['patient_id'] == 'P001'
        assert record['file_path'] == str(path)
        assert 'transformations' in record

        # Verify GraphDB was called with provenance_id
        call_args = mock_db_instance.import_experimental_data.call_args
        assert 'provenance_id' in call_args[1]
        assert call_args[1]['provenance_id'] == record_id

    finally:
        os.unlink(path)