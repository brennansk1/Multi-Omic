import pytest
from pathlib import Path
import yaml
import tempfile
import os
from src.omiverse.config import load_config, OmiverseConfig, Metadata

def test_load_config_success(tmp_path):
    config_data = {
        "version": "1.0.0",
        "project_name": "test_project",
        "data_sources": [],
        "metadata": {
            "path": str(tmp_path / "metadata.csv"),
            "patient_id_col": "patient_id",
            "batch_variables": [],
            "target_variable": "target"
        },
        "analysis": []
    }
    # Create the metadata file
    metadata_file = tmp_path / "metadata.csv"
    with open(metadata_file, 'w') as f:
        f.write("patient_id,target\nP001,healthy\n")

    config_file = tmp_path / "omiverse.yml"
    with open(config_file, 'w') as f:
        yaml.dump(config_data, f)

    config = load_config(tmp_path)
    # The loaded config will have the sanitized paths and additional fields from the model
    assert config['version'] == config_data['version']
    assert config['project_name'] == config_data['project_name']
    assert config['data_sources'] == config_data['data_sources']
    assert config['metadata']['patient_id_col'] == config_data['metadata']['patient_id_col']
    assert config['metadata']['batch_variables'] == config_data['metadata']['batch_variables']
    assert config['metadata']['target_variable'] == config_data['metadata']['target_variable']
    assert config['analysis'] == config_data['analysis']

def test_load_config_file_not_found(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_config(tmp_path)

def test_load_config_yaml_error(tmp_path):
    config_file = tmp_path / "omiverse.yml"
    with open(config_file, 'w') as f:
        f.write("invalid: yaml: content: [unbalanced")

    with pytest.raises(yaml.YAMLError):
        load_config(tmp_path)


class TestMetadataValidation:
    def test_valid_metadata(self):
        """Test that valid metadata passes validation."""
        # Create a temporary metadata file
        with tempfile.NamedTemporaryFile(suffix='.csv', delete=False) as f:
            f.write(b"patient_id,batch,disease_status\nP001,A,healthy\n")
            metadata_path = f.name

        try:
            metadata = Metadata(
                path=metadata_path,
                patient_id_col="patient_id",
                batch_variables=["batch"],
                target_variable="disease_status"
            )
            assert metadata.path == metadata_path
            assert metadata.patient_id_col == "patient_id"
        finally:
            os.unlink(metadata_path)

    def test_invalid_metadata_path(self):
        """Test that non-existent metadata path raises validation error."""
        with pytest.raises(ValueError, match="Metadata file path does not exist"):
            Metadata(
                path=str(Path("/non/existent/path.csv").resolve()),
                patient_id_col="patient_id",
                batch_variables=["batch"],
                target_variable="disease_status"
            )

    def test_invalid_column_name(self):
        """Test that invalid column names raise validation error."""
        # Create a temporary metadata file
        with tempfile.NamedTemporaryFile(suffix='.csv', delete=False) as f:
            f.write(b"patient_id,batch,disease_status\nP001,A,healthy\n")
            metadata_path = f.name

        try:
            with pytest.raises(ValueError, match="does not follow FAIR naming conventions"):
                Metadata(
                    path=metadata_path,
                    patient_id_col="patient id",  # Invalid: contains space
                    batch_variables=["batch"],
                    target_variable="disease_status"
                )
        finally:
            os.unlink(metadata_path)


class TestOmiverseConfigValidation:
    def test_valid_config(self):
        """Test that valid config passes validation."""
        # Create temporary metadata file
        with tempfile.NamedTemporaryFile(suffix='.csv', delete=False) as f:
            f.write(b"patient_id,batch,disease_status\nP001,A,healthy\n")
            metadata_path = f.name

        # Create temporary data source file
        with tempfile.NamedTemporaryFile(suffix='.csv', delete=False) as f:
            f.write(b"feature1,feature2\n1.0,2.0\n")
            data_path = f.name

        try:
            config = OmiverseConfig(
                version="1.0.0",
                project_name="test_project",
                data_sources=[
                    {"name": "test_data", "type": "csv", "path": data_path}
                ],
                metadata=Metadata(
                    path=metadata_path,
                    patient_id_col="patient_id",
                    batch_variables=["batch"],
                    target_variable="disease_status"
                ),
                analysis=[]
            )
            assert config.version == "1.0.0"
            assert config.project_name == "test_project"
        finally:
            os.unlink(metadata_path)
            os.unlink(data_path)

    def test_invalid_version(self):
        """Test that invalid semantic version raises validation error."""
        # Create temporary metadata file
        with tempfile.NamedTemporaryFile(suffix='.csv', delete=False) as f:
            f.write(b"patient_id,target\nP001,healthy\n")
            metadata_path = f.name

        try:
            with pytest.raises(ValueError, match="does not follow semantic versioning"):
                OmiverseConfig(
                    version="1.0",  # Missing patch version
                    project_name="test_project",
                    data_sources=[],
                    metadata=Metadata(
                        path=metadata_path,
                        patient_id_col="patient_id",
                        batch_variables=[],
                        target_variable="target"
                    ),
                    analysis=[]
                )
        finally:
            os.unlink(metadata_path)

    def test_invalid_project_name(self):
        """Test that invalid project name raises validation error."""
        # Create temporary metadata file
        with tempfile.NamedTemporaryFile(suffix='.csv', delete=False) as f:
            f.write(b"patient_id,target\nP001,healthy\n")
            metadata_path = f.name

        try:
            with pytest.raises(ValueError, match="contains invalid characters"):
                OmiverseConfig(
                    version="1.0.0",
                    project_name="test project",  # Invalid: contains space
                    data_sources=[],
                    metadata=Metadata(
                        path=metadata_path,
                        patient_id_col="patient_id",
                        batch_variables=[],
                        target_variable="target"
                    ),
                    analysis=[]
                )
        finally:
            os.unlink(metadata_path)

    def test_missing_data_source_fields(self):
        """Test that missing required data source fields raise validation error."""
        # Create temporary metadata file
        with tempfile.NamedTemporaryFile(suffix='.csv', delete=False) as f:
            f.write(b"patient_id,target\nP001,healthy\n")
            metadata_path = f.name

        try:
            with pytest.raises(ValueError, match="missing required field"):
                OmiverseConfig(
                    version="1.0.0",
                    project_name="test_project",
                    data_sources=[
                        {"name": "test_data"}  # Missing 'type' and 'path'
                    ],
                    metadata=Metadata(
                        path=metadata_path,
                        patient_id_col="patient_id",
                        batch_variables=[],
                        target_variable="target"
                    ),
                    analysis=[]
                )
        finally:
            os.unlink(metadata_path)

    def test_nonexistent_data_source_path(self):
        """Test that non-existent data source path raises validation error."""
        # Create temporary metadata file
        with tempfile.NamedTemporaryFile(suffix='.csv', delete=False) as f:
            f.write(b"patient_id,target\nP001,healthy\n")
            metadata_path = f.name

        try:
            with pytest.raises(ValueError, match="Data source path does not exist"):
                OmiverseConfig(
                    version="1.0.0",
                    project_name="test_project",
                    data_sources=[
                        {"name": "test_data", "type": "csv", "path": str(Path("/non/existent/path.csv").resolve())}
                    ],
                    metadata=Metadata(
                        path=metadata_path,
                        patient_id_col="patient_id",
                        batch_variables=[],
                        target_variable="target"
                    ),
                    analysis=[]
                )
        finally:
            os.unlink(metadata_path)