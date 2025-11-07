from pathlib import Path
import yaml
from pydantic import BaseModel, ValidationError, field_validator
from typing import List, Dict, Any, Optional
import re
from src.omiverse.security import sanitize_file_path, sanitize_yaml_input


class Metadata(BaseModel):
    path: str
    patient_id_col: str
    batch_variables: List[str]
    target_variable: str

    @field_validator('path')
    @classmethod
    def validate_metadata_path(cls, v):
        """Validate that metadata path exists and is accessible."""
        sanitized_path = sanitize_file_path(v)
        if not sanitized_path.exists():
            raise ValueError(f"Metadata file path does not exist: {sanitized_path}")
        return str(sanitized_path)

    @field_validator('patient_id_col', 'target_variable')
    @classmethod
    def validate_column_names(cls, v):
        """Validate column names follow FAIR naming conventions."""
        if not re.match(r'^[a-zA-Z_][a-zA-Z0-9_]*$', v):
            raise ValueError(f"Column name '{v}' does not follow FAIR naming conventions (letters, numbers, underscores only, no leading numbers)")
        return v


class OmiverseConfig(BaseModel):
    version: str
    project_name: str
    data_sources: List[Dict[str, Any]]
    metadata: Metadata
    analysis: List[Dict[str, Any]]
    fair_compliance: Optional[Dict[str, Any]] = None

    @field_validator('version')
    @classmethod
    def validate_version(cls, v):
        """Validate version follows semantic versioning."""
        if not re.match(r'^\d+\.\d+\.\d+$', v):
            raise ValueError(f"Version '{v}' does not follow semantic versioning (x.y.z format)")
        return v

    @field_validator('project_name')
    @classmethod
    def validate_project_name(cls, v):
        """Validate project name for FAIR compliance."""
        if not re.match(r'^[a-zA-Z0-9_-]+$', v):
            raise ValueError(f"Project name '{v}' contains invalid characters. Use only letters, numbers, hyphens, and underscores.")
        return v

    @field_validator('data_sources')
    @classmethod
    def validate_data_sources(cls, v):
        """Validate data sources have required FAIR metadata."""
        for i, source in enumerate(v):
            required_fields = ['name', 'type', 'path']
            for field in required_fields:
                if field not in source:
                    raise ValueError(f"Data source {i} missing required field: {field}")
            # Validate path exists
            sanitized_path = sanitize_file_path(source['path'])
            if not sanitized_path.exists():
                raise ValueError(f"Data source path does not exist: {sanitized_path}")
            source['path'] = str(sanitized_path)
        return v


def load_config(project_path: Path = Path(".")) -> dict:
    """
    Loads and parses the omiverse.yml configuration file with validation and sanitization.

    Args:
        project_path: The path to the project directory. Defaults to the current directory.

    Returns:
        A dictionary containing the parsed and validated YAML content.

    Raises:
        FileNotFoundError: If omiverse.yml is not found.
        yaml.YAMLError: If there's an error parsing the YAML file.
        ValidationError: If the configuration does not match the expected schema.
        ValueError: If the YAML content contains malicious data.
    """
    config_path = sanitize_file_path(project_path / "omiverse.yml")
    try:
        with open(config_path, "r") as f:
            config_data = yaml.safe_load(f)
        # Sanitize YAML input before validation
        config_data = sanitize_yaml_input(config_data)
        config = OmiverseConfig(**config_data)
        return config.model_dump()
    except FileNotFoundError:
        print(f"Error: omiverse.yml not found at {config_path}")
        raise
    except yaml.YAMLError as e:
        print(f"Error parsing omiverse.yml: {e}")
        raise
    except ValidationError as e:
        print(f"Error validating omiverse.yml: {e}")
        raise
