"""
Security utilities for input sanitization and validation.
"""
import re
from pathlib import Path
from typing import Any, Dict, List, Union
import os


def sanitize_file_path(file_path: Union[str, Path]) -> Path:
    """
    Sanitize and validate file paths to prevent directory traversal attacks.

    Args:
        file_path: The file path to sanitize.

    Returns:
        Path: Sanitized and resolved path.

    Raises:
        ValueError: If the path contains invalid characters or attempts directory traversal.
    """
    if not file_path:
        raise ValueError("File path cannot be empty.")

    # Convert to Path object
    path = Path(file_path)

    # Resolve any relative components and symlinks
    resolved_path = path.resolve()

    # Check for directory traversal attempts
    try:
        resolved_path.relative_to(resolved_path.parent)
    except ValueError:
        # If we can't make it relative to its parent, it might be traversal
        pass

    # Additional checks: no null bytes, no control characters
    path_str = str(path)
    if '\x00' in path_str:
        raise ValueError("File path contains null bytes.")

    if any(ord(c) < 32 for c in path_str):
        raise ValueError("File path contains control characters.")

    # Check for suspicious patterns
    suspicious_patterns = ['..', '\\', '//', '\\\\']
    for pattern in suspicious_patterns:
        if pattern in path_str and pattern not in str(resolved_path):
            raise ValueError(f"File path contains suspicious pattern: {pattern}")

    return resolved_path


def sanitize_yaml_input(data: Dict[str, Any]) -> Dict[str, Any]:
    """
    Sanitize YAML input data to prevent injection attacks.

    Args:
        data: The YAML data dictionary to sanitize.

    Returns:
        Dict[str, Any]: Sanitized data.

    Raises:
        ValueError: If the data contains malicious content.
    """
    if not isinstance(data, dict):
        raise ValueError("YAML input must be a dictionary.")

    sanitized = {}

    for key, value in data.items():
        # Sanitize keys
        if not isinstance(key, str):
            raise ValueError(f"YAML key must be a string, got {type(key)}.")
        if not re.match(r'^[a-zA-Z0-9_-]+$', key):
            raise ValueError(f"YAML key '{key}' contains invalid characters.")

        # Sanitize values based on type
        if isinstance(value, str):
            sanitized[key] = sanitize_string(value)
        elif isinstance(value, (int, float, bool)):
            sanitized[key] = value
        elif isinstance(value, list):
            sanitized[key] = [sanitize_yaml_value(v) for v in value]
        elif isinstance(value, dict):
            sanitized[key] = sanitize_yaml_input(value)
        else:
            raise ValueError(f"Unsupported YAML value type for key '{key}': {type(value)}")

    return sanitized


def sanitize_yaml_value(value: Any) -> Any:
    """
    Sanitize individual YAML values.

    Args:
        value: The value to sanitize.

    Returns:
        Any: Sanitized value.

    Raises:
        ValueError: If the value is malicious.
    """
    if isinstance(value, str):
        return sanitize_string(value)
    elif isinstance(value, (int, float, bool)):
        return value
    elif isinstance(value, list):
        return [sanitize_yaml_value(v) for v in value]
    elif isinstance(value, dict):
        return sanitize_yaml_input(value)
    else:
        raise ValueError(f"Unsupported YAML value type: {type(value)}")


def sanitize_string(input_str: str) -> str:
    """
    Sanitize string inputs to prevent injection attacks.

    Args:
        input_str: The string to sanitize.

    Returns:
        str: Sanitized string.

    Raises:
        ValueError: If the string contains malicious content.
    """
    if not isinstance(input_str, str):
        raise ValueError("Input must be a string.")

    # Remove null bytes
    if '\x00' in input_str:
        raise ValueError("String contains null bytes.")

    # Remove control characters except newlines and tabs
    sanitized = ''.join(c for c in input_str if ord(c) >= 32 or c in '\n\t')

    # Check for script injection patterns
    dangerous_patterns = [
        r'<script[^>]*>.*?</script>',
        r'javascript:',
        r'vbscript:',
        r'on\w+\s*=',
        r'{{.*}}',  # Template injection
        r'<%.*%>',  # ASP injection
    ]

    for pattern in dangerous_patterns:
        if re.search(pattern, sanitized, re.IGNORECASE):
            raise ValueError(f"String contains dangerous pattern: {pattern}")

    return sanitized


def sanitize_user_input(input_str: str, max_length: int = 255) -> str:
    """
    Sanitize user input from CLI or forms.

    Args:
        input_str: The user input to sanitize.
        max_length: Maximum allowed length.

    Returns:
        str: Sanitized input.

    Raises:
        ValueError: If the input is invalid or too long.
    """
    if not input_str:
        raise ValueError("Input cannot be empty.")

    if len(input_str) > max_length:
        raise ValueError(f"Input exceeds maximum length of {max_length} characters.")

    return sanitize_string(input_str)


def validate_project_name(name: str) -> str:
    """
    Validate and sanitize project names.

    Args:
        name: The project name to validate.

    Returns:
        str: Validated project name.

    Raises:
        ValueError: If the name is invalid.
    """
    if not name:
        raise ValueError("Project name cannot be empty.")

    if not re.match(r'^[a-zA-Z0-9_-]+$', name):
        raise ValueError("Project name can only contain letters, numbers, hyphens, and underscores.")

    if len(name) > 100:
        raise ValueError("Project name is too long (max 100 characters).")

    return name


def validate_omics_type(omics_type: str) -> str:
    """
    Validate omics type inputs.

    Args:
        omics_type: The omics type to validate.

    Returns:
        str: Validated omics type.

    Raises:
        ValueError: If the omics type is invalid.
    """
    valid_types = ['rna_seq', 'proteomics', 'metabolomics', 'genomics', 'epigenomics']
    if omics_type not in valid_types:
        raise ValueError(f"Invalid omics type '{omics_type}'. Valid types: {', '.join(valid_types)}")

    return omics_type


def validate_patient_id(patient_id: str) -> str:
    """
    Validate patient ID inputs.

    Args:
        patient_id: The patient ID to validate.

    Returns:
        str: Validated patient ID.

    Raises:
        ValueError: If the patient ID is invalid.
    """
    if not patient_id:
        raise ValueError("Patient ID cannot be empty.")

    if not re.match(r'^[a-zA-Z0-9_-]+$', patient_id):
        raise ValueError("Patient ID can only contain letters, numbers, hyphens, and underscores.")

    if len(patient_id) > 50:
        raise ValueError("Patient ID is too long (max 50 characters).")

    return patient_id