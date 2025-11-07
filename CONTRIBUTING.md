# Contributing to Omiverse

Thank you for your interest in contributing to Omiverse! We welcome contributions from the community to help improve and expand this multi-omics integration tool. This document provides guidelines and information to help you get started.

## Table of Contents

- [Development Setup](#development-setup)
- [Code Guidelines](#code-guidelines)
- [Contribution Process](#contribution-process)
- [Adding New Features](#adding-new-features)
- [Reporting Issues](#reporting-issues)
- [Documentation](#documentation)

## Development Setup

### Prerequisites

- Python 3.8 or higher
- Git
- Docker and Docker Compose (for Neo4j database testing)
- Poetry (recommended for dependency management)

### Installation

1. Fork the repository on GitHub and clone your fork:

   ```bash
   git clone https://github.com/your-username/omiverse.git
   cd omiverse
   ```

2. Set up the development environment using Poetry:

   ```bash
   poetry install
   poetry run pre-commit install
   ```

   Or using pip:

   ```bash
   pip install -e .[dev]
   ```

3. Verify the installation:

   ```bash
   omiverse hello
   ```

### Running Tests

Run the test suite to ensure everything is working:

```bash
poetry run pytest
```

Or with coverage:

```bash
poetry run pytest --cov=omiverse
```

### Setting Up Neo4j for Testing

For tests that require Neo4j, start the database:

```bash
docker-compose up -d
```

## Code Guidelines

### Python Style

- Follow [PEP 8](https://www.python.org/dev/peps/pep-0008/) style guidelines
- Use type hints for all new functions and methods
- Maximum line length: 88 characters (Black formatter default)
- Use descriptive variable and function names

### Code Quality

- Write comprehensive unit tests for new features
- Maintain test coverage above 80%
- Add docstrings to all public functions and classes using Google style
- Use logging instead of print statements for debugging

### Commit Messages

Use clear, descriptive commit messages following this format:

```
<type>(<scope>): <description>

[optional body]

[optional footer]
```

Types:
- `feat`: New feature
- `fix`: Bug fix
- `docs`: Documentation changes
- `style`: Code style changes
- `refactor`: Code refactoring
- `test`: Test additions or modifications
- `chore`: Maintenance tasks

Example:
```
feat(analysis): add support for MOFA+ analysis method

- Implement MOFA+ integration in analysis.py
- Add CLI command for MOFA+ execution
- Update configuration schema
```

### Branch Naming

Use descriptive branch names:

- `feature/description-of-feature`
- `bugfix/issue-description`
- `docs/update-documentation`

## Contribution Process

1. **Choose an Issue**: Look for open issues on GitHub or create a new one describing the feature or bug you'd like to work on.

2. **Create a Branch**: Create a new branch from `main` for your work:

   ```bash
   git checkout -b feature/your-feature-name
   ```

3. **Make Changes**: Implement your changes following the code guidelines above.

4. **Write Tests**: Add or update tests to cover your changes.

5. **Run Tests**: Ensure all tests pass:

   ```bash
   poetry run pytest
   ```

6. **Update Documentation**: Update README.md, docstrings, or other documentation as needed.

7. **Commit Changes**: Make small, focused commits with clear messages.

8. **Push and Create PR**: Push your branch and create a pull request:

   ```bash
   git push origin feature/your-feature-name
   ```

9. **Code Review**: Address any feedback from maintainers.

10. **Merge**: Once approved, your changes will be merged into the main branch.

## Adding New Features

### Adding New Analysis Methods

1. **Implement the Analysis Function**: Add your analysis method to `src/omiverse/analysis.py`.

2. **Update CLI**: Add a new command to `src/omiverse/cli.py`.

3. **Configuration Schema**: Update the configuration validation in `src/omiverse/config.py`.

4. **Tests**: Add comprehensive tests in `tests/test_analysis.py`.

5. **Documentation**: Update README.md with usage examples and configuration options.

### Adding New Data Formats

1. **Data Ingestion**: Extend `src/omiverse/data_ingestion.py` to support the new format.

2. **Graph Storage**: Update graph database operations in `src/omiverse/graph_db.py` if needed.

3. **CLI Support**: Add import options to the CLI.

4. **Tests**: Add tests for the new data format.

5. **Documentation**: Update supported formats in README.md.

## Reporting Issues

### Bug Reports

When reporting bugs, please include:

- **Description**: Clear description of the issue
- **Steps to Reproduce**: Step-by-step instructions to reproduce the bug
- **Expected Behavior**: What should happen
- **Actual Behavior**: What actually happens
- **Environment**: Python version, OS, Omiverse version
- **Logs**: Relevant error messages or log output

### Feature Requests

For feature requests, please include:

- **Description**: Clear description of the proposed feature
- **Use Case**: Why this feature would be useful
- **Implementation Ideas**: Any thoughts on how it could be implemented

## Documentation

### Code Documentation

- Add docstrings to all public functions, classes, and modules
- Use Google style docstrings
- Include parameter types and descriptions
- Document return values and exceptions

### User Documentation

- Keep README.md up to date with new features
- Update configuration examples
- Add troubleshooting sections for common issues
- Maintain API documentation in `docs/`

### Building Documentation

To build the documentation locally:

```bash
mkdocs build
```

To serve documentation locally:

```bash
mkdocs serve
```

## Getting Help

If you need help or have questions:

- Check existing issues and discussions on GitHub
- Join our community discussions
- Contact the maintainers

Thank you for contributing to Omiverse! Your efforts help make multi-omics analysis more accessible to researchers worldwide.