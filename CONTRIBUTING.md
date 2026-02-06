# Contributing to Pairwise

Thank you for your interest in contributing to the Pairwise project! This is an open-source reverse engineering effort to provide free alternatives to proprietary GIS tools.

## Getting Started

1. Fork the repository
2. Clone your fork: `git clone https://github.com/YOUR_USERNAME/Pairwise.git`
3. Create a virtual environment: `python -m venv venv`
4. Activate it: `source venv/bin/activate` (Linux/Mac) or `venv\Scripts\activate` (Windows)
5. Install in development mode: `pip install -e .[dev,geo]`

## Development Setup

Install all dependencies including development tools:

```bash
pip install -e .[dev,geo]
```

This installs:
- Core dependencies (numpy)
- Geospatial dependencies (geopandas, shapely)
- Development tools (pytest, pytest-cov)

## Running Tests

Run all tests:

```bash
python -m unittest discover tests
```

Run specific test module:

```bash
python -m unittest tests.test_core -v
```

## Code Style

- Follow PEP 8 guidelines
- Use descriptive variable names
- Add docstrings to all public functions and classes
- Include type hints where appropriate

## Adding New Features

1. Create a new branch: `git checkout -b feature/your-feature-name`
2. Implement your feature with tests
3. Run tests to ensure nothing breaks
4. Update documentation (README.md, docstrings)
5. Commit with clear messages
6. Push and create a pull request

## Testing Requirements

- All new features must include unit tests
- Tests should cover both success and failure cases
- Maintain or improve test coverage
- Tests must pass on all supported Python versions (3.7+)

## Documentation

- Update README.md for major changes
- Add docstrings following NumPy style
- Include usage examples for new features
- Update examples/ directory if adding new functionality

## Reverse Engineering Guidelines

This project reverse engineers ESRI's pairwise functionality:

1. **Study the behavior**: Understand how ESRI tools work
2. **Implement independently**: Write original code, don't copy
3. **Document sources**: Reference ESRI documentation for clarity
4. **Test thoroughly**: Ensure behavior matches expected patterns
5. **Stay legal**: Only use publicly available information

## Pull Request Process

1. Ensure all tests pass
2. Update documentation
3. Add yourself to contributors if this is your first contribution
4. Create a clear PR description explaining:
   - What the change does
   - Why it's needed
   - How to test it

## Questions?

Open an issue for:
- Bug reports
- Feature requests
- Documentation improvements
- Questions about the project

## Code of Conduct

- Be respectful and inclusive
- Welcome newcomers
- Focus on constructive feedback
- Help others learn

## License

By contributing, you agree that your contributions will be licensed under the MIT License.
