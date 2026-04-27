# Contributing to DiffDDL

Thank you for taking the time to contribute. Whether you are improving the core logic, adding a new regulatory example, fixing a bug, or improving documentation, your help is welcome.

## Getting Started

1. **Open an issue** first if you are planning a significant change or new feature. This lets us align on direction before you invest time.
2. **Fork the repository** and create a focused branch:
   ```bash
   git checkout -b feature/your-feature-name
   ```
3. **Install the development environment:**
   ```bash
   pip install -e ".[dev]"
   ```
4. **Run the tests** to make sure everything is green:
   ```bash
   pytest -v
   ```
5. **Submit a pull request** with a clear description of what changed and why.

## Code Style

- Follow PEP 8.
- Use descriptive names. Remember: people from legal and policy backgrounds may read this code too.
- Add docstrings to public classes and functions. Explain *why* something exists, not just *what* it does.
- Preserve backward compatibility when possible.

## Testing

All new features should include tests in `tests/`. We use `pytest`. If you are adding a new regulatory example, consider including a small test that runs the example end-to-end to prevent regressions.

## Areas We Would Love Help With

- **More regulatory examples** — e.g., EU AI Act, HIPAA, financial compliance, or internal corporate policies.
- **Additional t-norms and conflict-resolution strategies** for different legal traditions or reasoning styles.
- **Visualization tools** for rule activation and conflict graphs.
- **Better natural-language explanations** — making the `explain()` output even more accessible to non-technical stakeholders.
- **Performance work** for larger rule bases and higher-dimensional predicates.

## License

By contributing, you agree that your contributions will be licensed under the MIT License.
