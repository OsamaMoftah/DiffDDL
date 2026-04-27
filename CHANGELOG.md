# Changelog

All notable changes to this project are recorded here.

This project follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/)
and [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2026-04-27

### Added
- Initial release of DiffDDL.
- Core `DiffDDL` class with soft logical operations (AND, OR, NOT, IMPLIES) and deontic operators (OBLIGATION, PERMISSION, PROHIBITION).
- `DifferentiableReasoner`, a neural-symbolic reasoner that learns rule antecedents and consequents end-to-end.
- `TrainableDDLReasoner` wrapper with cross-entropy loss and an optional conflict penalty.
- `SymbolicConverter` and `DiffDDLToSymbolicConverter` for translating between symbolic rules and differentiable tensors.
- `FuzzySetOperations` utility supporting product, min, and Lukasiewicz t-norms.
- `explain()` method on reasoners, producing human-readable summaries of decisions, active rules, and conflict levels.
- `save_rules()` and `load_rules()` for persisting learned rule parameters.
- GDPR compliance example (`examples/gdpr_compliance.py`) showing how to map regulatory conditions to predicates and train on compliance outcomes.
- Jupyter notebook demo (`examples/diffddl_demo.ipynb`) with runnable code cells.
- Test suite (`tests/test_ddl.py`) covering soft logic, operators, batched conflict resolution, rule serialization, and trainable loss.
- MIT license.

[0.1.0]: https://github.com/OsamaMoftah/diffddl/releases/tag/v0.1.0
