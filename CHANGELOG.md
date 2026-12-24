# Changelog

All notable changes to this project are recorded here.

This project follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/)
and [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.2.0] - Unreleased

### Fixed
- `reason()` returned BLOCK for every input, because a second sigmoid squeezed the scores before fixed priorities were applied.
- Training used a different class order from decisions, so permission and obligation were learned in swapped positions.
- `SymbolicConverter` made a prohibition weaker when its condition was met.
- `DDLResult.to_dict()` failed on batches.

### Changed (breaking)
- Rules now make the whole decision. The neural branch and its `hidden_dim`, `fuzzy` and `temperature` arguments are gone from the reasoners.
- `forward()` returns scores in decision order: permission, obligation, prohibition.
- Strengths are now shares that add up to 1, and `conflict_score` is the runner-up's share divided by the winner's.
- `explain()` reports each rule's exact contribution. `min_contribution` replaces `rule_activation_threshold`.
- `loss()` takes `sparsity` instead of the conflict penalty.
- Python 3.10 is now the oldest supported version, because GitHub no longer offers 3.9 for the automatic tests.
- Rule files saved by 0.1.0 can't be loaded. Loading no longer unpickles arbitrary objects.

### Added
- `DifferentiableReasoner.from_rules()` for hand-written rules with exceptions.
- `fit()`, `simplify()` and `export_rules()`.
- A repeatable benchmark on CUAD contracts, in `benchmarks/`.
- A browser demo, in `docs/`.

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
