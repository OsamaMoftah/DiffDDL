# DiffDDL

[![Tests](https://github.com/OsamaMoftah/DiffDDL/actions/workflows/tests.yml/badge.svg)](https://github.com/OsamaMoftah/DiffDDL/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-%3E%3D2.0.0-EE4C2C.svg)](https://pytorch.org/)

**Rules you can read, test and train.**

Contracts and policies come down to three things: what someone *must* do, what they *may* do and what they *must not* do. DiffDDL is a small PyTorch library for rules of that kind. You can write the rules by hand, learn them from examples, or start with your own and let training adjust them.

The rules make the whole decision. There is no neural network beside them, so when DiffDDL tells you which rules led to an answer, those numbers are the ones that produced it.

**Demo:** open [`docs/index.html`](docs/index.html) in a browser, paste a contract clause, and switch rules on and off to see what the answer depended on.

## Install

```bash
git clone https://github.com/OsamaMoftah/DiffDDL.git
cd DiffDDL
pip install -e ".[dev]"
```

## Write rules by hand

```python
import torch
from diffddl import DeonticOp, DifferentiableReasoner

facts = ["has_consent", "is_child", "parental_consent"]

reasoner = DifferentiableReasoner.from_rules([
    (["has_consent"], DeonticOp.PERMISSION),
    (["is_child", "not parental_consent"], DeonticOp.PROHIBITION),
], facts)

case = torch.tensor([1.0, 1.0, 0.0])
result = reasoner.reason(case)
print(result.decided_action)                       # ['BLOCK']
print(reasoner.explain(result, case, facts))       # which rules, and how much each added
```

`"not parental_consent"` is an exception: when that fact is present, the rule stops firing. If rules disagree, the higher total wins. Prohibitions start stronger than obligations, and obligations stronger than permissions. You can give a rule its own strength as a third value.

## Learn rules from examples

```python
from diffddl import TrainableDDLReasoner

model = TrainableDDLReasoner(n_predicates=40, n_rules=12)
model.fit(x, y, sparsity=2e-4, max_facts=6)        # y: 0 allow, 1 allow with obligations, 2 block
model.reasoner.export_rules(fact_names)            # the complete model, as plain data
```

`max_facts` limits how many facts each rule may use. To adjust hand-written rules instead, pass them in with `TrainableDDLReasoner(reasoner=...)`. [`examples/gdpr_compliance.py`](examples/gdpr_compliance.py) does this with a few simplified GDPR rules.

## How a decision is made

1. A rule adds up the weights of the facts that are present. Positive weights support it and negative weights hold it back.
2. A sigmoid turns that sum into a firing level between 0 and 1, which is multiplied by the rule's strength.
3. Each rule adds its result to one norm: permission, obligation or prohibition. The highest total wins.

## Test on real contracts

The task: given a clause that a lawyer highlighted, say whether it is mainly a permission, an obligation or a prohibition. The clauses come from [CUAD](https://github.com/TheAtticusProject/cuad), using its own split between training and test contracts. The test set has 978 clauses from 85 contracts.

| Method | Accuracy | 95% range |
|---|---|---|
| Always the commonest type | 42.8% | 37.4 to 47.9 |
| Fixed keyword rules | 68.1% | 64.7 to 72.0 |
| **DiffDDL**, 12 rules, up to 6 facts each | **84.4%** | 81.4 to 87.0 |
| Logistic regression on the same 40 facts | 85.5% | 82.5 to 88.1 |
| Logistic regression on the full text | 90.3% | 88.0 to 92.4 |

DiffDDL's figure is the average of five random starts. All the figures are in [`benchmarks/results.json`](benchmarks/results.json), and the steps to repeat the test are at the top of [`benchmarks/cuad.py`](benchmarks/cuad.py).

Before you rely on these numbers:

- CUAD sorts clauses by topic and has no must, may or must not labels. We derived them from 20 of its 41 topics, and no lawyer has checked that mapping.
- The clauses were already picked out by lawyers. Finding them in a full contract is a harder problem that this test doesn't cover.
- If accuracy is all you need, the ordinary text classifier is better. DiffDDL is for when you also need to see and test the reasons.

## Limits

- The facts have to come from somewhere. The demo uses 40 word patterns, which miss meaning: it reads "may assign without the consent of the other party" as a prohibition.
- Rules compete by strength. There is no formal legal hierarchy, such as a national law overriding a contract.
- This is research code and not legal advice.

## Also in the library

`DiffDDL` has the soft logic building blocks (`soft_and`, `soft_or`, `soft_not`, `soft_implies`) and the operators `obligation`, `permission` and `prohibition`. `SymbolicConverter` turns named facts into tensors.

## Citation

```bibtex
@software{diffddl,
  title = {DiffDDL: Differentiable Defeasible Deontic Logic},
  author = {Moftah},
  version = {0.2.0},
  year = {2026},
  url = {https://github.com/OsamaMoftah/DiffDDL},
}
```

## License

MIT. CUAD is published by The Atticus Project under CC BY 4.0.
