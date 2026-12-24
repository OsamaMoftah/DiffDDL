"""Simplified GDPR checks: hand-written rules, explained, then adjusted by training.

These six rules are a teaching example. They leave out most of the GDPR and
are not legal advice.
"""

import torch

from diffddl import DeonticOp, DifferentiableReasoner, SymbolicConverter, TrainableDDLReasoner

FACTS = [
    "has_consent",
    "is_sensitive_data",     # Special category data (Art. 9)
    "has_legal_basis",       # Contract, legal obligation, vital interest...
    "objected_or_erasure",   # Person objected or asked for erasure
    "is_child_under_16",     # Art. 8
    "parental_consent",
    "is_profiling",          # Automated decisions (Art. 22)
]

RULES = [
    (["has_consent"], DeonticOp.PERMISSION),
    (["has_legal_basis"], DeonticOp.PERMISSION),
    (["is_profiling"], DeonticOp.OBLIGATION, 2.5),
    (["is_sensitive_data", "not has_consent"], DeonticOp.PROHIBITION),
    (["objected_or_erasure"], DeonticOp.PROHIBITION),
    (["is_child_under_16", "not parental_consent"], DeonticOp.PROHIBITION),
]

SCENARIOS = [
    ("Ordinary processing with consent", ["has_consent", "has_legal_basis"], "ALLOW"),
    ("Health data without consent", ["is_sensitive_data"], "BLOCK"),
    ("Profiling with consent", ["has_consent", "has_legal_basis", "is_profiling"], "ALLOW_WITH_OBLIGATIONS"),
    ("Child, no parental consent", ["has_legal_basis", "is_child_under_16"], "BLOCK"),
    ("Child, parental consent given", ["has_consent", "is_child_under_16", "parental_consent"], "ALLOW"),
    ("Person objected", ["has_consent", "has_legal_basis", "objected_or_erasure"], "BLOCK"),
]

reasoner = DifferentiableReasoner.from_rules(RULES, FACTS)


def to_tensor(facts):
    return SymbolicConverter().predicate_to_tensor(dict.fromkeys(facts, True), FACTS)


def decide(facts):
    return reasoner.reason(to_tensor(facts))


if __name__ == "__main__":
    for name, facts, _ in SCENARIOS:
        result = decide(facts)
        why = reasoner.explain(result, to_tensor(facts), FACTS)
        print(f"{name}\n  {result.decided_action[0]}. {why['decision_rationale']}")
        for rule in why["active_rules"]:
            print(f"    rule {rule['rule_id']} {rule['consequent']} +{rule['contribution']} {rule['top_predicates']}")

    # Suppose reviewers keep allowing profiling when there is consent. Show the
    # rules those decisions and let training shift the balance between them.
    profiling = to_tensor(["has_consent", "has_legal_basis", "is_profiling"])
    cases = torch.stack([to_tensor(f) for _, f, _ in SCENARIOS])
    targets = torch.tensor([0, 2, 0, 2, 0, 2])
    TrainableDDLReasoner(reasoner=reasoner).fit(cases, targets, epochs=200)
    print("\nAfter training on the new decisions")
    print("  Profiling with consent:", reasoner.reason(profiling).decided_action[0])
