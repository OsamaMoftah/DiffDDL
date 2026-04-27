"""GDPR Compliance Checker using DiffDDL.

This example demonstrates how DiffDDL can be applied to a real-world
regulatory reasoning task: determining whether a data-processing operation
is compliant with the EU General Data Protection Regulation (GDPR).

Predicates encode factual conditions about the processing activity.
Rules encode deontic constraints derived from GDPR articles.
The DifferentiableReasoner learns to classify operations as:
  - ALLOW (processing permitted)
  - ALLOW_WITH_OBLIGATIONS (processing permitted but subject to conditions)
  - BLOCK (processing prohibited)
"""

import torch

from diffddl import DiffDDL, DeonticOp
from diffddl.reasoner import DifferentiableReasoner, TrainableDDLReasoner
from diffddl.symbolic import SymbolicConverter

# ---------------------------------------------------------------------------
# 1. Define predicates for GDPR scenarios
# ---------------------------------------------------------------------------

PREDICATE_NAMES = [
    "has_consent",           # Data subject gave explicit consent
    "is_sensitive_data",     # Special category data (Art. 9)
    "has_legal_basis",       # Another legal basis exists (contract, vital interest, etc.)
    "is_public_figure",      # Publicly available data about a public figure
    "data_subject_rights_exercised",  # Subject has objected or requested erasure
    "has_dpa_notification",  # Data Protection Authority was notified
    "adequate_protection",   # Third-country transfer has adequate protection
    "is_child_under_16",     # Subject is a child below 16 (Art. 8)
    "parental_consent",      # Parental consent obtained for child
    "is_profiling",          # Automated decision-making / profiling (Art. 22)
]

N_PREDICATES = len(PREDICATE_NAMES)

# ---------------------------------------------------------------------------
# 2. Define symbolic GDPR rules
# ---------------------------------------------------------------------------

GDPR_RULES = [
    # Rule 1: If sensitive data AND no consent AND no legal basis -> PROHIBITION
    (
        ["is_sensitive_data"],
        DeonticOp.PROHIBITION,
    ),
    # Rule 2: If has consent -> PERMISSION
    (
        ["has_consent"],
        DeonticOp.PERMISSION,
    ),
    # Rule 3: If has legal basis -> PERMISSION
    (
        ["has_legal_basis"],
        DeonticOp.PERMISSION,
    ),
    # Rule 4: If data subject rights exercised -> PROHIBITION (must stop)
    (
        ["data_subject_rights_exercised"],
        DeonticOp.PROHIBITION,
    ),
    # Rule 5: If child under 16 AND no parental consent -> PROHIBITION
    (
        ["is_child_under_16"],
        DeonticOp.PROHIBITION,
    ),
    # Rule 6: If parental consent -> PERMISSION
    (
        ["parental_consent"],
        DeonticOp.PERMISSION,
    ),
    # Rule 7: If profiling -> OBLIGATION (must provide human intervention)
    (
        ["is_profiling"],
        DeonticOp.OBLIGATION,
    ),
]


def scenario_to_tensor(scenario_dict: dict) -> torch.Tensor:
    """Convert a scenario dictionary to a predicate tensor."""
    converter = SymbolicConverter()
    return converter.predicate_to_tensor(scenario_dict, PREDICATE_NAMES)


def evaluate_scenario(reasoner, scenario_dict: dict, label: str = ""):
    """Run a single scenario through the reasoner and print results."""
    predicates = scenario_to_tensor(scenario_dict).unsqueeze(0)
    result = reasoner.reason(predicates)
    explanation = reasoner.explain(
        result,
        predicates=predicates,
        predicate_names=PREDICATE_NAMES,
        top_k=3,
        rule_activation_threshold=0.15,
    )

    print(f"\n{'=' * 60}")
    print(f"Scenario: {label}")
    print(f"{'=' * 60}")
    print(f"Predicates:")
    for name in PREDICATE_NAMES:
        val = scenario_dict.get(name, False)
        print(f"  {'[x]' if val else '[ ]'} {name}")
    print(f"\nDecision: {result.decided_action[0]}")
    print(f"  O={result.obligation_strength.item():.3f}  "
          f"P={result.permission_strength.item():.3f}  "
          f"F={result.prohibition_strength.item():.3f}")
    print(f"\nExplanation:")
    print(f"  {explanation['summary']}")
    print(f"  {explanation['decision_rationale']}")
    print(f"  {explanation['conflict_assessment']}")
    if explanation["active_rules"]:
        print(f"\n  Active Rules:")
        for rule in explanation["active_rules"]:
            print(f"    Rule {rule['rule_id']}: {rule['consequent']} "
                  f"(activation={rule['activation']})")
            print(f"      Predicates: {', '.join(rule['top_predicates'])}")
    else:
        print(f"\n  No rules strongly activated.")


# ---------------------------------------------------------------------------
# 3. Run demo scenarios
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("GDPR Compliance Checker with DiffDDL")
    print("=" * 60)

    # Initialize reasoner
    reasoner = DifferentiableReasoner(
        n_predicates=N_PREDICATES,
        hidden_dim=32,
        n_rules=8,
        fuzzy=True,
        temperature=2.0,
    )

    # Scenario A: Legitimate business processing with consent
    scenario_a = {
        "has_consent": True,
        "is_sensitive_data": False,
        "has_legal_basis": True,
        "is_public_figure": False,
        "data_subject_rights_exercised": False,
        "has_dpa_notification": False,
        "adequate_protection": True,
        "is_child_under_16": False,
        "parental_consent": False,
        "is_profiling": False,
    }

    # Scenario B: Sensitive health data without consent
    scenario_b = {
        "has_consent": False,
        "is_sensitive_data": True,
        "has_legal_basis": False,
        "is_public_figure": False,
        "data_subject_rights_exercised": False,
        "has_dpa_notification": False,
        "adequate_protection": False,
        "is_child_under_16": False,
        "parental_consent": False,
        "is_profiling": False,
    }

    # Scenario C: Profiling with consent (requires human intervention obligation)
    scenario_c = {
        "has_consent": True,
        "is_sensitive_data": False,
        "has_legal_basis": True,
        "is_public_figure": False,
        "data_subject_rights_exercised": False,
        "has_dpa_notification": True,
        "adequate_protection": True,
        "is_child_under_16": False,
        "parental_consent": False,
        "is_profiling": True,
    }

    # Scenario D: Child's data without parental consent
    scenario_d = {
        "has_consent": False,
        "is_sensitive_data": False,
        "has_legal_basis": True,
        "is_public_figure": False,
        "data_subject_rights_exercised": False,
        "has_dpa_notification": False,
        "adequate_protection": True,
        "is_child_under_16": True,
        "parental_consent": False,
        "is_profiling": False,
    }

    # Scenario E: Data subject exercised right to object
    scenario_e = {
        "has_consent": True,
        "is_sensitive_data": False,
        "has_legal_basis": True,
        "is_public_figure": True,
        "data_subject_rights_exercised": True,
        "has_dpa_notification": True,
        "adequate_protection": True,
        "is_child_under_16": False,
        "parental_consent": False,
        "is_profiling": False,
    }

    evaluate_scenario(reasoner, scenario_a, "A: Standard processing with consent")
    evaluate_scenario(reasoner, scenario_b, "B: Sensitive data without consent")
    evaluate_scenario(reasoner, scenario_c, "C: Profiling with consent (Art. 22)")
    evaluate_scenario(reasoner, scenario_d, "D: Child data without parental consent (Art. 8)")
    evaluate_scenario(reasoner, scenario_e, "E: Subject exercised right to object")

    # -----------------------------------------------------------------------
    # 4. Trainable example: learn from synthetic compliance data
    # -----------------------------------------------------------------------
    print(f"\n{'=' * 60}")
    print("Training demo: learning compliance from synthetic data")
    print(f"{'=' * 60}")

    trainable = TrainableDDLReasoner(
        n_predicates=N_PREDICATES,
        hidden_dim=32,
        n_rules=8,
    )

    # Synthetic training data: [predicates] -> target_decision
    # We'll use the 5 scenarios above as training examples
    train_scenarios = [scenario_a, scenario_b, scenario_c, scenario_d, scenario_e]
    train_targets = torch.tensor([0, 2, 1, 2, 2])  # allow, block, oblig, block, block

    train_tensors = torch.stack([
        scenario_to_tensor(s) for s in train_scenarios
    ])

    optimizer = torch.optim.Adam(trainable.parameters(), lr=0.05)

    for epoch in range(200):
        optimizer.zero_grad()
        loss = trainable.loss(train_tensors, train_targets)
        loss.backward()
        optimizer.step()

        if epoch % 40 == 0:
            with torch.no_grad():
                result = trainable.forward(train_tensors)
                preds = result.decision.tolist()
                acc = sum(1 for p, t in zip(preds, train_targets.tolist()) if p == t) / len(preds)
            print(f"Epoch {epoch:03d} | Loss: {loss.item():.4f} | Train Acc: {acc:.2f}")

    print("\nPost-training evaluation on scenarios:")
    for scenario, target in zip(train_scenarios, train_targets.tolist()):
        label = {0: "ALLOW", 1: "ALLOW_WITH_OBLIGATIONS", 2: "BLOCK"}[target]
        pred = trainable.forward(scenario_to_tensor(scenario).unsqueeze(0))
        print(f"  Target={label} | Predicted={pred.decided_action[0]}")

    # Save learned rules
    trainable.save_rules("gdpr_learned_rules.pt")
    print("\nSaved learned rules to gdpr_learned_rules.pt")
