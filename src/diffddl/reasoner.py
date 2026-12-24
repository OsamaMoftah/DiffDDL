"""Trainable reasoner in which readable rules make the whole decision.

Every rule looks at a set of named facts and argues for exactly one norm:
permission, obligation or prohibition. The score of a norm is the sum of what
its rules contribute, and the highest score wins. Nothing else feeds the
decision, so the contributions reported by :meth:`DifferentiableReasoner.explain`
are the arithmetic behind the answer, not a description added afterwards.
"""

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from diffddl.ddl import DeonticOp, DiffDDL

ACTIONS = ["ALLOW", "ALLOW_WITH_OBLIGATIONS", "BLOCK"]
# Position in this list is the decision number: 0, 1 or 2.
NORMS = [DeonticOp.PERMISSION, DeonticOp.OBLIGATION, DeonticOp.PROHIBITION]
DEFAULT_STRENGTHS = {
    DeonticOp.PERMISSION: 1.0,
    DeonticOp.OBLIGATION: 2.0,
    DeonticOp.PROHIBITION: 3.0,
}


def _inverse_softplus(value: float) -> float:
    return math.log(math.expm1(value))


@dataclass
class DDLResult:
    """The outcome of reasoning over a batch of cases.

    Attributes:
        decision: 0=ALLOW, 1=ALLOW_WITH_OBLIGATIONS, 2=BLOCK, one per case
        obligation_strength: Share of the evidence for an obligation (0 to 1)
        permission_strength: Share of the evidence for a permission (0 to 1)
        prohibition_strength: Share of the evidence for a prohibition (0 to 1)
        conflict_score: Runner-up share divided by the winner's. Near 0 means
            one norm clearly won; near 1 means it was almost a tie.
        decided_action: Human-readable action labels
        decision_logits: Raw scores in decision order (permission, obligation,
            prohibition). Each is the sum of its rules' contributions.
    """
    decision: torch.Tensor
    obligation_strength: torch.Tensor
    permission_strength: torch.Tensor
    prohibition_strength: torch.Tensor
    conflict_score: torch.Tensor
    decided_action: List[str]
    decision_logits: torch.Tensor

    def to_dict(self) -> Dict:
        def plain(t: torch.Tensor):
            return t.item() if t.numel() == 1 else t.tolist()

        return {
            "decision": plain(self.decision),
            "obligation_strength": plain(self.obligation_strength),
            "permission_strength": plain(self.permission_strength),
            "prohibition_strength": plain(self.prohibition_strength),
            "conflict_score": plain(self.conflict_score),
        }


class DifferentiableReasoner(nn.Module):
    """A set of weighted rules that can be written by hand, learned, or both.

    A rule fires between 0 and 1 depending on which facts are present. A
    positive weight means the fact supports the rule; a negative weight means
    the fact is an exception that holds the rule back. The firing level times
    the rule's strength is added to the score of the rule's norm.

    Parameters:
        n_predicates: How many facts describe a case.
        n_rules: How many rules to learn. Rules are dealt out in turn to
            permission, obligation and prohibition, so use at least 3.
    """

    def __init__(self, n_predicates: int = 10, n_rules: int = 6):
        super().__init__()
        if n_rules < 1:
            raise ValueError("n_rules must be at least 1")
        self.n_predicates = n_predicates
        self.n_rules = n_rules
        self.rule_antecedents = nn.Parameter(torch.randn(n_rules, n_predicates) * 0.1)
        self.rule_weights = nn.Parameter(torch.ones(n_rules))
        # Fixed, not learned: a rule stays almost silent (5%) until one of its
        # facts is present. A learned bias lets rules fire on nothing, which
        # makes them unreadable.
        self.register_buffer("rule_biases", torch.full((n_rules,), -3.0))
        self.register_buffer("rule_norms", torch.arange(n_rules) % 3)
        self.register_buffer("fact_mask", torch.ones(n_rules, n_predicates))

    @classmethod
    def from_rules(
        cls,
        rules: Sequence[Tuple],
        predicate_names: Sequence[str],
        sharpness: float = 10.0,
    ) -> "DifferentiableReasoner":
        """Build a reasoner from hand-written rules, ready to use or to train.

        Each rule is ``(conditions, operator)`` or ``(conditions, operator,
        strength)``. A rule fires when all its conditions hold. Write an
        exception as ``"not some_fact"``. By default prohibitions (3) outweigh
        obligations (2), which outweigh permissions (1).

        Example::

            DifferentiableReasoner.from_rules(
                [(["is_child", "not parental_consent"], DeonticOp.PROHIBITION)],
                predicate_names=["is_child", "parental_consent"],
            )
        """
        index = {name: i for i, name in enumerate(predicate_names)}
        model = cls(n_predicates=len(predicate_names), n_rules=len(rules))
        with torch.no_grad():
            model.rule_antecedents.zero_()
            for r, rule in enumerate(rules):
                conditions, operator = rule[0], rule[1]
                strength = rule[2] if len(rule) > 2 else DEFAULT_STRENGTHS[operator]
                if strength <= 0:
                    raise ValueError(f"Rule {r}: strength must be positive")
                if not conditions:
                    raise ValueError(f"Rule {r}: needs at least one condition")
                required = 0
                for condition in conditions:
                    negated = condition.startswith("not ")
                    name = condition[4:] if negated else condition
                    if name not in index:
                        raise ValueError(f"Rule {r}: unknown fact {name!r}")
                    model.rule_antecedents[r, index[name]] = -sharpness if negated else sharpness
                    required += not negated
                model.rule_biases[r] = -sharpness * (required - 0.5)
                model.rule_weights[r] = _inverse_softplus(strength)
                model.rule_norms[r] = NORMS.index(operator)
        return model

    def rule_activations(self, predicates: torch.Tensor) -> torch.Tensor:
        """How strongly each rule fires, from 0 to 1. Shape (batch, n_rules)."""
        weights = self.rule_antecedents * self.fact_mask
        return torch.sigmoid(predicates @ weights.T + self.rule_biases)

    def rule_contributions(self, predicates: torch.Tensor) -> torch.Tensor:
        """What each rule adds to its norm's score. Shape (batch, n_rules)."""
        return self.rule_activations(predicates) * F.softplus(self.rule_weights)

    def forward(self, predicates: torch.Tensor) -> torch.Tensor:
        """Scores in decision order: permission, obligation, prohibition."""
        return self.rule_contributions(predicates) @ F.one_hot(self.rule_norms, 3).to(predicates.dtype)

    def reason(self, predicates: torch.Tensor) -> DDLResult:
        """Decide one case, shape (n_predicates,), or a batch of them."""
        if predicates.dim() == 1:
            predicates = predicates.unsqueeze(0)
        scores = self.forward(predicates)
        shares = torch.softmax(scores, dim=-1)
        top2 = shares.topk(2, dim=-1).values
        decision = scores.argmax(dim=-1)
        return DDLResult(
            decision=decision,
            permission_strength=shares[:, 0],
            obligation_strength=shares[:, 1],
            prohibition_strength=shares[:, 2],
            conflict_score=top2[:, 1] / top2[:, 0],
            decided_action=[ACTIONS[d] for d in decision.tolist()],
            decision_logits=scores,
        )

    def simplify(self, max_facts: int) -> None:
        """Keep only the ``max_facts`` heaviest facts in each rule.

        Dropped facts stay dropped if you train further, so the usual pattern
        is to simplify and then train again to recover accuracy.
        """
        k = min(max_facts, self.n_predicates)
        keep = (self.rule_antecedents * self.fact_mask).abs().topk(k, dim=-1).indices
        kept = torch.zeros_like(self.fact_mask).scatter_(1, keep, 1.0)
        self.fact_mask.mul_(kept)

    def explain(
        self,
        result: DDLResult,
        predicates: Optional[torch.Tensor] = None,
        predicate_names: Optional[Sequence[str]] = None,
        top_k: int = 3,
        min_contribution: float = 0.05,
    ) -> Dict[str, Any]:
        """Explain one decision using the numbers that produced it.

        Parameters:
            result: A DDLResult for a single case.
            predicates: The facts of that case (needed to list the rules).
            predicate_names: Optional names for the facts.
            top_k: How many facts to show per rule.
            min_contribution: Hide rules that added less than this.

        Returns:
            ``summary``, ``decision_rationale``, ``active_rules`` (largest
            contribution first) and ``conflict_assessment``.
        """
        if result.decision.numel() != 1:
            raise ValueError("explain() takes one case at a time")
        winner = int(result.decision.item())
        shares = [result.permission_strength, result.obligation_strength, result.prohibition_strength]
        summary = f"Decision: {ACTIONS[winner]} | " + " ".join(
            f"{NORMS[i].value}={shares[i].item():.2f}" for i in (1, 0, 2)
        )

        active: List[Dict[str, Any]] = []
        rationale = f"The {NORMS[winner].name.lower()} rules had the highest total."
        if predicates is not None:
            facts = predicates.reshape(1, -1)
            with torch.no_grad():
                activations = self.rule_activations(facts)[0]
                contributions = self.rule_contributions(facts)[0]
                pushes = self.rule_antecedents * self.fact_mask * facts
            for r in contributions.argsort(descending=True).tolist():
                if contributions[r].item() < min_contribution:
                    continue
                order = pushes[r].abs().argsort(descending=True)[:top_k].tolist()
                active.append({
                    "rule_id": r,
                    "consequent": NORMS[int(self.rule_norms[r])].name,
                    "activation": round(activations[r].item(), 3),
                    "contribution": round(contributions[r].item(), 3),
                    "top_predicates": [
                        f"{predicate_names[i] if predicate_names else f'pred_{i}'}"
                        f"({'+' if pushes[r, i] > 0 else '-'})"
                        for i in order if pushes[r, i] != 0
                    ],
                })
            lead = next((a for a in active if a["consequent"] == NORMS[winner].name), None)
            if lead:
                rationale += f" Rule {lead['rule_id']} added the most ({lead['contribution']:.2f})."

        conflict = result.conflict_score.item()
        if conflict > 0.75:
            assessment = f"High conflict ({conflict:.2f}). This was nearly a tie."
        elif conflict > 0.4:
            assessment = f"Moderate conflict ({conflict:.2f}). Another norm had real support."
        else:
            assessment = f"Low conflict ({conflict:.2f}). One norm clearly won."

        return {
            "summary": summary,
            "decision_rationale": rationale,
            "active_rules": active,
            "conflict_assessment": assessment,
        }

    def export_rules(self, predicate_names: Optional[Sequence[str]] = None) -> List[Dict[str, Any]]:
        """The complete model as plain data: enough to recompute any decision."""
        weights = (self.rule_antecedents * self.fact_mask).detach()
        strengths = F.softplus(self.rule_weights).detach()
        return [
            {
                "norm": NORMS[int(self.rule_norms[r])].name,
                "strength": strengths[r].item(),
                "bias": self.rule_biases[r].item(),
                "facts": {
                    (predicate_names[i] if predicate_names else f"pred_{i}"): weights[r, i].item()
                    for i in weights[r].abs().argsort(descending=True).tolist()
                    if weights[r, i] != 0
                },
            }
            for r in range(self.n_rules)
        ]

    def save_rules(self, path: str) -> None:
        """Save the rules to disk (e.g. ``rules.pt``)."""
        torch.save(
            {
                "format": 2,
                "n_predicates": self.n_predicates,
                "n_rules": self.n_rules,
                "state": self.state_dict(),
            },
            path,
        )

    def load_rules(self, path: str) -> None:
        """Load rules written by :meth:`save_rules`."""
        checkpoint = torch.load(path, weights_only=True)
        if checkpoint.get("format") != 2:
            raise ValueError("This file was saved by DiffDDL 0.1 and cannot be loaded; please retrain.")
        for name in ("n_predicates", "n_rules"):
            if checkpoint[name] != getattr(self, name):
                raise ValueError(f"Checkpoint {name} {checkpoint[name]} != model {name} {getattr(self, name)}")
        self.load_state_dict(checkpoint["state"])


class TrainableDDLReasoner(nn.Module):
    """A DifferentiableReasoner with a loss and a training loop."""

    def __init__(
        self,
        n_predicates: int = 10,
        n_rules: int = 6,
        reasoner: Optional[DifferentiableReasoner] = None,
    ):
        super().__init__()
        self.reasoner = reasoner or DifferentiableReasoner(n_predicates, n_rules)

    def forward(self, predicates: torch.Tensor) -> DDLResult:
        return self.reasoner.reason(predicates)

    def loss(
        self,
        predicates: torch.Tensor,
        target_decisions: torch.Tensor,
        sparsity: float = 0.0,
    ) -> torch.Tensor:
        """Cross-entropy on the decision, plus an optional cost per unit of
        fact weight that pushes rules towards using fewer facts.

        Targets: 0=ALLOW, 1=ALLOW_WITH_OBLIGATIONS, 2=BLOCK.
        """
        r = self.reasoner
        loss = F.cross_entropy(r(predicates), target_decisions.long())
        if sparsity:
            loss = loss + sparsity * (r.rule_antecedents * r.fact_mask).abs().sum()
        return loss

    def fit(
        self,
        predicates: torch.Tensor,
        target_decisions: torch.Tensor,
        epochs: int = 400,
        lr: float = 0.03,
        sparsity: float = 0.0,
        max_facts: Optional[int] = None,
    ) -> "TrainableDDLReasoner":
        """Train on all cases at once. With ``max_facts``, then trim each rule
        in steps to that many facts, retraining for ``epochs // 3`` each time.
        """
        def run(steps: int) -> None:
            optimizer = torch.optim.Adam(self.parameters(), lr=lr)
            for _ in range(steps):
                optimizer.zero_grad()
                self.loss(predicates, target_decisions, sparsity).backward()
                optimizer.step()

        run(epochs)
        if max_facts is not None:
            sizes = {n for n in (20, 12, 8) if max_facts < n < self.reasoner.n_predicates}
            for size in sorted(sizes, reverse=True) + [max_facts]:
                self.reasoner.simplify(size)
                run(epochs // 3)
        return self

    def explain(self, *args, **kwargs) -> Dict[str, Any]:
        """See :meth:`DifferentiableReasoner.explain`."""
        return self.reasoner.explain(*args, **kwargs)

    def save_rules(self, path: str) -> None:
        """See :meth:`DifferentiableReasoner.save_rules`."""
        self.reasoner.save_rules(path)

    def load_rules(self, path: str) -> None:
        """See :meth:`DifferentiableReasoner.load_rules`."""
        self.reasoner.load_rules(path)


class SymbolicToDiffDDLConverter:
    """Convert hand-written symbolic rules into differentiable tensors.

    Useful when you already have rules expressed in symbolic form (for example,
    derived from a regulation or legal text) and want to initialize a
    DifferentiableReasoner with them before fine-tuning.
    """

    def __init__(self):
        self.ddl_ops = DiffDDL()

    def convert_rule(
        self,
        operator: DeonticOp,
        antecedent: torch.Tensor,
        consequent: torch.Tensor,
    ) -> torch.Tensor:
        """Apply a deontic operator to a symbolic rule."""
        if operator == DeonticOp.OBLIGATION:
            return self.ddl_ops.obligation(consequent)
        elif operator == DeonticOp.PERMISSION:
            return self.ddl_ops.permission(consequent)
        elif operator == DeonticOp.PROHIBITION:
            return self.ddl_ops.prohibition(consequent)

    def make_rule_trainable(
        self,
        base_tensor: torch.Tensor,
        learnable: bool = True,
    ) -> torch.Tensor:
        """Convert a fixed tensor into a learnable parameter."""
        if learnable and not base_tensor.requires_grad:
            return base_tensor.clone().requires_grad_(True)
        return base_tensor
