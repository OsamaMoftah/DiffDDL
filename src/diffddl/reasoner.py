"""Trainable DDL reasoner combining neural and symbolic reasoning.

This module contains the high-level reasoning components of DiffDDL. The core
idea is a hybrid architecture: a neural encoder learns rich representations of
input predicates, while a symbolic rule layer learns which predicates matter and
what kind of norm (obligation, permission, or prohibition) they should produce.

For legal-tech practitioners, this means you can:

- Encode facts about a case or transaction as predicates.
- Let the system discover which combinations of facts trigger which norms.
- Train the whole system end-to-end from labeled outcomes.
- Ask the system to explain *why* it reached a given decision.
"""

import torch
import torch.nn as nn
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from diffddl.ddl import DeonticOp, DiffDDL


@dataclass
class DDLResult:
    """The outcome of a single reasoning step.

    Attributes:
        decision: Discrete choice (0=ALLOW, 1=ALLOW_WITH_OBLIGATIONS, 2=BLOCK)
        obligation_strength: How strongly the obligation signal fired
        permission_strength: How strongly the permission signal fired
        prohibition_strength: How strongly the prohibition signal fired
        conflict_score: Degree of overlap / contradiction among operators
        decided_action: Human-readable action labels
        decision_logits: Raw model scores before discretization
    """
    decision: torch.Tensor
    obligation_strength: torch.Tensor
    permission_strength: torch.Tensor
    prohibition_strength: torch.Tensor
    conflict_score: torch.Tensor
    decided_action: List[str]
    decision_logits: torch.Tensor

    def to_dict(self) -> Dict:
        return {
            "decision": self.decision.item() if self.decision.numel() == 1 else self.decision.tolist(),
            "obligation_strength": self.obligation_strength.item(),
            "permission_strength": self.permission_strength.item(),
            "prohibition_strength": self.prohibition_strength.item(),
            "conflict_score": self.conflict_score.item(),
        }


class DifferentiableReasoner(nn.Module):
    """A hybrid neural-symbolic reasoner for deontic logic.

    This reasoner has two pathways that work together:

    1. **Neural encoder** — a small feed-forward network that learns deep
       representations of the input predicates.
    2. **Symbolic rule layer** — each rule learns a pattern over predicates
       (its antecedent) and a consequent type (obligation, permission, or
       prohibition). Rules fire softly: the closer the input matches the rule's
       antecedent, the more strongly the rule contributes to the final decision.

    The outputs of both pathways are combined and fed into a shared decision
    head that produces the three deontic signals: obligation, permission, and
    prohibition. A conflict-resolution layer then picks the final action.

    Parameters:
        n_predicates: How many input predicates the reasoner expects.
        hidden_dim: Size of the neural encoder's hidden layers.
        n_rules: How many symbolic rules the reasoner can learn.
        fuzzy: Whether to use fuzzy logic semantics.
        temperature: Sharpness of soft operators.
    """

    def __init__(
        self,
        n_predicates: int = 10,
        hidden_dim: int = 32,
        n_rules: int = 5,
        fuzzy: bool = True,
        temperature: float = 2.0,
    ):
        super().__init__()
        self.n_predicates = n_predicates
        self.n_rules = n_rules

        self.ddl = DiffDDL(temperature=temperature, fuzzy=fuzzy)

        # Neural branch
        self.predicate_encoder = nn.Sequential(
            nn.Linear(n_predicates, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.decision_head = nn.Linear(hidden_dim, 3)

        # Symbolic rule branch
        # Each rule learns which predicates it cares about
        self.rule_antecedents = nn.Parameter(torch.randn(n_rules, n_predicates) * 0.1)
        # Each rule learns what kind of norm it produces
        self.rule_consequents = nn.Parameter(torch.randn(n_rules, 3))
        # How strongly each rule matters overall
        self.rule_weights = nn.Parameter(torch.ones(n_rules))

        self.operator_weights = nn.Parameter(torch.tensor([1.0, 1.0, 1.0]))

    def _compute_rule_activations(
        self,
        predicates: torch.Tensor,
        external_activations: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute how strongly each rule fires for the given predicates.

        Returns a tensor of shape (batch_size, n_rules).
        """
        if external_activations is not None:
            batch_size = predicates.shape[0]
            return external_activations.expand(batch_size, -1)

        # Soft pattern matching: how well does the input match each rule?
        rule_logits = torch.matmul(predicates, self.rule_antecedents.T)  # (batch, n_rules)
        rule_match = torch.sigmoid(rule_logits)
        rule_strength = torch.sigmoid(self.rule_weights)  # (n_rules,)
        return rule_match * rule_strength  # (batch, n_rules)

    def forward(
        self,
        predicates: torch.Tensor,
        rule_activations: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run a forward pass through the reasoner.

        Parameters:
            predicates: Input predicates of shape (batch_size, n_predicates)
            rule_activations: Optional pre-computed rule activations

        Returns:
            A tuple of (obligation, permission, prohibition, decision_logits,
            raw_rule_activations).
        """
        batch_size = predicates.shape[0]

        # Symbolic rule branch
        raw_rule_acts = self._compute_rule_activations(predicates, rule_activations)
        rule_types = torch.softmax(self.rule_consequents, dim=-1)  # (n_rules, 3)

        # Aggregate rule contributions by operator type
        o_from_rules = (raw_rule_acts * rule_types[:, 0]).sum(dim=-1)  # (batch,)
        p_from_rules = (raw_rule_acts * rule_types[:, 1]).sum(dim=-1)
        f_from_rules = (raw_rule_acts * rule_types[:, 2]).sum(dim=-1)

        # Neural branch
        encoded = self.predicate_encoder(predicates)
        neural_logits = self.decision_head(encoded)  # (batch, 3)

        # Combine both pathways
        combined_logits = neural_logits + torch.stack([o_from_rules, p_from_rules, f_from_rules], dim=-1)

        w_o, w_p, w_f = self.operator_weights
        obligation = torch.sigmoid(combined_logits[:, 0] * w_o)
        permission = torch.sigmoid(combined_logits[:, 1] * w_p)
        prohibition = torch.sigmoid(combined_logits[:, 2] * w_f)

        return obligation, permission, prohibition, combined_logits, raw_rule_acts

    def reason(
        self,
        predicates: torch.Tensor,
        return_probs: bool = True,
    ) -> DDLResult:
        """Run the full reasoning pipeline and return a structured result.

        Parameters:
            predicates: Input tensor of shape (batch_size, n_predicates)
                or a single vector of shape (n_predicates,).
            return_probs: Whether to apply an extra sigmoid to the outputs.

        Returns:
            A DDLResult containing the decision, operator strengths, conflict
            score, and human-readable action labels.
        """
        if predicates.dim() == 1:
            predicates = predicates.unsqueeze(0)

        obligation, permission, prohibition, decision_logits, _ = self.forward(predicates)

        if return_probs:
            obligation = torch.sigmoid(obligation)
            permission = torch.sigmoid(permission)
            prohibition = torch.sigmoid(prohibition)

        conflict = self.ddl.conflict_score(obligation, permission, prohibition)

        decision = self.ddl.resolve_conflict(
            obligation, permission, prohibition,
            priority_weights=torch.tensor([2.0, 1.0, 3.0])
        )

        decided_actions = []
        for d in decision.tolist():
            if d == 0:
                decided_actions.append("ALLOW")
            elif d == 1:
                decided_actions.append("ALLOW_WITH_OBLIGATIONS")
            else:
                decided_actions.append("BLOCK")

        return DDLResult(
            decision=decision,
            obligation_strength=obligation,
            permission_strength=permission,
            prohibition_strength=prohibition,
            conflict_score=conflict,
            decided_action=decided_actions,
            decision_logits=decision_logits,
        )

    def explain(
        self,
        result: DDLResult,
        predicates: Optional[torch.Tensor] = None,
        predicate_names: Optional[List[str]] = None,
        top_k: int = 3,
        rule_activation_threshold: float = 0.2,
    ) -> Dict[str, Any]:
        """Explain a reasoning result in plain language.

        This is one of the most important features for legal-tech and
        compliance use cases. It turns the model's internal state into a
        human-readable report that answers:

        - What was the final decision?
        - Why was that decision reached?
        - Which rules were active?
        - Were there conflicting signals?

        Parameters:
            result: The DDLResult to explain.
            predicates: The original input predicates (needed to inspect rules).
            predicate_names: Optional names for each predicate dimension.
            top_k: How many top predicates to show per active rule.
            rule_activation_threshold: Minimum rule activation to include.

        Returns:
            A dictionary with keys: ``summary``, ``decision_rationale``,
            ``active_rules``, and ``conflict_assessment``.
        """
        if predicates is not None and predicates.dim() == 1:
            predicates = predicates.unsqueeze(0)

        op_names = ["OBLIGATION", "PERMISSION", "PROHIBITION"]
        action_names = {0: "ALLOW", 1: "ALLOW_WITH_OBLIGATIONS", 2: "BLOCK"}

        # Decision summary
        d_val = result.decision.item() if result.decision.numel() == 1 else result.decision[0].item()
        summary = (
            f"Decision: {action_names.get(int(d_val), 'UNKNOWN')} | "
            f"O={result.obligation_strength.item():.2f} "
            f"P={result.permission_strength.item():.2f} "
            f"F={result.prohibition_strength.item():.2f}"
        )

        # Rationale based on dominant operator
        if int(d_val) == 0:
            rationale = "Permission signal dominates; no strong prohibitions or obligations."
        elif int(d_val) == 1:
            rationale = "Obligation signal dominates; action permitted but with conditions."
        else:
            rationale = "Prohibition signal dominates; action is blocked."

        # Active rules
        active_rules: List[Dict[str, Any]] = []
        if predicates is not None:
            with torch.no_grad():
                _, _, _, _, raw_acts = self.forward(predicates)
                acts = raw_acts[0]  # first sample
                rule_types = torch.softmax(self.rule_consequents, dim=-1)

            for r in range(self.n_rules):
                act = acts[r].item()
                if act < rule_activation_threshold:
                    continue
                type_idx = int(torch.argmax(rule_types[r]).item())

                # Top contributing predicates for this rule
                antecedent = self.rule_antecedents[r].detach()
                contrib = torch.abs(antecedent)
                top_vals, top_idx = torch.topk(contrib, k=min(top_k, self.n_predicates))

                pred_desc = []
                for val, idx_p in zip(top_vals.tolist(), top_idx.tolist()):
                    name = predicate_names[idx_p] if predicate_names else f"pred_{idx_p}"
                    sign = "+" if antecedent[idx_p].item() > 0 else "-"
                    pred_desc.append(f"{name}({sign})")

                active_rules.append({
                    "rule_id": r,
                    "activation": round(act, 3),
                    "consequent": op_names[type_idx],
                    "top_predicates": pred_desc,
                })

        # Conflict assessment
        cs = result.conflict_score.item() if result.conflict_score.numel() == 1 else result.conflict_score[0].item()
        if cs > 1.5:
            conflict_assessment = f"High conflict detected ({cs:.2f}). Operators are strongly contradictory."
        elif cs > 0.5:
            conflict_assessment = f"Moderate conflict ({cs:.2f}). Some tension between operators."
        else:
            conflict_assessment = f"Low conflict ({cs:.2f}). Operators are largely aligned."

        return {
            "summary": summary,
            "decision_rationale": rationale,
            "active_rules": active_rules,
            "conflict_assessment": conflict_assessment,
        }

    def save_rules(self, path: str) -> None:
        """Save the learned symbolic rules to disk.

        This is useful when you have trained a compliance model and want to
        checkpoint its rules for reuse, versioning, or deployment.

        Parameters:
            path: File path (e.g. ``rules.pt``)
        """
        torch.save(
            {
                "rule_antecedents": self.rule_antecedents.detach(),
                "rule_consequents": self.rule_consequents.detach(),
                "rule_weights": self.rule_weights.detach(),
                "n_predicates": self.n_predicates,
                "n_rules": self.n_rules,
            },
            path,
        )

    def load_rules(self, path: str) -> None:
        """Load previously saved symbolic rules from disk.

        Parameters:
            path: File path previously written by ``save_rules()``.
        """
        checkpoint = torch.load(path, weights_only=False)
        if checkpoint.get("n_predicates") != self.n_predicates:
            raise ValueError(
                f"Checkpoint predicates {checkpoint['n_predicates']} != "
                f"model predicates {self.n_predicates}"
            )
        if checkpoint.get("n_rules") != self.n_rules:
            raise ValueError(
                f"Checkpoint rules {checkpoint['n_rules']} != "
                f"model rules {self.n_rules}"
            )
        self.rule_antecedents.data = checkpoint["rule_antecedents"]
        self.rule_consequents.data = checkpoint["rule_consequents"]
        self.rule_weights.data = checkpoint["rule_weights"]


class TrainableDDLReasoner(nn.Module):
    """A convenience wrapper around DifferentiableReasoner for training.

    It bundles the reasoner with a standard loss function and delegates
    explainability and serialization to the underlying reasoner.
    """

    def __init__(
        self,
        n_predicates: int = 10,
        hidden_dim: int = 32,
        n_rules: int = 5,
    ):
        super().__init__()
        self.reasoner = DifferentiableReasoner(
            n_predicates=n_predicates,
            hidden_dim=hidden_dim,
            n_rules=n_rules,
        )

    def forward(self, predicates: torch.Tensor) -> DDLResult:
        return self.reasoner.reason(predicates)

    def loss(
        self,
        predicates: torch.Tensor,
        target_decisions: torch.Tensor,
        penalty_conflicts: bool = True,
        conflict_weight: float = 0.1,
    ) -> torch.Tensor:
        """Compute a training loss.

        The loss combines cross-entropy on the target decision with an optional
        penalty for internal conflict. The conflict penalty encourages the model
        to learn rules that are internally consistent rather than contradictory.

        Parameters:
            predicates: Input predicates.
            target_decisions: Ground-truth decisions (0=ALLOW, 1=OBLIGATIONS, 2=BLOCK).
            penalty_conflicts: Whether to add a conflict penalty.
            conflict_weight: How strongly to weight the conflict term.
        """
        result = self.forward(predicates)

        decision_loss = nn.functional.cross_entropy(
            result.decision_logits,
            target_decisions.long(),
        )

        total_loss = decision_loss

        if penalty_conflicts:
            total_loss = total_loss + conflict_weight * result.conflict_score.mean()

        return total_loss

    def explain(
        self,
        result: DDLResult,
        predicates: Optional[torch.Tensor] = None,
        predicate_names: Optional[List[str]] = None,
        top_k: int = 3,
        rule_activation_threshold: float = 0.2,
    ) -> Dict[str, Any]:
        """See :meth:`DifferentiableReasoner.explain`."""
        return self.reasoner.explain(
            result=result,
            predicates=predicates,
            predicate_names=predicate_names,
            top_k=top_k,
            rule_activation_threshold=rule_activation_threshold,
        )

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
