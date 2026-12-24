"""Symbolic DDL to differentiable conversion utilities.

This module helps you translate back and forth between the world of symbolic
rules (the kind a lawyer or policy writer might write) and the world of
differentiable tensors (the kind a neural network can train on).

For example, you might start with a regulation written in natural language,
encode its conditions as named predicates, and then use SymbolicConverter to
turn those predicates into tensors that DiffDDL can reason over.
"""

import torch
import torch.nn as nn
from typing import Dict, List, Tuple

from diffddl.ddl import DeonticOp, DiffDDL


class SymbolicConverter:
    """Convert symbolic rules and predicates into differentiable tensors.

    This is the bridge between human-readable policy and machine-learnable
    representations. You give it predicate dictionaries and rule definitions;
    it gives back tensors that can flow through a DiffDDL reasoner.
    """

    def __init__(self, fuzzy: bool = True, temperature: float = 1.0):
        """Initialize the converter.

        Parameters:
            fuzzy: Whether to use fuzzy logic semantics.
            temperature: Sharpness of soft operations.
        """
        self.ddl = DiffDDL(fuzzy=fuzzy, temperature=temperature)

    def predicate_to_tensor(
        self,
        predicate_dict: Dict[str, bool],
        predicate_order: List[str],
    ) -> torch.Tensor:
        """Turn a dictionary of named predicates into a numeric tensor.

        Parameters:
            predicate_dict: Mapping from predicate name to True/False.
            predicate_order: Ordered list of names defining the tensor layout.

        Returns:
            A tensor of shape (len(predicate_order),) with values 1.0 or 0.0.
        """
        values = []
        for name in predicate_order:
            val = predicate_dict.get(name, False)
            values.append(1.0 if val else 0.0)
        return torch.tensor(values, dtype=torch.float32)

    def rule_to_soft_logic(
        self,
        conditions: List[str],
        operator: DeonticOp,
        predicates_tensor: torch.Tensor,
        predicate_to_idx: Dict[str, int],
    ) -> torch.Tensor:
        """Evaluate a single symbolic rule against a set of predicates.

        Parameters:
            conditions: List of predicate names that form the rule's antecedent.
            operator: The deontic operator (OBLIGATION, PERMISSION, or PROHIBITION).
            predicates_tensor: The full predicate vector for the current case.
            predicate_to_idx: Mapping from predicate name to its index in the tensor.

        Returns:
            The result of applying the operator to the averaged conditions.
        """
        condition_tensors = []
        for cond in conditions:
            if cond in predicate_to_idx:
                idx = predicate_to_idx[cond]
                condition_tensors.append(predicates_tensor[idx])

        if not condition_tensors:
            return torch.tensor(0.0)

        antecedent = torch.stack(condition_tensors).mean()

        if operator == DeonticOp.OBLIGATION:
            return self.ddl.obligation(antecedent)
        elif operator == DeonticOp.PERMISSION:
            return self.ddl.permission(antecedent)
        elif operator == DeonticOp.PROHIBITION:
            # prohibition(x) is high when x is absent ("x is forbidden, and x is
            # low"). Here x is the rule's condition, so a met condition must
            # make the prohibition stronger.
            return self.ddl.prohibition(self.ddl.soft_not(antecedent))

    def batch_rules_to_tensor(
        self,
        rules: List[Tuple[List[str], DeonticOp]],
        predicates_tensor: torch.Tensor,
        predicate_to_idx: Dict[str, int],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Evaluate a batch of symbolic rules and group results by operator type.

        Parameters:
            rules: List of (conditions, operator) tuples.
            predicates_tensor: Full predicate vector.
            predicate_to_idx: Mapping from name to index.

        Returns:
            A tuple of (average_obligation, average_permission, average_prohibition).
        """
        obligations = []
        permissions = []
        prohibitions = []

        for conditions, operator in rules:
            result = self.rule_to_soft_logic(
                conditions, operator, predicates_tensor, predicate_to_idx
            )

            if operator == DeonticOp.OBLIGATION:
                obligations.append(result)
            elif operator == DeonticOp.PERMISSION:
                permissions.append(result)
            elif operator == DeonticOp.PROHIBITION:
                prohibitions.append(result)

        if not obligations:
            obligations = [torch.tensor(0.0)]
        if not permissions:
            permissions = [torch.tensor(0.0)]
        if not prohibitions:
            prohibitions = [torch.tensor(0.0)]

        return (
            torch.stack(obligations).mean(),
            torch.stack(permissions).mean(),
            torch.stack(prohibitions).mean(),
        )

    def aggregate_decision(
        self,
        obligations: torch.Tensor,
        permissions: torch.Tensor,
        prohibitions: torch.Tensor,
        method: str = "priority",
    ) -> torch.Tensor:
        """Combine deontic operator strengths into a single decision.

        Parameters:
            obligations: Obligation strength.
            permissions: Permission strength.
            prohibitions: Prohibition strength.
            method: How to aggregate — "priority" (default), "voting", or "weighted".

        Returns:
            Decision tensor: 0=ALLOW, 1=ALLOW_WITH_OBLIGATIONS, 2=BLOCK.
        """
        if method == "priority":
            return self.ddl.resolve_conflict(
                obligations, permissions, prohibitions
            )
        elif method == "voting":
            votes = torch.zeros(3)
            if obligations > 0.5:
                votes[1] += 1
            if permissions > 0.5:
                votes[0] += 1
            if prohibitions > 0.5:
                votes[2] += 1
            return torch.argmax(votes)
        elif method == "weighted":
            w = torch.tensor([1.0, 1.0, 2.0])
            scores = torch.stack([
                permissions,
                obligations,
                prohibitions * 2,
            ])
            weighted = scores * w
            return torch.argmax(weighted)


class DiffDDLToSymbolicConverter:
    """Translate DiffDDL outputs back into symbolic, human-readable form.

    After the neural network has done its work, this converter helps you present
    the results in a way that lawyers, compliance officers, or auditors can read.
    """

    def __init__(self):
        pass

    def tensor_to_predicate(
        self,
        tensor: torch.Tensor,
        threshold: float = 0.5,
    ) -> Dict[str, bool]:
        """Turn a predicate tensor back into a dictionary of named booleans."""
        result = {}
        for i, val in enumerate(tensor.tolist()):
            result[f"predicate_{i}"] = val > threshold
        return result

    def decision_to_action(
        self,
        decision: torch.Tensor,
    ) -> str:
        """Convert a numeric decision into a readable action label."""
        d = int(decision.item()) if decision.numel() == 1 else int(decision[0].item())
        if d == 0:
            return "ALLOW"
        elif d == 1:
            return "ALLOW_WITH_OBLIGATIONS"
        else:
            return "BLOCK"

    def strength_to_natural_language(
        self,
        strength: float,
        operator: str,
    ) -> str:
        """Describe an operator strength in plain language.

        For example, a prohibition strength of 0.85 becomes
        "strong prohibition", which is easier to show in a UI or report.
        """
        if strength < 0.3:
            return f"weak {operator.lower()}"
        elif strength < 0.7:
            return f"moderate {operator.lower()}"
        else:
            return f"strong {operator.lower()}"
