"""Differentiable DDL operations using PyTorch.

This module implements the building blocks of deontic logic — obligations,
permissions, and prohibitions — as soft, differentiable operations. The idea is
simple: instead of hard true/false rules, we work with real-valued evidence so
that the system can learn from data while still reasoning in a way lawyers and
regulators can understand.

If you are new to the terminology, think of it like this:

- **Obligation (O)** — "this must happen"
- **Permission (P)** — "this may happen"
- **Prohibition (F)** — "this must not happen"

DiffDDL turns each of these into a differentiable function, so you can plug them
into a neural network and train end-to-end.
"""

import math
from enum import Enum
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class DeonticOp(Enum):
    """The three core deontic operators used throughout the library.

    These correspond to the legal concepts of obligation, permission, and
    prohibition. You will see them used when defining or converting rules.
    """
    OBLIGATION = "O"
    PERMISSION = "P"
    PROHIBITION = "F"


class DiffDDL(nn.Module):
    """Core differentiable deontic logic operations.

    This class provides soft logical connectives (AND, OR, NOT, IMPLIES) and
    the three deontic operators (obligation, permission, prohibition). Every
    operation is differentiable, so gradients can flow through them during
    training.

    Parameters:
        temperature (float): Controls how sharp the soft operators are.
            Higher values push results closer to 0 or 1. Default is 1.0.
        fuzzy (bool): If True, uses fuzzy logic semantics (product t-norm).
            If False, uses crisp min/max logic. Default is True.
    """

    def __init__(
        self,
        temperature: float = 1.0,
        fuzzy: bool = True,
    ):
        super().__init__()
        self.temperature = temperature
        self.fuzzy = fuzzy

    def soft_not(self, x: torch.Tensor) -> torch.Tensor:
        """Soft negation: NOT x = 1 − x."""
        return 1.0 - x

    def soft_and(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Soft conjunction (AND).

        Under fuzzy semantics, this uses the product t-norm (x × y).
        Under crisp semantics, it uses torch.min.
        """
        if self.fuzzy:
            return x * y
        return torch.min(x, y)

    def soft_or(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Soft disjunction (OR).

        Under fuzzy semantics, this uses the product t-conorm
        (x + y − xy). Under crisp semantics, it uses torch.max.
        """
        if self.fuzzy:
            return x + y - x * y
        return torch.max(x, y)

    def soft_implies(
        self,
        antecedent: torch.Tensor,
        consequent: torch.Tensor
    ) -> torch.Tensor:
        """Soft material implication: if antecedent then consequent.

        Implemented as soft_or(soft_not(antecedent), consequent), which is the
        standard fuzzy-logic rendering of implication.
        """
        not_a = self.soft_not(antecedent)
        return self.soft_or(not_a, consequent)

    def obligation(
        self,
        x: torch.Tensor,
        weight: float = 1.0
    ) -> torch.Tensor:
        """Obligation operator: O(x).

        Returns a strength value indicating how obligatory the condition x is.
        A higher value means the obligation is stronger.
        """
        if self.fuzzy:
            base = torch.sigmoid((x - 0.5) * self.temperature * weight)
            return base * weight
        return (x > 0.5).float()

    def permission(
        self,
        x: torch.Tensor,
        weight: float = 1.0
    ) -> torch.Tensor:
        """Permission operator: P(x).

        Returns a strength value indicating how permitted the condition x is.
        """
        if self.fuzzy:
            base = torch.sigmoid((x - 0.3) * self.temperature * weight)
            return base * weight
        return (x > 0.3).float()

    def prohibition(
        self,
        x: torch.Tensor,
        weight: float = 1.0
    ) -> torch.Tensor:
        """Prohibition (forbidden) operator: F(x).

        Returns a strength value indicating how forbidden the condition x is.
        Conceptually equivalent to O(NOT x) — forbidding x is the same as
        obligating its negation.
        """
        not_x = self.soft_not(x)
        if self.fuzzy:
            base = torch.sigmoid((not_x - 0.5) * self.temperature * weight)
            return base * weight
        return (not_x > 0.5).float()

    def obligation_strength(
        self,
        x: torch.Tensor,
        threshold: float = 0.5
    ) -> torch.Tensor:
        """Measure how strongly x violates an obligation.

        Returns the degree to which x falls below the given threshold. A value
        of zero means the obligation is fully satisfied.
        """
        return F.relu(threshold - x)

    def conflict_score(
        self,
        oblig: torch.Tensor,
        perm: torch.Tensor,
        prob: torch.Tensor
    ) -> torch.Tensor:
        """Detect tension between deontic operators.

        In real legal and policy settings, obligations, permissions, and
        prohibitions can contradict each other. This score quantifies how much
        overlap (and therefore conflict) exists among the three operators.

        A higher score means the rules are more contradictory.
        """
        op_and_p = self.soft_and(oblig, perm)
        op_and_f = self.soft_and(oblig, prob)
        p_and_f = self.soft_and(perm, prob)

        return op_and_p + op_and_f + p_and_f

    def resolve_conflict(
        self,
        oblig: torch.Tensor,
        perm: torch.Tensor,
        prob: torch.Tensor,
        priority_weights: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Resolve conflicts by picking the strongest signal.

        When obligations, permissions, and prohibitions disagree, this method
        uses a simple priority scheme to decide the final outcome:

        - 0 = ALLOW (permission wins)
        - 1 = ALLOW_WITH_OBLIGATIONS (obligation wins)
        - 2 = BLOCK (prohibition wins)

        You can customize the priority weights if your domain treats
        obligations or prohibitions differently.
        """
        if priority_weights is None:
            priority_weights = torch.tensor([2.0, 1.0, 3.0])

        prob_score = prob * priority_weights[2]
        oblig_score = oblig * priority_weights[0]
        perm_score = perm * priority_weights[1]

        combined = torch.stack([perm_score, oblig_score, prob_score], dim=-1)
        decision = torch.argmax(combined, dim=-1)

        return decision


class DifferentiableDDL(DiffDDL):
    """Backward-compatible alias for DiffDDL.

    In earlier drafts the class was called ``DifferentiableDDL``. This alias
    ensures any code referencing the old name still works.
    """
    pass


class FuzzySetOperations(nn.Module):
    """Utility operations for working with fuzzy sets.

    These are helpful when you need to aggregate evidence across multiple
    dimensions — for example, combining confidence scores from several
    document classifiers before feeding them into the deontic operators.
    """

    def __init__(self):
        super().__init__()

    def fuzzy_union(self, sets: torch.Tensor, dim: int = -1) -> torch.Tensor:
        """Fuzzy union (OR) across a dimension."""
        return 1.0 - torch.prod(1.0 - sets, dim=dim)

    def fuzzy_intersection(self, sets: torch.Tensor, dim: int = -1) -> torch.Tensor:
        """Fuzzy intersection (AND) across a dimension."""
        return torch.prod(sets, dim=dim)

    def fuzzy_complement(self, set: torch.Tensor) -> torch.Tensor:
        """Fuzzy complement (NOT)."""
        return 1.0 - set

    def t_norm(self, x: torch.Tensor, y: torch.Tensor, norm_type: str = "product") -> torch.Tensor:
        """Configurable t-norm for fuzzy conjunction.

        Parameters:
            x, y: Input tensors.
            norm_type: One of "product", "min", or "lukasiewicz".
        """
        if norm_type == "product":
            return x * y
        elif norm_type == "min":
            return torch.min(x, y)
        elif norm_type == "lukasiewicz":
            return torch.clamp(x + y - 1.0, min=0.0)
        else:
            raise ValueError(f"Unknown t-norm: {norm_type}")

    def t_conorm(self, x: torch.Tensor, y: torch.Tensor, norm_type: str = "product") -> torch.Tensor:
        """Configurable t-conorm (S-norm) for fuzzy disjunction.

        Parameters:
            x, y: Input tensors.
            norm_type: One of "product", "max", or "lukasiewicz".
        """
        if norm_type == "product":
            return x + y - x * y
        elif norm_type == "max":
            return torch.max(x, y)
        elif norm_type == "lukasiewicz":
            return torch.clamp(x + y, max=1.0)
        else:
            raise ValueError(f"Unknown t-conorm: {norm_type}")
