"""Smoke tests for DiffDDL core functionality."""

import os
import tempfile

import pytest
import torch

from diffddl import DiffDDL, DeonticOp, FuzzySetOperations
from diffddl.reasoner import DifferentiableReasoner, TrainableDDLReasoner
from diffddl.symbolic import SymbolicConverter


class TestDiffDDL:
    """Test basic differentiable DDL operations."""

    def test_imports(self):
        """Ensure top-level imports work."""
        assert DiffDDL is not None
        assert DeonticOp is not None
        assert FuzzySetOperations is not None

    def test_soft_and(self):
        ddl = DiffDDL(fuzzy=True)
        x = torch.tensor(0.5)
        y = torch.tensor(0.5)
        result = ddl.soft_and(x, y)
        assert torch.isclose(result, torch.tensor(0.25))

    def test_soft_or(self):
        ddl = DiffDDL(fuzzy=True)
        x = torch.tensor(0.5)
        y = torch.tensor(0.5)
        result = ddl.soft_or(x, y)
        assert torch.isclose(result, torch.tensor(0.75))

    def test_soft_not(self):
        ddl = DiffDDL(fuzzy=True)
        x = torch.tensor(0.8)
        result = ddl.soft_not(x)
        assert torch.isclose(result, torch.tensor(0.2))

    def test_soft_implies(self):
        ddl = DiffDDL(fuzzy=True)
        a = torch.tensor(0.0)
        b = torch.tensor(1.0)
        result = ddl.soft_implies(a, b)
        assert torch.isclose(result, torch.tensor(1.0))

    def test_obligation_range(self):
        ddl = DiffDDL(fuzzy=True)
        for val in [0.0, 0.3, 0.5, 0.8, 1.0]:
            result = ddl.obligation(torch.tensor(val))
            assert 0.0 <= result.item() <= 1.0

    def test_permission_range(self):
        ddl = DiffDDL(fuzzy=True)
        for val in [0.0, 0.3, 0.5, 0.8, 1.0]:
            result = ddl.permission(torch.tensor(val))
            assert 0.0 <= result.item() <= 1.0

    def test_prohibition_range(self):
        ddl = DiffDDL(fuzzy=True)
        for val in [0.0, 0.3, 0.5, 0.8, 1.0]:
            result = ddl.prohibition(torch.tensor(val))
            assert 0.0 <= result.item() <= 1.0

    def test_conflict_score(self):
        ddl = DiffDDL(fuzzy=True)
        oblig = torch.tensor(0.9)
        perm = torch.tensor(0.9)
        prob = torch.tensor(0.1)
        score = ddl.conflict_score(oblig, perm, prob)
        assert score.item() >= 0.0

    def test_resolve_conflict_batched(self):
        ddl = DiffDDL(fuzzy=True)
        oblig = torch.tensor([0.1, 0.9])
        perm = torch.tensor([0.9, 0.1])
        prob = torch.tensor([0.1, 0.1])
        decision = ddl.resolve_conflict(oblig, perm, prob)
        assert decision.shape == (2,)
        assert decision.dtype == torch.long


class TestDifferentiableReasoner:
    """Test the differentiable reasoner module."""

    def test_forward(self):
        reasoner = DifferentiableReasoner(n_predicates=5, n_rules=3)
        preds = torch.rand(2, 5)
        oblig, perm, prob, logits, raw_acts = reasoner.forward(preds)
        assert oblig.shape == (2,)
        assert perm.shape == (2,)
        assert prob.shape == (2,)
        assert logits.shape == (2, 3)
        assert raw_acts.shape == (2, 3)

    def test_reason_single(self):
        reasoner = DifferentiableReasoner(n_predicates=5)
        preds = torch.rand(5)
        result = reasoner.reason(preds)
        assert result.decided_action[0] in ["ALLOW", "ALLOW_WITH_OBLIGATIONS", "BLOCK"]
        assert result.decision_logits.shape == (1, 3)

    def test_reason_batch(self):
        reasoner = DifferentiableReasoner(n_predicates=5)
        preds = torch.rand(4, 5)
        result = reasoner.reason(preds)
        assert len(result.decided_action) == 4
        assert result.decision_logits.shape == (4, 3)

    def test_explain(self):
        reasoner = DifferentiableReasoner(n_predicates=5, n_rules=3)
        preds = torch.rand(1, 5)
        result = reasoner.reason(preds)
        expl = reasoner.explain(
            result,
            predicates=preds,
            predicate_names=[f"p{i}" for i in range(5)],
        )
        assert "summary" in expl
        assert "decision_rationale" in expl
        assert "active_rules" in expl
        assert "conflict_assessment" in expl

    def test_explain_without_predicates(self):
        reasoner = DifferentiableReasoner(n_predicates=5)
        preds = torch.rand(1, 5)
        result = reasoner.reason(preds)
        expl = reasoner.explain(result)
        assert "summary" in expl
        assert expl["active_rules"] == []

    def test_save_and_load_rules(self):
        reasoner = DifferentiableReasoner(n_predicates=5, n_rules=4)
        with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as f:
            path = f.name
        try:
            reasoner.save_rules(path)
            reasoner2 = DifferentiableReasoner(n_predicates=5, n_rules=4)
            reasoner2.load_rules(path)
            assert torch.allclose(reasoner.rule_antecedents, reasoner2.rule_antecedents)
            assert torch.allclose(reasoner.rule_consequents, reasoner2.rule_consequents)
            assert torch.allclose(reasoner.rule_weights, reasoner2.rule_weights)
        finally:
            os.unlink(path)

    def test_load_rules_shape_mismatch(self):
        reasoner = DifferentiableReasoner(n_predicates=5, n_rules=4)
        with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as f:
            path = f.name
        try:
            reasoner.save_rules(path)
            reasoner2 = DifferentiableReasoner(n_predicates=5, n_rules=3)
            with pytest.raises(ValueError):
                reasoner2.load_rules(path)
        finally:
            os.unlink(path)

    def test_real_rules_have_grad(self):
        """Ensure the new rule parameters are learnable."""
        reasoner = DifferentiableReasoner(n_predicates=5, n_rules=3)
        preds = torch.rand(2, 5, requires_grad=True)
        oblig, perm, prob, logits, raw_acts = reasoner.forward(preds)
        loss = oblig.sum() + perm.sum() + prob.sum()
        loss.backward()
        assert reasoner.rule_antecedents.grad is not None
        assert reasoner.rule_consequents.grad is not None
        assert reasoner.rule_weights.grad is not None


class TestTrainableDDLReasoner:
    """Test the trainable reasoner wrapper."""

    def test_trainable_loss(self):
        reasoner = TrainableDDLReasoner(n_predicates=10)
        preds = torch.rand(8, 10)
        targets = torch.randint(0, 3, (8,))
        loss = reasoner.loss(preds, targets)
        assert loss.dim() == 0  # scalar
        assert loss.item() >= 0.0
        loss.backward()
        # Ensure at least some gradients exist
        assert any(p.grad is not None for p in reasoner.parameters())

    def test_trainable_loss_single_sample(self):
        reasoner = TrainableDDLReasoner(n_predicates=10)
        preds = torch.rand(1, 10)
        targets = torch.randint(0, 3, (1,))
        loss = reasoner.loss(preds, targets)
        assert loss.dim() == 0

    def test_trainable_explain(self):
        reasoner = TrainableDDLReasoner(n_predicates=5, n_rules=3)
        preds = torch.rand(1, 5)
        result = reasoner.forward(preds)
        expl = reasoner.explain(result, predicates=preds)
        assert "summary" in expl

    def test_trainable_save_load_rules(self):
        reasoner = TrainableDDLReasoner(n_predicates=5, n_rules=4)
        with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as f:
            path = f.name
        try:
            reasoner.save_rules(path)
            reasoner2 = TrainableDDLReasoner(n_predicates=5, n_rules=4)
            reasoner2.load_rules(path)
            assert torch.allclose(
                reasoner.reasoner.rule_antecedents,
                reasoner2.reasoner.rule_antecedents,
            )
        finally:
            os.unlink(path)


class TestSymbolicConverter:
    """Test symbolic conversion utilities."""

    def test_predicate_to_tensor(self):
        converter = SymbolicConverter()
        predicates = {"is_adult": True, "has_consent": False}
        order = ["is_adult", "has_consent"]
        tensor = converter.predicate_to_tensor(predicates, order)
        assert torch.allclose(tensor, torch.tensor([1.0, 0.0]))

    def test_decision_to_action(self):
        converter = SymbolicConverter()
        result = converter.aggregate_decision(
            torch.tensor(0.1), torch.tensor(0.9), torch.tensor(0.1)
        )
        assert result.item() in [0, 1, 2]
