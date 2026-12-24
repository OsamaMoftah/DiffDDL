"""Tests for DiffDDL."""

import math
import runpy
from pathlib import Path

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


P, O, F_ = DeonticOp.PERMISSION, DeonticOp.OBLIGATION, DeonticOp.PROHIBITION


class TestDifferentiableReasoner:
    """The decision has to be right, not just present."""

    def test_every_decision_is_reachable(self):
        """0.1.0 answered BLOCK whatever the input."""
        r = DifferentiableReasoner.from_rules([(["a"], P), (["b"], O), (["c"], F_)], ["a", "b", "c"])
        assert r.reason(torch.eye(3)).decided_action == ["ALLOW", "ALLOW_WITH_OBLIGATIONS", "BLOCK"]

    def test_prohibition_outweighs_permission_by_default(self):
        r = DifferentiableReasoner.from_rules([(["a"], P), (["b"], F_)], ["a", "b"])
        assert r.reason(torch.tensor([1.0, 1.0])).decided_action == ["BLOCK"]

    def test_strength_sets_priority(self):
        r = DifferentiableReasoner.from_rules([(["a"], P, 5.0), (["b"], F_)], ["a", "b"])
        assert r.reason(torch.tensor([1.0, 1.0])).decided_action == ["ALLOW"]

    def test_exception_defeats_rule(self):
        r = DifferentiableReasoner.from_rules(
            [(["base"], P), (["child", "not parental_consent"], F_)],
            ["base", "child", "parental_consent"],
        )
        got = r.reason(torch.tensor([[1.0, 1.0, 0.0], [1.0, 1.0, 1.0]]))
        assert got.decided_action == ["BLOCK", "ALLOW"]

    def test_rule_needs_all_its_conditions(self):
        r = DifferentiableReasoner.from_rules([(["a", "b"], F_)], ["a", "b"])
        acts = r.rule_activations(torch.tensor([[1.0, 0.0], [1.0, 1.0]]))[:, 0]
        assert acts[0] < 0.01 and acts[1] > 0.99

    @pytest.mark.parametrize(
        "rule", [(["typo"], P), ([], P), (["a"], P, 0.0)], ids=["unknown", "empty", "zero"]
    )
    def test_bad_rules_are_rejected(self, rule):
        with pytest.raises(ValueError):
            DifferentiableReasoner.from_rules([rule], ["a"])

    def test_explanation_adds_up_to_the_scores(self):
        torch.manual_seed(0)
        r = DifferentiableReasoner(n_predicates=5, n_rules=7)
        x = torch.rand(5)
        result = r.reason(x)
        rules = r.explain(result, x, min_contribution=0.0)["active_rules"]
        for i, norm in enumerate(["PERMISSION", "OBLIGATION", "PROHIBITION"]):
            total = sum(a["contribution"] for a in rules if a["consequent"] == norm)
            assert total == pytest.approx(result.decision_logits[0, i].item(), abs=0.005)

    def test_explain_names_only_facts_that_are_present(self):
        r = DifferentiableReasoner.from_rules([(["a", "not b"], F_)], ["a", "b"])
        x = torch.tensor([1.0, 0.0])
        rule = r.explain(r.reason(x), x, ["a", "b"])["active_rules"][0]
        assert rule["top_predicates"] == ["a(+)"]

    def test_explain_rejects_batches(self):
        r = DifferentiableReasoner(n_predicates=2)
        with pytest.raises(ValueError):
            r.explain(r.reason(torch.rand(2, 2)))

    def test_simplify_is_permanent(self):
        torch.manual_seed(0)
        m = TrainableDDLReasoner(n_predicates=10, n_rules=3)
        x, y = torch.rand(30, 10), torch.randint(0, 3, (30,))
        m.fit(x, y, epochs=30, max_facts=2)
        assert all(len(rule["facts"]) <= 2 for rule in m.reasoner.export_rules())

    def test_exported_rules_are_the_whole_model(self):
        torch.manual_seed(1)
        r = DifferentiableReasoner(n_predicates=4, n_rules=5)
        x = torch.rand(4)
        totals = {"PERMISSION": 0.0, "OBLIGATION": 0.0, "PROHIBITION": 0.0}
        for rule in r.export_rules(["0", "1", "2", "3"]):
            z = rule["bias"] + sum(w * x[int(i)].item() for i, w in rule["facts"].items())
            totals[rule["norm"]] += rule["strength"] / (1 + math.exp(-z))
        assert list(totals.values()) == pytest.approx(r(x.unsqueeze(0))[0].tolist(), abs=1e-4)

    def test_save_and_load_gives_same_decisions(self, tmp_path):
        a = DifferentiableReasoner(n_predicates=5, n_rules=4)
        a.simplify(2)
        a.save_rules(str(tmp_path / "r.pt"))
        b = DifferentiableReasoner(n_predicates=5, n_rules=4)
        b.load_rules(str(tmp_path / "r.pt"))
        x = torch.rand(20, 5)
        assert torch.equal(a(x), b(x))
        with pytest.raises(ValueError):
            DifferentiableReasoner(n_predicates=5, n_rules=3).load_rules(str(tmp_path / "r.pt"))

    def test_batch_to_dict(self):
        r = DifferentiableReasoner(n_predicates=5)
        assert len(r.reason(torch.rand(4, 5)).to_dict()["decision"]) == 4


class TestTraining:
    def test_learned_rules_stay_silent_without_facts(self):
        torch.manual_seed(0)
        x, y = (torch.rand(60, 6) > 0.5).float(), torch.randint(0, 3, (60,))
        m = TrainableDDLReasoner(n_predicates=6, n_rules=6).fit(x, y, epochs=60)
        assert m.reasoner.rule_activations(torch.zeros(1, 6)).max() < 0.05

    def test_learns_and_reports_the_right_labels(self):
        """0.1.0 trained permission and obligation in swapped positions."""
        torch.manual_seed(0)
        x = (torch.rand(600, 8) > 0.5).float()
        y = torch.where(x[:, 0] == 1, 2, torch.where(x[:, 1] == 1, 1, 0))
        m = TrainableDDLReasoner(n_predicates=8, n_rules=6).fit(x[:400], y[:400], epochs=300)
        assert (m(x[400:]).decision == y[400:]).float().mean() > 0.97

    def test_all_rule_parameters_get_gradients(self):
        m = TrainableDDLReasoner(n_predicates=5, n_rules=3)
        m.loss(torch.rand(6, 5), torch.tensor([0, 1, 2, 0, 1, 2]), sparsity=0.01).backward()
        assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in m.parameters())

    def test_hand_written_rules_can_be_trained(self):
        r = DifferentiableReasoner.from_rules([(["a"], P), (["b"], F_)], ["a", "b"])
        before = r.rule_weights.clone()
        x = torch.tensor([[1.0, 1.0]])
        m = TrainableDDLReasoner(reasoner=r).fit(x, torch.tensor([0]), epochs=200)
        assert m(x).decided_action == ["ALLOW"]
        assert not torch.equal(before, r.rule_weights)


def test_gdpr_example_runs_and_is_right():
    path = Path(__file__).parent.parent / "examples" / "gdpr_compliance.py"
    module = runpy.run_path(str(path))
    for name, facts, expected in module["SCENARIOS"]:
        assert module["decide"](facts).decided_action == [expected], name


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

    def test_met_condition_strengthens_prohibition(self):
        converter = SymbolicConverter(temperature=4.0)
        def strength(v):
            return converter.rule_to_soft_logic(["bad"], F_, torch.tensor([v]), {"bad": 0}).item()
        assert strength(1.0) > 0.5 > strength(0.0)
