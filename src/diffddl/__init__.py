"""DiffDDL: Differentiable Defeasible Deontic Logic.

A PyTorch library that brings together formal legal-style reasoning and modern
machine learning. It lets you work with obligations, permissions, and
prohibitions as differentiable operators, so you can encode regulatory or policy
rules, train them from data, and explain every decision.

If you are building compliance tools, policy engines, or legal-tech applications,
DiffDDL gives you rules you can read, test and train.
"""

__version__ = "0.2.0"
__author__ = "Moftah"

from diffddl.ddl import DiffDDL, DifferentiableDDL, DeonticOp, FuzzySetOperations
from diffddl.reasoner import (
    DDLResult,
    DifferentiableReasoner,
    TrainableDDLReasoner,
    SymbolicToDiffDDLConverter,
)
from diffddl.symbolic import SymbolicConverter

__all__ = [
    "DDLResult",
    "DiffDDL",
    "DifferentiableDDL",
    "DeonticOp",
    "FuzzySetOperations",
    "DifferentiableReasoner",
    "TrainableDDLReasoner",
    "SymbolicToDiffDDLConverter",
    "SymbolicConverter",
]
