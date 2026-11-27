"""sme_scoring - a blueprint for multi-source SME credit decisioning (synthetic data only)."""
from .decision import Rule, decide, scan_knockouts, scenario_grid
from .fairness import fairness_table
from .modelling import LeafLRModel, ScoreMap, gini, ipw_weights, logit, sigmoid
from .synthetic import make_customers, make_loans

__all__ = ["LeafLRModel", "ScoreMap", "gini", "ipw_weights", "logit", "sigmoid", "Rule", "decide", "scan_knockouts", "scenario_grid",
           "fairness_table", "make_customers", "make_loans"]
__version__ = "0.1.0"
