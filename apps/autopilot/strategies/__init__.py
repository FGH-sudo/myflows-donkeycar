"""Planner strategies: CandidateList, RandomSearchStrategy, TPEStrategy, RuleRefine, LLMAdvisor (spec §6.1)."""

from __future__ import annotations

from .candidate_list import CandidateList, select_next_from_pool, stratified
from .random_search import RandomSearchStrategy, canonical_search_params, round_sig, sample_config_from_space
from .rule_refine import RuleRefine
from .tpe import TPEStrategy, record_rejection, rejected_proposals

STRATEGY_REGISTRY = {
    "candidate_list": CandidateList,
    "random_search": RandomSearchStrategy,
    "tpe": TPEStrategy,
    "rule_refine": RuleRefine,
}

__all__ = [
    "CandidateList",
    "RandomSearchStrategy",
    "RuleRefine",
    "STRATEGY_REGISTRY",
    "TPEStrategy",
    "canonical_search_params",
    "record_rejection",
    "rejected_proposals",
    "round_sig",
    "sample_config_from_space",
    "select_next_from_pool",
    "stratified",
]
