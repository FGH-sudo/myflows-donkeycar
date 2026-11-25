"""RandomSearchStrategy: seeded log-uniform LR + discrete batch baseline aligned with TPEStrategy.

Shares rounding (3 significant digits), accuracy-key deduplication, optional conditional regulariser
branches, shared warm-start ordering, knowledge-base filtering, and pre-check rejection accounting
with ``TPEStrategy`` so Experiment B compares the search algorithms under identical conditions.
"""

from __future__ import annotations

import math
import random

from ..agents.base import Proposal
from ..evidence import effective_params
from ..spec import ACCURACY_KEYS, TPE_KEYS, TRANSFER_KEYS, SpecError, baseline_params, in_space, resolve_args
from .tpe import MAX_DRAWS, REGULARIZERS, _accuracy_view, rejected_proposals


def round_sig(value: float, sig: int = 3) -> float:
    """Round a positive continuous hyperparameter to ``sig`` significant digits (aligned with TPE)."""
    return float(f"{float(value):.{sig}g}")


def sample_log_uniform(rng: random.Random, low: float, high: float, *, sig: int = 3) -> float:
    """Draw a log-uniform value in ``[low, high]`` rounded with ``round_sig``."""
    low, high = float(low), float(high)
    if high <= low:
        return low
    val = math.exp(rng.uniform(math.log(low), math.log(high)))
    return min(max(round_sig(val, sig=sig), low), high)


def sample_config_from_space(space: dict, rng: random.Random) -> dict:
    """Draw one configuration from ``space`` using log-uniform LR and discrete batch/categoricals."""
    lr_vals = [float(v) for v in space["lr"]]
    low, high = min(lr_vals), max(lr_vals)
    lr = sample_log_uniform(rng, low, high) if high > low else low
    batches = sorted(int(b) for b in space["batch"])
    params: dict = {"lr": lr, "batch": int(rng.choice(batches))}

    regularizers = [k for k in REGULARIZERS if k in space]
    if regularizers:
        branch = rng.choice(["none", *regularizers])
        if branch != "none":
            vals = [float(v) for v in space[branch] if float(v) > 0]
            if vals:
                lo, hi = min(vals), max(vals)
                params[branch] = sample_log_uniform(rng, lo, hi) if hi > lo else lo
    if "augment" in space:
        params["augment"] = bool(rng.choice(sorted({bool(v) for v in space["augment"]})))
    if "freeze_stages" in space:
        params["freeze_stages"] = int(rng.choice(sorted(int(v) for v in space["freeze_stages"])))
    if "backbone_lr_mult" in space:
        params["backbone_lr_mult"] = float(rng.choice(sorted(float(v) for v in space["backbone_lr_mult"])))
    return params


def canonical_search_params(params: dict, space: dict) -> dict:
    """Normalize a candidate dict (e.g. from shared_warm_start) to match TPE/RandomSearch formatting."""
    out: dict = {}
    for key in (*ACCURACY_KEYS, *TPE_KEYS, *TRANSFER_KEYS):
        if key not in params or params[key] is None:
            continue
        if key not in space and key not in ACCURACY_KEYS:
            continue
        val = params[key]
        if key == "lr":
            lr_vals = [float(v) for v in space["lr"]]
            lo, hi = min(lr_vals), max(lr_vals)
            v = round_sig(float(val)) if hi > lo else float(val)
            out["lr"] = min(max(v, lo), hi) if hi > lo else float(val)
        elif key in ("batch", "freeze_stages"):
            out[key] = int(val)
        elif key == "augment":
            out[key] = bool(val)
        elif key in REGULARIZERS:
            if float(val) > 0:
                vals = [float(v) for v in space.get(key, []) if float(v) > 0]
                if vals:
                    lo, hi = min(vals), max(vals)
                    v = round_sig(float(val)) if hi > lo else float(val)
                    out[key] = min(max(v, lo), hi) if hi > lo else float(val)
                else:
                    out[key] = round_sig(float(val))
        else:
            out[key] = float(val)
    return out


class RandomSearchStrategy:
    """Reproducible seeded random search over the continuous log-uniform LR × discrete batch space."""

    name = "random_search"

    def __init__(self, spec: dict, *, knowledge=None):
        self.spec = spec
        self.knowledge = knowledge
        self.space = spec["space"]
        exp = spec.get("experiment") or {}
        seed = exp.get("search_seed")
        if seed is None:
            seed = spec["strategy"].get("seed", 0)
        self.seed = int(seed)
        self.regularizers = [k for k in REGULARIZERS if k in self.space]

    def _tried_views(self, ev, rejected: list[dict]) -> set[tuple]:
        tried = {_accuracy_view(t.get("params") or {}) for t in ev.trials}
        tried.update(_accuracy_view(effective_params(t)) for t in ev.trials)
        screen_seed = (self.spec.get("experiment") or {}).get("screen_seed")
        if screen_seed is None:
            screen_seed = self.spec["baseline"]["seeds"][0]
        tried.add(_accuracy_view(baseline_params(self.spec, int(screen_seed))))
        tried.update(_accuracy_view(item.get("params") or {}) for item in rejected)
        return tried

    def _base_params(self, ev) -> dict:
        screen_seed = (self.spec.get("experiment") or {}).get("screen_seed")
        if screen_seed is None:
            screen_seed = self.spec["baseline"]["seeds"][0]
        return {**baseline_params(self.spec, int(screen_seed)), **(ev.state.get("adopted") or {})}

    def ask(self, ev) -> Proposal | None:
        rejected = rejected_proposals(ev.state)
        tried = self._tried_views(ev, rejected)
        base = self._base_params(ev)

        # Shared warm-start parity (Experiment B): identical initial candidates as TPEStrategy.
        warm_start = (self.spec.get("experiment") or {}).get("shared_warm_start") or []
        for idx, raw_cand in enumerate(warm_start, start=1):
            params = canonical_search_params(raw_cand, self.space)
            if _accuracy_view(params) in tried or not self._inside(params) or self._known_failure({**base, **params}):
                continue
            return Proposal(
                delta=dict(params),
                strategy=self.name,
                agent="planner",
                phase="explore",
                kind="accuracy",
                rationale=(
                    f"随机搜索（共同预热 {idx}/{len(warm_start)}，seed={self.seed}）："
                    + "、".join(f"{k}={v:g}" if isinstance(v, float) else f"{k}={v}" for k, v in params.items())
                ),
                expected=f"同分布随机搜索基线比较 {ev.metric}",
            )

        # Stateless deterministic stream seeded by self.seed: skips already-tried/rejected configs
        # so the sequence is reproducible across restarts and independent of baseline trial counts.
        rng = random.Random(self.seed)
        max_stream = len(tried) + MAX_DRAWS * 4
        for _ in range(max_stream):
            params = sample_config_from_space(self.space, rng)
            if _accuracy_view(params) in tried or not self._inside(params) or self._known_failure({**base, **params}):
                continue
            return Proposal(
                delta=dict(params),
                strategy=self.name,
                agent="planner",
                phase="explore",
                kind="accuracy",
                rationale=(
                    f"随机搜索（对数均匀 lr × 离散 batch，seed={self.seed}）："
                    + "、".join(f"{k}={v:g}" if isinstance(v, float) else f"{k}={v}" for k, v in params.items())
                ),
                expected=f"同分布随机搜索基线比较 {ev.metric}",
            )
        return None

    def _known_failure(self, params: dict) -> bool:
        if self.knowledge is None:
            return False
        try:
            args = resolve_args(self.spec, params, check_split=False)
        except SpecError:
            return False
        return self.knowledge.predicted_failure(self.spec["task"], args) is not None

    def _inside(self, params: dict) -> bool:
        return all(in_space(self.spec, k, v) for k, v in params.items() if k in self.space) and all(
            not isinstance(v, float) or math.isfinite(v) for v in params.values()
        )
