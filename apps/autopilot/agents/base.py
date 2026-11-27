"""Specialist interface: ``available()``, ``diagnose(evidence) -> [Finding]``, ``propose(findings, evidence)``.

Specialists are rule packages, not chat processes (spec §7). A Finding cites the files and values that
triggered it; a Proposal is a parameter change relative to a trial, with the findings it answers.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field


@dataclass
class Finding:
    id: str
    agent: str
    kind: str
    message: str
    trial_id: str | None = None
    severity: str = "info"          # info | warning | action
    evidence: list[dict] = field(default_factory=list)
    data: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Proposal:
    delta: dict
    rationale: str
    agent: str
    strategy: str = "rule_refine"
    base_trial: str | None = None
    finding_ids: list[str] = field(default_factory=list)
    expected: str = ""
    kind: str = "accuracy"           # accuracy | throughput
    phase: str = "exploit"
    params: dict | None = None       # full trial parameters, filled by the Planner
    repeat_index: int | None = None

    def to_dict(self) -> dict:
        return asdict(self)


def unwrap_metrics_summary(raw: dict | None) -> dict:
    """Normalize either a plain ``summarize_attempt`` dict or a ``collect_metrics`` action return."""
    if not isinstance(raw, dict):
        return {}
    if raw.get("action") == "collect_metrics" and isinstance(raw.get("summary"), dict):
        out = dict(raw["summary"])
        out["_action_metrics"] = dict(raw.get("metrics") or {})
        out["_action_unknowns"] = list(raw.get("unknowns") or [])
        out["_action_evidence_refs"] = list(raw.get("evidence_refs") or [])
        if raw.get("latest_step") is not None:
            out["_latest_step"] = raw["latest_step"]
        return out
    return raw


def trial_metrics_view(evidence, trial: dict) -> dict:
    """Read a trial's metrics summary from ``Evidence`` or structured ``collect_metrics`` output."""
    summary = unwrap_metrics_summary(evidence.summary(trial))
    if summary:
        return summary
    attempts = trial.get("attempts") or []
    if attempts and attempts[-1].get("run_dir"):
        from pathlib import Path

        run_dir = Path(attempts[-1]["run_dir"])
        if run_dir.is_dir() and (run_dir / "metrics.jsonl").is_file():
            from ..actions import collect_metrics

            collected = collect_metrics(attempts[-1], trial_id=trial.get("trial_id"))
            return unwrap_metrics_summary(collected)
    return {}


def missing_reasons(summary: dict, fields: tuple[str, ...] | None = None) -> list[dict]:
    """Return explicit ``unknowns`` carried by a ``collect_metrics`` summary."""
    unknowns = list(summary.get("_action_unknowns") or [])
    if fields is None:
        return unknowns
    wanted = set(fields)
    return [u for u in unknowns if u.get("field") in wanted]


def cite(
    trial: dict,
    summary: dict,
    metric: str,
    value,
    threshold=None,
    source: str = "metrics",
    *,
    step: int | None = None,
    line: int | None = None,
    unit: str | None = None,
) -> dict:
    """One evidence item: which attempt file produced which value (with optional step/line/unit)."""
    summary = unwrap_metrics_summary(summary)
    run_dir = summary.get("run_dir") or ""
    file = summary.get("sources", {}).get(source, source)
    item = {
        "trial_id": trial["trial_id"],
        "file": f"{run_dir}/{file}" if run_dir else file,
        "metric": metric,
        "value": value,
    }
    if threshold is not None:
        item["threshold"] = threshold
    action_metric = (summary.get("_action_metrics") or {}).get(metric)
    if isinstance(action_metric, dict):
        if unit is None and action_metric.get("unit") is not None:
            unit = action_metric["unit"]
        ref = action_metric.get("evidence_ref") or {}
        if step is None and ref.get("step") is not None:
            step = ref["step"]
        if line is None and ref.get("line") is not None:
            line = ref["line"]
    if unit is not None:
        item["unit"] = unit
    if step is not None:
        item["step"] = step
    if line is not None:
        item["line"] = line
    return item


class Specialist:
    name = ""
    label = ""

    def available(self, evidence) -> tuple[bool, str | None]:
        return True, None

    def diagnose(self, evidence) -> list[Finding]:
        return []

    def propose(self, findings: list[Finding], evidence) -> list[Proposal]:
        return []
