"""AutoPilot Memory (spec §6.4): working memory, trial registry, event log, per-attempt verdicts,
and the knowledge store (including isolated snapshots for controlled comparisons).

Layout (``runs/autopilot``)::

    knowledge.jsonl                             reusable facts (not in git)
    <campaign_id>/campaign.json                 spec + working memory
    <campaign_id>/events.jsonl                  every proposal, precheck, dispatch, verdict, LLM action ...
    <campaign_id>/trials/<id>/trial.json        trial record (attempts, verdict, summary)
    <campaign_id>/trials/<id>/attempt-<n>/      run directory of one attempt (written by apps.train)
        attempt_verdict.json                    versioned per-attempt judgment & evidence record
    <campaign_id>/report/                       report.md, leaderboard.csv, figures/

Every JSON write goes through a temporary file and ``os.replace``.
"""

from __future__ import annotations

import os
import re
import threading
import time
from collections.abc import Callable
from pathlib import Path

from MyFlows.distributed.sync import max_socket_resnet_width

from .evidence import ATTEMPT_VERDICT_FILENAME, make_evidence_ref, make_run_id, parse_run_id
from .files import append_jsonl, read_json, read_jsonl, replace, write_json
from .provenance import sha256_bytes

TRIAL_SCHEMA_VERSION = 1
KNOWLEDGE_SEMANTICS_VERSION = 1
# A campaign id is a directory name under the AutoPilot root and part of URLs: one path segment, no dots.
CAMPAIGN_ID = re.compile(r"[a-z0-9][a-z0-9_-]{2,63}")
TRIAL_ID = re.compile(r"t[0-9]+")
ATTEMPT_DIR = re.compile(r"attempt-([0-9]+)")

_DEFAULT_EVENT_SOURCES = {
    "dispatch": "executor",
    "trial_stop": "executor",
    "retry": "executor",
    "retry_skipped": "executor",
    "online_stop": "monitor",
    "rollback": "rollback",
    "rollback_skipped": "rollback",
    "oom_derived": "rollback",
    "verdict": "verifier",
    "attempt_verdict": "verifier",
    "precheck": "verifier",
    "proposal": "planner",
    "phase": "planner",
    "feedback_reorder": "planner",
    "skip": "scheduler",
    "pending": "console",
    "confirmation": "console",
    "test_eval": "evaluator",
    "closed_loop_eval": "evaluator",
    "campaign": "service",
    "note": "service",
}


def valid_campaign_id(value) -> bool:
    return isinstance(value, str) and CAMPAIGN_ID.fullmatch(value) is not None


def _default_event_source(kind: str, fields: dict) -> str:
    if fields.get("source"):
        return str(fields["source"])
    if kind == "finding" and fields.get("agent"):
        return str(fields["agent"])
    if kind.startswith("llm_"):
        return "llm"
    return _DEFAULT_EVENT_SOURCES.get(kind, "autopilot")


def _synthesize_event_summary(kind: str, fields: dict) -> str:
    if fields.get("summary"):
        return str(fields["summary"])
    if fields.get("message"):
        return str(fields["message"])
    if fields.get("reason"):
        return str(fields["reason"])
    if fields.get("note"):
        return str(fields["note"])
    if fields.get("title"):
        return str(fields["title"])
    if kind == "dispatch":
        return f"派发 {fields.get('trial_id') or ''} attempt-{fields.get('attempt') or '?'} (job={fields.get('job_id') or ''})".strip()
    if kind in ("verdict", "attempt_verdict"):
        status = fields.get("verification_status") or fields.get("status") or fields.get("decision") or ""
        return f"判定 {fields.get('trial_id') or ''} attempt-{fields.get('attempt') or '?'}: {status}".strip()
    if kind == "precheck":
        return "预检通过" if fields.get("passed") else f"预检拒绝：{'；'.join(fields.get('reasons') or [])}"
    if kind == "proposal":
        rationale = (fields.get("origin") or {}).get("rationale") if isinstance(fields.get("origin"), dict) else None
        return str(rationale or f"提议候选（{fields.get('phase') or ''}）")
    if kind == "phase":
        return f"阶段切换：{fields.get('previous') or '?'} -> {fields.get('phase') or '?'}"
    if kind == "campaign":
        return f"campaign 状态：{fields.get('status') or ''}".strip()
    return kind


def _primary_evidence_ref_from_verdict(record: dict) -> dict | None:
    stop_ref = (record.get("stop") or {}).get("evidence_ref")
    if isinstance(stop_ref, dict):
        return stop_ref
    val_ref = ((record.get("metrics") or {}).get("val_angle_mae") or {}).get("evidence_ref")
    if isinstance(val_ref, dict):
        return val_ref
    citations = (record.get("observation") or {}).get("citations") or []
    if citations and isinstance(citations[0], dict):
        return citations[0]
    run_id = record.get("run_id")
    parsed = parse_run_id(run_id)
    if parsed:
        return make_evidence_ref(
            f"trials/{parsed['trial_id']}/attempt-{parsed['attempt']}/{ATTEMPT_VERDICT_FILENAME}",
            field="decision",
            value=(record.get("decision") or {}).get("verdict"),
        )
    return None


class CampaignStore:
    """Files of one campaign. Thread-safe: the driver thread and HTTP handlers share it."""

    def __init__(self, root: Path, campaign_id: str):
        if not valid_campaign_id(campaign_id):
            raise ValueError("invalid campaign_id")
        self.root = Path(root)
        self.campaign_id = campaign_id
        self.dir = self.root / campaign_id
        if self.dir.resolve().parent != self.root.resolve():
            raise ValueError("campaign directory escaped its root")
        self.campaign_path = self.dir / "campaign.json"
        self.events_path = self.dir / "events.jsonl"
        self.trials_dir = self.dir / "trials"
        self.report_dir = self.dir / "report"
        self._lock = threading.RLock()
        self.confirmation_lock = threading.Lock()
        self._seq = None
        self.listeners: list[Callable[[dict], None]] = []

    def exists(self) -> bool:
        return self.campaign_path.exists()

    # ---- campaign document ----------------------------------------------------------
    def load(self) -> dict:
        with self._lock:
            doc = read_json(self.campaign_path)
            if doc is None:
                raise FileNotFoundError(self.campaign_path)
            return doc

    def save(self, doc: dict) -> None:
        with self._lock:
            doc["updated_unix_s"] = time.time()
            write_json(self.campaign_path, doc)

    def update_state(self, fn: Callable[[dict], None]) -> dict:
        """Read-modify-write of ``state`` under the store lock; returns the new document."""
        with self._lock:
            doc = self.load()
            fn(doc["state"])
            self.save(doc)
            return doc

    def start_evaluation_job(self, submit: Callable[[], dict], *, group: str | None = None) -> dict | None:
        """Serialize job submission and registration with a concurrent campaign stop."""
        with self._lock:
            if self.load()["state"].get("stop_requested"):
                return None
            job = submit()
            if group is None:
                self.update_state(lambda s: s.update(test_eval_job_id=job["id"]))
            else:
                self.update_state(lambda s: s.setdefault("closed_loop_job_ids", {}).update({group: job["id"]}))
            return job

    # ---- events ---------------------------------------------------------------------
    def event(self, kind: str, /, **fields) -> dict:
        """Append one event with structured source/target/summary/evidence_ref/run_id/judgment_round.

        A field named ``kind`` (a finding's or a verdict's) is stored as ``<kind>_kind`` for compatibility.
        """
        if "kind" in fields:
            fields[f"{kind}_kind"] = fields.pop("kind")
        trial_id = fields.get("trial_id")
        attempt = fields.get("attempt")
        run_id = fields.get("run_id")
        if run_id is None and isinstance(trial_id, str) and isinstance(attempt, int) and not isinstance(attempt, bool):
            run_id = make_run_id(self.campaign_id, trial_id, attempt)
        source = _default_event_source(kind, fields)
        target = fields.get("target") or run_id or trial_id or self.campaign_id
        summary = _synthesize_event_summary(kind, fields)
        evidence_ref = fields.get("evidence_ref")
        judgment_round = fields.get("judgment_round")
        structured = {
            **fields,
            "source": source,
            "target": target,
            "summary": summary,
            "evidence_ref": evidence_ref,
            "run_id": run_id,
            "judgment_round": judgment_round,
        }
        with self._lock:
            if self._seq is None:
                rows = read_jsonl(self.events_path)
                self._seq = rows[-1]["seq"] if rows else 0
            self._seq += 1
            row = {"seq": self._seq, "unix_s": time.time(), "kind": kind, **structured}
            append_jsonl(self.events_path, row)
        for listener in list(self.listeners):
            try:
                listener(row)
            except Exception:
                pass
        return row

    def events(self, since_seq: int = 0, kinds: tuple[str, ...] | None = None) -> list[dict]:
        rows = [r for r in read_jsonl(self.events_path) if r.get("seq", 0) > since_seq]
        return [r for r in rows if kinds is None or r.get("kind") in kinds]

    def attempt_event_once(self, event_type: str, trial_id: str, attempt: int, **fields) -> dict:
        with self._lock:
            for row in self.events(kinds=(event_type,)):
                if row.get("trial_id") == trial_id and row.get("attempt") == attempt:
                    return row
            return self.event(event_type, trial_id=trial_id, attempt=attempt, **fields)

    def events_for_run(self, run_id: str, *, judgment_round: int | None = None) -> list[dict]:
        """All events linked to one attempt ``run_id`` (and optionally one ``judgment_round``)."""
        parsed = parse_run_id(run_id)
        out = []
        for row in read_jsonl(self.events_path):
            matches = row.get("run_id") == run_id
            if not matches and parsed is not None:
                matches = (row.get("trial_id") == parsed["trial_id"]
                           and row.get("attempt") == parsed["attempt"])
            if not matches:
                continue
            if judgment_round is not None and row.get("judgment_round") != judgment_round:
                continue
            out.append(row)
        return out

    # ---- trials & per-attempt verdicts ----------------------------------------------
    def trial_dir(self, trial_id: str) -> Path:
        if not isinstance(trial_id, str) or TRIAL_ID.fullmatch(trial_id) is None:
            raise ValueError("invalid trial_id")
        path = self.trials_dir / trial_id
        if path.resolve().parent != self.dir.resolve() / "trials":
            raise ValueError("trial directory escaped its campaign")
        return path

    def attempt_dir(self, trial_id: str, attempt: int) -> Path:
        return self.trial_dir(trial_id) / f"attempt-{int(attempt)}"

    def attempt_verdict_path(self, trial_id: str, attempt: int) -> Path:
        return self.attempt_dir(trial_id, attempt) / ATTEMPT_VERDICT_FILENAME

    def save_attempt_verdict(
        self,
        trial_id: str,
        attempt: int,
        record: dict,
        *,
        emit_event: bool = False,
    ) -> Path:
        """Atomically persist ``attempt_verdict.json`` (written before recovery state cleanup)."""
        path = self.attempt_verdict_path(trial_id, attempt)
        with self._lock:
            write_json(path, record)
            if emit_event:
                self._emit_attempt_verdict_event_once(trial_id, int(attempt), record)
        return path

    def _emit_attempt_verdict_event_once(self, trial_id: str, attempt: int, record: dict) -> dict | None:
        run_id = record.get("run_id") or make_run_id(self.campaign_id, trial_id, attempt)
        jround = int(record.get("judgment_round") or 1)
        existing = read_jsonl(self.events_path)
        for row in existing:
            if (row.get("kind") == "attempt_verdict"
                    and row.get("run_id") == run_id
                    and row.get("judgment_round") == jround):
                return None
        decision = record.get("decision") or {}
        verification = record.get("verification") or {}
        evidence_ref = _primary_evidence_ref_from_verdict(record)
        summary = (
            decision.get("reason")
            or (record.get("inference") or {}).get("reasoning")
            or f"{trial_id}/attempt-{attempt}: {decision.get('verdict') or verification.get('status')}"
        )
        return self.event(
            "attempt_verdict",
            trial_id=trial_id,
            attempt=attempt,
            run_id=run_id,
            judgment_round=jround,
            source="verifier",
            target=run_id,
            summary=summary,
            evidence_ref=evidence_ref,
            decision=decision.get("verdict"),
            scheduler_status=decision.get("scheduler_status"),
            verification_status=verification.get("status"),
            ranking_eligible=verification.get("ranking_eligible"),
            failure_kind=verification.get("failure_kind"),
            failure_category=verification.get("failure_category"),
            provenance=record.get("provenance"),
        )

    def load_attempt_verdict(self, trial_id: str, attempt: int) -> dict | None:
        try:
            path = self.attempt_verdict_path(trial_id, attempt)
        except ValueError:
            return None
        return read_json(path)

    def attempt_verdicts(self, trial_id: str) -> list[dict]:
        try:
            tdir = self.trial_dir(trial_id)
        except ValueError:
            return []
        if not tdir.is_dir():
            return []
        found: list[tuple[int, dict]] = []
        for child in tdir.iterdir():
            if not child.is_dir():
                continue
            match = ATTEMPT_DIR.fullmatch(child.name)
            if not match:
                continue
            data = read_json(child / ATTEMPT_VERDICT_FILENAME)
            if isinstance(data, dict):
                found.append((int(match.group(1)), data))
        found.sort(key=lambda item: item[0])
        return [item[1] for item in found]

    def backfill_attempt_verdict(
        self,
        trial_id: str,
        attempt: int,
        *,
        spec: dict | None = None,
        split: dict | None = None,
        trial: dict | None = None,
        job: dict | None = None,
        judgment_round: int = 1,
        emit_event: bool = True,
    ) -> dict:
        """Idempotently reconstruct and persist ``attempt_verdict.json`` after an interrupted write."""
        from .replay import build_reconstructed_attempt

        attempt_no = int(attempt)
        with self._lock:
            existing = self.load_attempt_verdict(trial_id, attempt_no)
            if (isinstance(existing, dict)
                    and int(existing.get("judgment_round") or 1) >= int(judgment_round)
                    and (existing.get("decision") or {}).get("scheduler_status") not in ("running", "queued")):
                if emit_event:
                    self._emit_attempt_verdict_event_once(trial_id, attempt_no, existing)
                return existing

            campaign_doc = read_json(self.campaign_path) or {}
            if spec is not None or split is not None:
                campaign_doc = dict(campaign_doc)
                if spec is not None:
                    campaign_doc["spec"] = spec
                if split is not None:
                    state = dict(campaign_doc.get("state") or {})
                    prov = dict(state.get("provenance") or {})
                    prov["split"] = split
                    state["provenance"] = prov
                    campaign_doc["state"] = state

            trial_doc = trial if trial is not None else self.load_trial(trial_id)
            events = read_jsonl(self.events_path)
            record = build_reconstructed_attempt(
                self.dir,
                trial_id,
                attempt_no,
                campaign_doc=campaign_doc,
                trial_doc=trial_doc,
                events=events,
                job=job,
                judgment_round=int(judgment_round),
                provenance="backfilled",
            )
            self.save_attempt_verdict(trial_id, attempt_no, record, emit_event=emit_event)
            return record

    def backfill_missing_verdicts(self, *, jobs=None, emit_event: bool = True, skip_active: bool = False) -> list[dict]:
        """Scan all trials/attempt dirs and idempotently backfill any finished attempt missing a verdict."""
        finished_statuses = ("succeeded", "failed", "cancelled")
        backfilled: list[dict] = []
        if not self.trials_dir.is_dir():
            return backfilled
        with self._lock:
            for tdir in sorted(self.trials_dir.iterdir()):
                if not tdir.is_dir() or TRIAL_ID.fullmatch(tdir.name) is None:
                    continue
                trial_id = tdir.name
                trial = self.load_trial(trial_id)
                attempt_nos: set[int] = set()
                by_no: dict[int, dict] = {}
                for entry in (trial or {}).get("attempts") or []:
                    if isinstance(entry.get("attempt"), int):
                        attempt_nos.add(entry["attempt"])
                        by_no[entry["attempt"]] = entry
                for child in tdir.iterdir():
                    if child.is_dir():
                        m = ATTEMPT_DIR.fullmatch(child.name)
                        if m:
                            attempt_nos.add(int(m.group(1)))
                for attempt_no in sorted(attempt_nos):
                    if skip_active and (trial or {}).get("status") == "running" and attempt_no == max(attempt_nos):
                        # The driver will publish an authoritative resolution when settling this attempt.
                        continue
                    if self.load_attempt_verdict(trial_id, attempt_no) is not None:
                        continue
                    entry = by_no.get(attempt_no) or {}
                    cmd = read_json(self.attempt_dir(trial_id, attempt_no) / "command.json") or {}
                    job_id = entry.get("job_id") or cmd.get("job_id")
                    job = jobs.get(job_id) if (jobs is not None and job_id) else None
                    # Skip still-running live jobs; backfill finished or orphaned ones.
                    if job is not None and job.get("status") not in finished_statuses:
                        continue
                    if job is None and entry.get("status") == "running" and jobs is not None:
                        # Job disappeared from JobManager (e.g. crash/restart): treat as orphaned and backfill
                        pass
                    elif job is None and entry.get("status") == "running" and jobs is None:
                        continue
                    rec = self.backfill_attempt_verdict(
                        trial_id, attempt_no, trial=trial, job=job, emit_event=emit_event,
                    )
                    backfilled.append(rec)
        return backfilled

    def next_trial_id(self) -> str:
        with self._lock:
            existing = [p.name for p in self.trials_dir.glob("t*") if p.is_dir()] if self.trials_dir.exists() else []
            numbers = [int(name[1:]) for name in existing if name[1:].isdigit()]
            trial_id = f"t{(max(numbers) + 1) if numbers else 1:03d}"
            self.trial_dir(trial_id).mkdir(parents=True, exist_ok=True)
            return trial_id

    def save_trial(self, record: dict) -> None:
        with self._lock:
            record["updated_unix_s"] = time.time()
            write_json(self.trial_dir(record["trial_id"]) / "trial.json", record)

    def load_trial(self, trial_id: str) -> dict | None:
        try:
            path = self.trial_dir(trial_id)
        except ValueError:
            return None
        return read_json(path / "trial.json")

    def trials(self) -> list[dict]:
        if not self.trials_dir.exists():
            return []
        records = [read_json(p / "trial.json") for p in sorted(self.trials_dir.iterdir()) if p.is_dir()]
        return sorted((r for r in records if r), key=lambda r: r["trial_id"])


# ---- knowledge store ---------------------------------------------------------------------
# Resource facts carried over from earlier reports (spec §6.4). Convergence facts start empty: earlier
# results used the old Adam.
def _socket_fact(arch: str, fact_id: str) -> dict:
    limit = max_socket_resnet_width(arch)
    return {"id": fact_id, "kind": "resource", "task": "donkey_resnet18_single",
            "model": {"arch": arch}, "when": {"transport": "socket_json", "base_width_min": limit + 1},
            "outcome": "rejected", "fact": f"{arch} 宽度大于 {limit} 时 Socket JSON 单条消息超过 64 MB 上限",
            "source": "apps/console/presets.py validate_single"}


SEED_FACTS = [
    {"id": "seed-cifar-w64-batch16", "kind": "resource", "task": "donkey_resnet18_single",
     "model": {"arch": "resnet18", "stem": "cifar", "base_width": 64}, "when": {"batch_min": 16, "workers_max": 1},
     "outcome": "tight",
     "fact": "cifar stem、w64、batch 16 时显存吃紧：layer1 每个卷积的 im2col 缓冲约 708 MB",
     "source": "docs/experiments/semester_2026_fall（第 19 讲 GEMM 报告）"},
    {"id": "seed-two-w64-workers-batch4", "kind": "resource", "task": "donkey_resnet18_single",
     "model": {"arch": "resnet18", "stem": "cifar", "base_width": 64}, "when": {"workers_min": 2, "per_worker_batch_min": 4},
     "outcome": "oom",
     "fact": "两个 w64 worker 各用 batch 4 时超过 8 GB 显存：WDDM 会悄悄换页、看起来像卡死，"
             "需要按 Worker 限制显存池（--worker-memory-mb），限制后直接显存不足",
     "source": "分布式正式训练联调（80d02af）"},
    _socket_fact("resnet18", "seed-socket-json-width"),
    _socket_fact("resnet34", "seed-socket-json-resnet34-width"),
]


def _model_of(args: dict) -> dict:
    return {
        "arch": args.get("arch") or "resnet18",
        "stem": args.get("stem") or "cifar",
        "base_width": int(args.get("base_width", 64)),
        "image_size": args.get("image_size") or "120x160",
        "regression_head": args.get("regression_head") or "global",
        "pretrained": bool(args.get("pretrained")),
    }


def _workers(args: dict) -> int:
    return int(args.get("workers", 1)) if args.get("distributed", "none") != "none" else 1


def fact_matches(fact: dict, args: dict) -> bool:
    if fact.get("scope_unverified"):
        return False
    model = _model_of(args)
    for key, value in (fact.get("model") or {}).items():
        if model.get(key) != value:
            return False
    when = fact.get("when") or {}
    workers = _workers(args)
    batch = int(args.get("batch", 1))
    checks = {
        "batch_min": lambda v: batch >= v,
        "workers_min": lambda v: workers >= v,
        "workers_max": lambda v: workers <= v,
        "workers": lambda v: workers == v,
        "per_worker_batch_min": lambda v: batch / max(1, workers) >= v,
        "transport": lambda v: args.get("transport") == v and workers > 1,
        "base_width_min": lambda v: model["base_width"] >= v,
        "distributed": lambda v: args.get("distributed", "none") == v,
        "dtype": lambda v: args.get("dtype", "float32") == v,
        "max_samples": lambda v: True,
    }
    return all(checks.get(key, lambda _v: True)(value) for key, value in when.items())


def _write_bytes_atomic(dest: Path, data: bytes) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(f".{dest.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_bytes(data)
    replace(tmp, dest)


class KnowledgeBase:
    def __init__(self, path: Path):
        self.path = Path(path)
        self._lock = threading.Lock()

    def ensure_seeded(self) -> None:
        with self._lock:
            rows = {row["id"]: row for row in read_jsonl(self.path)}
            now = time.time()
            for fact in SEED_FACTS:
                old = rows.get(fact["id"], {})
                current = {**old, **fact, "semantics_version": KNOWLEDGE_SEMANTICS_VERSION,
                           "code_hash": None, "created_unix_s": old.get("created_unix_s", now), "origin": "import"}
                if old != current:
                    append_jsonl(self.path, current)
            for old in rows.values():
                if (old.get("semantics_version") != KNOWLEDGE_SEMANTICS_VERSION
                        or old.get("origin") != "trial" or old.get("outcome") != "oom"
                        or _model_of({}).keys() <= (old.get("model") or {}).keys()):
                    continue
                # Older trial facts lack architecture and image size. Resolve from the recorded run when available.
                source = old.get("source")
                saved = read_json(Path(source) / "command.json") if source else None
                if not saved and source:
                    saved = read_json(Path(source) / "config.json")
                args = (saved or {}).get("args")
                current = dict(old)
                if isinstance(args, dict) and args:
                    current["model"] = _model_of({**old["model"], **args})
                    current.pop("scope_unverified", None)
                else:
                    current["scope_unverified"] = True
                if old != current:
                    append_jsonl(self.path, current)

    def create_snapshot(self, dest_path: str | Path) -> dict:
        """Atomically snapshot this knowledge store to ``dest_path`` for isolated experiment arms."""
        dest = Path(dest_path)
        if not self.path.exists():
            self.ensure_seeded()
        with self._lock:
            data = self.path.read_bytes() if self.path.is_file() else b""
            _write_bytes_atomic(dest, data)
            facts = self.facts()
        return {
            "source_path": str(self.path),
            "snapshot_path": str(dest),
            "sha256": sha256_bytes(data),
            "fact_count": len(facts),
            "created_unix_s": time.time(),
        }

    @classmethod
    def from_snapshot(cls, snapshot_path: str | Path, dest_path: str | Path) -> tuple[KnowledgeBase, dict]:
        """Initialize an isolated KnowledgeBase at ``dest_path`` by copying ``snapshot_path``."""
        src = Path(snapshot_path)
        dst = Path(dest_path)
        if not src.is_file():
            raise FileNotFoundError(src)
        data = src.read_bytes()
        _write_bytes_atomic(dst, data)
        kb = cls(dst)
        return kb, {
            "source_path": str(src),
            "snapshot_path": str(src),
            "target_path": str(dst),
            "initial_sha256": sha256_bytes(data),
            "fact_count": len(kb.facts()),
            "created_unix_s": time.time(),
        }

    def facts(self, kind: str | None = None) -> list[dict]:
        # Revisions are appended so migration preserves the original evidence and is restartable.
        rows = {row["id"]: row for row in read_jsonl(self.path)}
        return [r for r in rows.values() if (kind is None or r.get("kind") == kind)
                and r.get("semantics_version") == KNOWLEDGE_SEMANTICS_VERSION]

    def add(self, fact: dict) -> dict:
        fact = {"semantics_version": KNOWLEDGE_SEMANTICS_VERSION, "created_unix_s": time.time(), **fact}
        with self._lock:
            if any(r.get("id") == fact.get("id") for r in read_jsonl(self.path)):
                return fact
            append_jsonl(self.path, fact)
        return fact

    def predicted_failure(self, task: str, args: dict) -> dict | None:
        """A fact that says this configuration runs out of memory (or is refused) on this machine."""
        for fact in self.facts("resource"):
            if fact.get("task") in (None, task) and fact.get("outcome") in ("oom", "rejected") \
                    and fact_matches(fact, args):
                return fact
        return None

    def warnings(self, task: str, args: dict) -> list[dict]:
        return [f for f in self.facts("resource") if f.get("task") in (None, task) and f.get("outcome") == "tight"
                and fact_matches(f, args)]

    def record_oom(self, task: str, args: dict, *, evidence: str, code_hash: str | None) -> dict:
        model = _model_of(args)
        workers = _workers(args)
        when = {"batch_min": int(args.get("batch", 1)), "workers": workers,
                "distributed": args.get("distributed", "none"), "dtype": args.get("dtype", "float32")}
        fact_id = (
            f"oom-{model['arch']}-{model['stem']}-w{model['base_width']}-{model['image_size']}"
            f"-{model['regression_head']}-{'pt' if model['pretrained'] else 'sc'}"
            f"-{when['dtype']}-b{when['batch_min']}-{when['distributed']}{workers}"
        )
        return self.add({"id": fact_id, "kind": "resource", "task": task, "model": model, "when": when,
                         "outcome": "oom", "fact": f"{model['arch']}、{model['stem']} stem、w{model['base_width']}、"
                         f"{model['image_size']}（{model['regression_head']}，{when['dtype']}）、batch "
                         f"{when['batch_min']}（{workers} 个进程）训练时显存不足", "source": evidence,
                         "code_hash": code_hash, "origin": "trial"})


def snapshot_knowledge_base(source: KnowledgeBase | str | Path, dest_path: str | Path) -> tuple[KnowledgeBase, dict]:
    """Create an isolated ``KnowledgeBase`` at ``dest_path`` seeded from ``source`` without mutating ``source``."""
    if isinstance(source, KnowledgeBase):
        info = source.create_snapshot(dest_path)
        kb = KnowledgeBase(Path(dest_path))
        return kb, {
            "source_path": info["source_path"],
            "snapshot_path": info["source_path"],
            "target_path": info["snapshot_path"],
            "initial_sha256": info["sha256"],
            "fact_count": info["fact_count"],
            "created_unix_s": info["created_unix_s"],
        }
    return KnowledgeBase.from_snapshot(source, dest_path)
