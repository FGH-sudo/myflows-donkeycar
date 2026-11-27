"""Executor (spec §6.3, P0·2): idempotent job submission via persistent dispatch_id, monitoring and outcome classification."""

from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path

from apps.common.gpu_lock import acquired_unix_s
from apps.console.presets import TRAIN_MODULE, single_job, validate_single
from apps.train.common.outcome import categorized_failure

from .files import read_json, write_json
from .provenance import code_state
from .state import (
    bind_dispatch_job,
    lookup_dispatch,
    make_dispatch_id,
    record_dispatch_intent,
    recover_unrecorded_dispatches,
)
from .verifier import OnlineMonitor

FINISHED = ("succeeded", "failed", "cancelled")


class Executor:
    def __init__(self, jobs, *, python: str, module: str = TRAIN_MODULE, poll_s: float = 1.0):
        self.jobs = jobs
        self.python = python
        self.module = module
        self.poll_s = float(poll_s)

    def find_dispatched_job(
        self,
        store,
        dispatch_id: str,
        *,
        run_dir: Path | None = None,
        trial_id: str | None = None,
        attempt_no: int | None = None,
    ) -> dict | None:
        """Locate an already-submitted job for ``dispatch_id`` across JobManager, ledger and command.json."""
        return lookup_dispatch(
            store.dir,
            dispatch_id,
            self.jobs,
            run_dir=run_dir,
            campaign_id=store.campaign_id,
            trial_id=trial_id,
            attempt=attempt_no,
        )

    def recover_unrecorded(self, store) -> list[dict]:
        """Adopt any jobs submitted to JobManager before a crash prevented trial.json write-back."""
        return recover_unrecorded_dispatches(store, self.jobs)

    def submit(
        self,
        store,
        trial: dict,
        attempt_no: int,
        *,
        overrides: dict | None = None,
        cause: str = "first",
        dispatch_id: str | None = None,
    ) -> dict:
        """Start one attempt idempotently.

        ``cause`` is ``first``, ``retry`` (infrastructure failure) or ``rollback``, whose ``overrides``
        (``resume_state`` and the reduced ``lr``) go through the same argument whitelist.

        A deterministic ``dispatch_id`` is persisted in ``<campaign_dir>/dispatches.json`` BEFORE
        calling ``JobManager.submit`` and attached to the job record. If the process crashes after
        job submission and before attempt write-back, recovery locates the existing job by
        ``dispatch_id`` and adopts it cleanly so the same attempt is submitted only once.
        """
        run_dir = store.attempt_dir(trial["trial_id"], attempt_no)
        run_dir.mkdir(parents=True, exist_ok=True)
        resolved_dispatch_id = dispatch_id or make_dispatch_id(
            "start_training",
            campaign_id=store.campaign_id,
            trial_id=trial["trial_id"],
            attempt=attempt_no,
        )

        repo_root = Path(getattr(self.jobs, "repo_root", Path.cwd()))
        args = dict(trial["resolved_args"])
        if overrides:
            args = validate_single({**args, **overrides}, repo_root)

        # Idempotent adoption check: never double-submit an already-dispatched attempt.
        existing = self.find_dispatched_job(
            store,
            resolved_dispatch_id,
            run_dir=run_dir,
            trial_id=trial["trial_id"],
            attempt_no=attempt_no,
        )
        if existing is not None:
            return self._adopt_existing(
                store,
                trial,
                attempt_no,
                run_dir=run_dir,
                dispatch_id=resolved_dispatch_id,
                existing=existing,
                args=args,
                overrides=overrides,
                cause=cause,
                repo_root=repo_root,
            )

        suffix = {"retry": f" · 重试 {attempt_no - 1}", "rollback": " · 回滚"}.get(cause, "")
        label = f"AutoPilot · {store.campaign_id} · {trial['trial_id']}{suffix}"
        kwargs = single_job(
            args,
            self.python,
            label=label,
            module=self.module,
            extra={
                "campaign_id": store.campaign_id,
                "trial_id": trial["trial_id"],
                "attempt": attempt_no,
                "dispatch_id": resolved_dispatch_id,
            },
        )
        # The training process imports the code as it is now, which may differ from the campaign's start
        launched = code_state(repo_root).get("code_hash")

        # Persist dispatch intent BEFORE calling JobManager.submit so crash recovery has full metadata.
        record_dispatch_intent(
            store.dir,
            resolved_dispatch_id,
            action="start_training",
            target={
                "campaign_id": store.campaign_id,
                "trial_id": trial["trial_id"],
                "attempt": attempt_no,
                "run_dir": str(run_dir),
                "cause": cause,
                "overrides": overrides or {},
                "timeout_s": trial.get("effective_timeout_s"),
            },
            payload_summary={"args": args, "code_hash": launched},
        )

        job = self.jobs.submit(**kwargs, run_dir=run_dir)
        bind_dispatch_job(
            store.dir,
            resolved_dispatch_id,
            job_id=job["id"],
            run_dir=run_dir,
            status="submitted",
            extra={"trial_id": trial["trial_id"], "attempt": attempt_no, "log_path": job.get("log_path")},
        )
        write_json(
            run_dir / "command.json",
            {
                "command": job["command"],
                "args": args,
                "job_id": job["id"],
                "dispatch_id": resolved_dispatch_id,
                "cause": cause,
                "overrides": overrides or {},
            },
        )
        attempt = {
            "attempt": attempt_no,
            "job_id": job["id"],
            "dispatch_id": resolved_dispatch_id,
            "run_dir": str(run_dir),
            "status": "running",
            "failure": None,
            "submitted_unix_s": time.time(),
            "finished_unix_s": None,
            "online_stop": None,
            "log_path": job.get("log_path"),
            "cause": cause,
            "overrides": overrides or {},
            "code_hash": launched,
            "adopted": False,
            "timeout_s": trial.get("effective_timeout_s"),
        }
        trial.setdefault("attempts", []).append(attempt)
        trial["status"] = "running"
        store.save_trial(trial)
        store.event(
            "dispatch",
            trial_id=trial["trial_id"],
            attempt=attempt_no,
            job_id=job["id"],
            dispatch_id=resolved_dispatch_id,
            phase=trial.get("phase"),
            params=trial.get("params"),
        )
        return attempt

    def _adopt_existing(
        self,
        store,
        trial: dict,
        attempt_no: int,
        *,
        run_dir: Path,
        dispatch_id: str,
        existing: dict,
        args: dict,
        overrides: dict | None,
        cause: str,
        repo_root: Path,
    ) -> dict:
        job = existing.get("job") or {}
        job_id = existing["job_id"]
        ledger_entry = existing.get("ledger_entry") or {}
        target = ledger_entry.get("target") or {}
        payload = ledger_entry.get("payload_summary") or {}

        effective_cause = target.get("cause") or cause
        effective_overrides = dict(overrides) if overrides is not None else dict(target.get("overrides") or {})
        effective_args = payload.get("args") or ((job.get("config") or {}).get("args")) or args
        launched = payload.get("code_hash") or code_state(repo_root).get("code_hash")

        bind_dispatch_job(
            store.dir,
            dispatch_id,
            job_id=job_id,
            run_dir=run_dir,
            status="adopted",
            extra={"trial_id": trial["trial_id"], "attempt": attempt_no, "adopted": True},
        )
        if not (run_dir / "command.json").is_file():
            write_json(
                run_dir / "command.json",
                {
                    "command": job.get("command"),
                    "args": effective_args,
                    "job_id": job_id,
                    "dispatch_id": dispatch_id,
                    "cause": effective_cause,
                    "overrides": effective_overrides,
                    "adopted": True,
                },
            )

        attempts = trial.setdefault("attempts", [])
        match = next(
            (
                a
                for a in attempts
                if a.get("attempt") == attempt_no
                or a.get("job_id") == job_id
                or (a.get("dispatch_id") and a.get("dispatch_id") == dispatch_id)
            ),
            None,
        )
        if match is not None:
            match["dispatch_id"] = dispatch_id
            match["job_id"] = job_id
            match["adopted"] = True
            attempt = match
        else:
            attempt = {
                "attempt": attempt_no,
                "job_id": job_id,
                "dispatch_id": dispatch_id,
                "run_dir": str(run_dir),
                "status": "running",
                "failure": None,
                "submitted_unix_s": job.get("created_unix_s") or ledger_entry.get("created_unix_s") or time.time(),
                "finished_unix_s": None,
                "online_stop": None,
                "log_path": job.get("log_path"),
                "cause": effective_cause,
                "overrides": effective_overrides,
                "code_hash": launched,
                "adopted": True,
            }
            attempts.append(attempt)
            attempt["timeout_s"] = target.get("timeout_s") or trial.get("effective_timeout_s")
            attempts.sort(key=lambda a: int(a.get("attempt") or 0))

        if trial.get("status") in ("queued", "running", None):
            trial["status"] = "running"
        store.save_trial(trial)

        existing_dispatches = store.events(0, ("dispatch",))
        already_logged = any(
            e.get("job_id") == job_id or (e.get("dispatch_id") and e.get("dispatch_id") == dispatch_id)
            for e in existing_dispatches
        )
        if not already_logged:
            store.event(
                "dispatch",
                trial_id=trial["trial_id"],
                attempt=attempt_no,
                job_id=job_id,
                dispatch_id=dispatch_id,
                adopted=True,
                phase=trial.get("phase"),
                params=trial.get("params"),
            )
        else:
            store.event(
                "dispatch_adopted",
                trial_id=trial["trial_id"],
                attempt=attempt_no,
                job_id=job_id,
                dispatch_id=dispatch_id,
            )
        return attempt

    def wait(
        self,
        store,
        trial: dict,
        attempt: dict,
        spec: dict,
        *,
        should_stop: Callable[[], bool],
        on_finding: Callable[[dict], None] | None = None,
        abort: Callable[[], bool] = lambda: False,
    ) -> dict:
        """Block until the job ends; stop it early when an online rule fires or the campaign is stopped.

        ``abort`` (the service shutting down) returns at once with the attempt still ``running``: the job keeps
        going and the next service start re-attaches to it.
        """
        run_dir = Path(attempt["run_dir"])
        timeout_s = attempt.get("timeout_s") or spec["budget"]["trial_timeout_s"]
        monitor = OnlineMonitor(
            run_dir,
            spec["online"],
            timeout_s,
            log_path=Path(attempt["log_path"]) if attempt.get("log_path") else None,
        )
        online_stop, cancelled = None, False
        reported = 0
        while True:
            if abort():
                return attempt
            job = self.jobs.get(attempt["job_id"])
            if job is None or job["status"] in FINISHED:
                break
            if online_stop is None and not cancelled:
                stop = monitor.check()
                if stop is not None:
                    online_stop = stop
                    store.event(
                        "online_stop",
                        trial_id=trial["trial_id"],
                        attempt=attempt["attempt"],
                        **stop.to_dict(),
                    )
                    self.jobs.stop(attempt["job_id"])
            for finding in monitor.findings[reported:]:
                if on_finding is not None:
                    on_finding({**finding, "trial_id": trial["trial_id"]})
            reported = len(monitor.findings)
            if not cancelled and online_stop is None and should_stop():
                cancelled = True
                self.jobs.stop(attempt["job_id"])
            time.sleep(self.poll_s)
        if online_stop is None and not cancelled and job is not None:
            # Rows written after the last poll: a NaN or a divergence there still fails the run. The clock-based
            # checks (hang, timeout) no longer apply once the process has exited.
            stop = monitor.check()
            if stop is not None and stop.kind in ("nan", "diverged"):
                online_stop = stop
                store.event("online_stop", trial_id=trial["trial_id"], attempt=attempt["attempt"], **stop.to_dict())
        result = read_json(run_dir / "result.json")
        attempt.update(self._classify(job, result, online_stop, cancelled))
        attempt["failure"] = categorized_failure(attempt.get("failure"))
        attempt["finished_unix_s"] = time.time()
        acquired = acquired_unix_s(run_dir)
        timing = (result or {}).get("timing") or {}
        attempt["run_s"] = timing.get("run_s") or (attempt["finished_unix_s"] - acquired if acquired else 0.0)
        attempt["lock_wait_s"] = timing.get("lock_wait_s")
        attempt["returncode"] = (job or {}).get("returncode")
        store.save_trial(trial)
        if attempt.get("dispatch_id") and attempt.get("job_id"):
            bind_dispatch_job(
                store.dir,
                attempt["dispatch_id"],
                job_id=attempt["job_id"],
                run_dir=run_dir,
                status=attempt.get("status") or "finished",
                extra={
                    "finished_unix_s": attempt["finished_unix_s"],
                    "run_s": attempt["run_s"],
                    "returncode": attempt["returncode"],
                },
            )
        return attempt

    @staticmethod
    def _classify(job: dict | None, result: dict | None, online_stop, cancelled: bool) -> dict:
        if online_stop is not None:
            stop = online_stop.to_dict()
            failure = {
                "kind": online_stop.kind,
                "message": online_stop.message,
                "source": "online",
                **{k: stop[k] for k in ("step", "since_step") if k in stop},
            }
            return {"status": "failed", "failure": failure, "online_stop": stop}
        if cancelled:
            return {"status": "cancelled", "failure": None, "note": "campaign 停止"}
        if job is None:
            if result is not None and result.get("status") in ("succeeded", "stopped"):
                return {"status": result["status"], "failure": None}
            return {"status": "failed", "failure": {"kind": "crash", "category": "platform", "message": "控制台任务记录丢失"}}
        if result is not None and result.get("failure"):
            failure = dict(result["failure"])
            failure.setdefault("source", "result")
            return {"status": "failed", "failure": failure}
        if result is not None and result.get("status") in ("succeeded", "stopped"):
            if job["status"] == "cancelled" and result.get("status") == "stopped":
                return {"status": "cancelled", "failure": None, "note": "任务在控制台被停止"}
            return {"status": result["status"], "failure": None}
        if job["status"] == "cancelled":
            return {"status": "cancelled", "failure": None, "note": job.get("error") or "任务被取消"}
        message = job.get("error") or f"退出码 {job.get('returncode')}"
        if job.get("returncode") == 2:
            return {"status": "failed", "failure": {"kind": "crash", "category": "config", "message": message}}
        return {"status": "failed", "failure": {"kind": "crash", "message": f"训练进程异常结束且没有 result.json：{message}"}}
