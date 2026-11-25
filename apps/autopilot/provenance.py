"""Code, data and split fingerprints: a trial's identity is sha256(config, data, split, code) (spec §6.2)."""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

from apps.common.environment import environment  # compatibility export

CODE_SUFFIXES = (".py", ".cu", ".cuh", ".cpp", ".h", ".inc", ".proto", ".js", ".mjs")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def file_hash(path: str | Path) -> str | None:
    try:
        return sha256_bytes(Path(path).read_bytes())
    except OSError:
        return None


def canonical(value) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=str)


def fingerprint(resolved_config: dict, data_hash: str | None, split_hash: str | None, code_hash: str | None) -> str:
    payload = {"config": resolved_config, "data": data_hash, "split": split_hash, "code": code_hash}
    return sha256_bytes(canonical(payload).encode("utf-8"))


def _git(args: list[str], cwd: Path) -> str | None:
    try:
        result = subprocess.run(["git", *args], cwd=cwd, capture_output=True, timeout=30, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if result.returncode:
        return None
    return result.stdout.decode("utf-8", errors="replace")


def _repo_state(directory: Path) -> dict:
    """HEAD plus a hash of uncommitted code changes (tracked diff and untracked code files)."""
    head = _git(["rev-parse", "HEAD"], directory)
    if head is None:
        return {"head": None, "dirty_hash": None, "dirty_files": []}
    patterns = [f"*{suffix}" for suffix in CODE_SUFFIXES]
    diff = _git(["diff", "HEAD", "--", *patterns], directory) or ""
    untracked = [p for p in (_git(["ls-files", "--others", "--exclude-standard", "--", *patterns], directory)
                             or "").splitlines() if p and not p.startswith(("runs/", "docs/"))]
    digest = hashlib.sha256(diff.encode("utf-8"))
    for rel in sorted(untracked):
        digest.update(rel.encode("utf-8"))
        digest.update((file_hash(directory / rel) or "").encode("ascii"))
    changed = (_git(["diff", "HEAD", "--name-only", "--", *patterns], directory) or "").splitlines()
    dirty = sorted(set(changed) | set(untracked))
    return {"head": head.strip(), "dirty_hash": digest.hexdigest() if dirty else None, "dirty_files": dirty[:50]}


def code_state(repo_root: Path) -> dict:
    """Both repositories (root and the nested MyFlows) and one combined ``code_hash``."""
    repo_root = Path(repo_root)
    repos = {"root": _repo_state(repo_root), "MyFlows": _repo_state(repo_root / "MyFlows")}
    combined = canonical({name: [state["head"], state["dirty_hash"]] for name, state in repos.items()})
    return {"repos": repos, "code_hash": sha256_bytes(combined.encode("utf-8"))}


def data_hash(data_dir: Path, catalog: str = "catalog_generated.catalog") -> str | None:
    """The tub's manifest and catalog (labels and file list); the images themselves are not hashed."""
    data_dir = Path(data_dir)
    parts = [file_hash(data_dir / name) for name in ("manifest.json", catalog, f"{catalog}_manifest")]
    if not any(parts):
        images = sorted(p.name for p in (data_dir / "images").glob("*.jpg")) if (data_dir / "images").is_dir() else []
        if not images:
            return None
        return sha256_bytes("\n".join(images).encode("utf-8"))
    return sha256_bytes(canonical(parts).encode("utf-8"))


def _sha256_file(path: Path, chunk_size: int = 65536) -> tuple[str, int]:
    digest = hashlib.sha256()
    total = 0
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
            total += len(chunk)
    return digest.hexdigest(), total


def _resolve_image_rel(data_dir: Path, item: str | Path) -> Path:
    text = str(item).replace("\\", "/").strip()
    rel = Path(text)
    if rel.is_absolute():
        rel = rel.resolve().relative_to(data_dir.resolve())
    if ".." in rel.parts:
        raise ValueError(f"image path escapes data_dir: {item}")
    if not rel.parts:
        raise ValueError("empty image path")
    if rel.parts[0] != "images" and not (data_dir / rel).is_file():
        candidate = Path("images") / rel.name
        if (data_dir / candidate).is_file() or (data_dir / "images").is_dir():
            rel = candidate
    return rel


def image_content_digest(
    data_dir: str | Path,
    *,
    catalog: str = "catalog_generated.catalog",
    relative_paths: list[str | Path] | None = None,
    max_samples: int | None = None,
) -> dict:
    """SHA-256 content digest over actual image file bytes in a dataset or sample batch.

    Complements ``data_hash`` (which covers manifest/catalog/filenames) so controlled comparisons can verify
    the exact pixel-file snapshot on disk.
    """
    data_dir = Path(data_dir)
    limit = int(max_samples) if max_samples is not None and int(max_samples) > 0 else None
    entries: list[Path] = []
    if relative_paths is not None:
        scope = "explicit_paths"
        for item in relative_paths:
            entries.append(_resolve_image_rel(data_dir, item))
        if limit is not None:
            entries = entries[:limit]
    else:
        catalog_path = data_dir / catalog if catalog else None
        if catalog_path is not None and catalog_path.is_file():
            scope = "catalog"
            with catalog_path.open("r", encoding="utf-8") as handle:
                for line in handle:
                    if not line.strip():
                        continue
                    try:
                        record = json.loads(line)
                    except ValueError:
                        continue
                    name = record.get("cam/image_array") if isinstance(record, dict) else None
                    if not name:
                        continue
                    rel = Path(str(name).replace("\\", "/"))
                    if ".." in rel.parts:
                        continue
                    if not rel.parts or rel.parts[0] != "images":
                        rel = Path("images") / rel.name
                    entries.append(rel)
                    if limit is not None and len(entries) >= limit:
                        break
        elif (data_dir / "images").is_dir():
            scope = "images_dir"
            jpgs = sorted((data_dir / "images").glob("*.jpg"), key=lambda p: p.name)
            if limit is not None:
                jpgs = jpgs[:limit]
            entries = [Path("images") / p.name for p in jpgs]
        else:
            scope = "missing"

    agg = hashlib.sha256()
    image_count = 0
    total_bytes = 0
    missing_images: list[str] = []
    root_resolved = data_dir.resolve()
    for rel in entries:
        rel_posix = rel.as_posix()
        full = (data_dir / rel).resolve()
        if not full.is_relative_to(root_resolved) or not full.is_file():
            missing_images.append(rel_posix)
            agg.update(f"{rel_posix}\0MISSING\n".encode("utf-8"))
            continue
        try:
            img_sha, size = _sha256_file(full)
        except OSError:
            missing_images.append(rel_posix)
            agg.update(f"{rel_posix}\0MISSING\n".encode("utf-8"))
            continue
        image_count += 1
        total_bytes += size
        agg.update(f"{rel_posix}\0{size}\0{img_sha}\n".encode("utf-8"))

    digest = agg.hexdigest() if (image_count > 0 or missing_images) else None
    return {
        "algorithm": "sha256",
        "digest": digest,
        "image_count": image_count,
        "total_bytes": total_bytes,
        "missing_images": missing_images,
        "scope": scope,
        "max_samples": int(max_samples) if max_samples is not None else None,
    }


def evaluator_fingerprint(repo_root: str | Path, module: str = "apps.train.evaluate_donkey") -> dict:
    """Stable SHA-256 fingerprint of the evaluator script/module used for scoring."""
    repo_root = Path(repo_root)
    parts = [p for p in str(module).split(".") if p]
    if not parts:
        return {"module": str(module), "path": None, "sha256": None}
    candidates = [
        repo_root.joinpath(*parts).with_suffix(".py"),
        repo_root.joinpath(*parts) / "__init__.py",
    ]
    for candidate in candidates:
        if candidate.is_file():
            try:
                rel = candidate.resolve().relative_to(repo_root.resolve()).as_posix()
            except ValueError:
                rel = str(candidate)
            return {"module": str(module), "path": rel, "sha256": file_hash(candidate)}
    return {"module": str(module), "path": None, "sha256": None}
