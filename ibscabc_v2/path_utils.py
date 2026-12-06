"""Cross-platform (Linux/Windows) repository & dataset path discovery for IBS-CABC v2.5."""

from __future__ import annotations

import os
import sys
from pathlib import Path

THIS_DIR = Path(__file__).resolve().parent


def resolve_repo_root(repo_root: str | Path | None = None) -> Path | None:
    """Locate the read-only IBS-CABC-public repository automatically."""
    candidates: list[Path] = []
    if repo_root is not None:
        candidates.append(Path(repo_root).expanduser().resolve())
    env_repo = os.environ.get("IBS_CABC_REPO_ROOT")
    if env_repo:
        candidates.append(Path(env_repo).expanduser().resolve())
    # Common layouts on Linux server and local Windows workspace
    candidates.extend(
        [
            THIS_DIR.parent,
            THIS_DIR.parent / "IBS-CABC-public",
            THIS_DIR.parent / "IBS-CABC",
            Path.cwd() / "IBS-CABC-public",
            Path.cwd() / "IBS-CABC",
            Path(r"G:\article\IBS-CABC-public"),
        ]
    )
    for cand in candidates:
        if (cand / "cssd-kg-edr").is_dir() or (cand / "dataset").is_dir():
            return cand
    return None


def resolve_data_root(
    data_root: str | Path | None = None, repo_root: str | Path | None = None
) -> Path:
    """Locate the benchmark dataset directory containing Instances 25 / Instances100-1000 / RealWorldInstances365."""
    if data_root is not None:
        p = Path(data_root).expanduser().resolve()
        if p.is_dir():
            return p
    env_data = os.environ.get("IBS_CABC_DATA_ROOT")
    if env_data:
        p = Path(env_data).expanduser().resolve()
        if p.is_dir():
            return p
    repo = resolve_repo_root(repo_root)
    if repo is not None and (repo / "dataset").is_dir():
        return (repo / "dataset").resolve()
    # Fallback even if not yet created (for --dry-run messages)
    if data_root is not None:
        return Path(data_root).expanduser().resolve()
    if repo is not None:
        return (repo / "dataset").resolve()
    return (THIS_DIR.parent / "IBS-CABC-public" / "dataset").resolve()


def bootstrap_sys_path(repo_root: str | Path | None = None) -> Path | None:
    """Ensure ibscabc_v2 and read-only IBS-CABC-public source packages are importable."""
    if str(THIS_DIR) not in sys.path:
        sys.path.insert(0, str(THIS_DIR))
    repo = resolve_repo_root(repo_root)
    if repo is not None:
        for rel in (
            "cssd-kg-edr/src",
            "cssd-comparison-baselines/src",
            "kraul-dbd-reproduction/src",
            "cssd-dbd-case-study/src",
        ):
            src = repo / rel
            if src.is_dir() and str(src) not in sys.path:
                sys.path.append(str(src))
    return repo
