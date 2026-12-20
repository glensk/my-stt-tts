"""Stdlib-only venv bootstrap for the ``scripts/`` entrypoints.

So ``./scripts/<name>.py`` works without ``uv run`` or manual venv activation: if
the project package isn't importable (i.e. you're running under system Python and
hit ``ModuleNotFoundError: No module named 'numpy'``), re-exec under the uv-managed
project venv with the optional extras the script needs. This module must stay
**stdlib-only** — it runs before the venv exists.

Two call styles:

- ``ensure_venv(extras)``: re-exec under this checkout's venv with ``uv run`` from the
  checkout root (the working directory changes to the checkout).
- ``ensure_venv(extras, project=..., probe=..., no_sync=True)``: an explicit project
  (``OWN_CHECKOUT`` or ``CCC_CHECKOUT``) via ``uv run --project``; argv and the working
  directory stay as they are. Scripts that start with ``#!/usr/bin/env python3`` use it
  instead of a shebang naming an absolute project path.
"""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

_GUARD = "_MSTT_SCRIPT_BOOTSTRAP"

#: This checkout (file-relative, so a worktree or another clone runs its own venv).
OWN_CHECKOUT = Path(__file__).resolve().parent.parent
#: The stdlib-only code-root adapter, loaded by path: the package may not import yet.
_RESOLVER = OWN_CHECKOUT / "src" / "my_stt_tts" / "repo_resolver.py"


def repo_dir(repo_id: str, legacy: str) -> Path:
    """Another repo's checkout (``repos path <id>``): ``my_stt_tts.repo_resolver``."""
    spec = importlib.util.spec_from_file_location("_mstt_scripts_repo_resolver", _RESOLVER)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {_RESOLVER}")
    resolver = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(resolver)
    found: Path = resolver.repo_dir(repo_id, legacy)
    return found


#: The claude-command-center checkout whose venv holds ``iterm2``
#: (`repos path claude-command-center`; env ``CCC_REPO`` wins).
CCC_CHECKOUT = Path(
    os.environ.get("CCC_REPO") or repo_dir("claude-command-center", "llms/claude-command-center")
)


def _probe_ok(module: str) -> bool:
    """True when ``module`` imports, i.e. the wanted venv is already active."""
    try:
        __import__(module)
    except ModuleNotFoundError:
        return False
    return True


def uv_command(
    extras: list[str] | None = None,
    *,
    project: Path | None = None,
    no_sync: bool = False,
    script: Path | None = None,
    argv: list[str] | None = None,
) -> list[str]:
    """The ``uv run`` argv that re-runs ``script`` (default: the caller) with ``argv``."""
    cmd = ["uv", "run"]
    if no_sync:
        cmd.append("--no-sync")
    if project is not None:
        cmd += ["--project", str(project)]
    for extra in extras or []:
        cmd += ["--extra", extra]
    target = script if script is not None else Path(sys.argv[0]).resolve()
    rest = argv if argv is not None else sys.argv[1:]
    return [*cmd, "python", str(target), *rest]


def ensure_venv(
    extras: list[str] | None = None,
    *,
    project: Path | None = None,
    probe: str = "my_stt_tts",
    no_sync: bool = False,
) -> None:
    """Re-exec the calling script under ``uv run`` (+ ``extras``) if the project venv
    isn't active. A no-op when already inside it (probed via importing ``probe``, by
    default ``my_stt_tts``), and guarded by an env flag so the re-exec can't loop.

    ``project`` selects the venv explicitly (``uv run --project``) and keeps the working
    directory; without it the checkout root becomes the working directory (legacy)."""
    if os.environ.get(_GUARD) == "1":
        return
    if _probe_ok(probe):
        return
    cmd = uv_command(extras, project=project, no_sync=no_sync)
    os.environ[_GUARD] = "1"
    if project is None:
        os.chdir(OWN_CHECKOUT)
    try:
        os.execvp("uv", cmd)
    except FileNotFoundError:
        sys.exit(
            "This script needs the project venv. Install uv (https://astral.sh/uv), "
            "then re-run — or invoke it as: uv run " + " ".join(sys.argv)
        )
