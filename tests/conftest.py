"""Shared pytest fixtures.

Test isolation for the data-driven wake-reliability log: several wake-test paths
call :func:`my_stt_tts.config.record_wake_outcome`, which by default writes the
repo-local ``debug/wake_stats.json``. An autouse fixture redirects that path to a
per-test temp file so the test suite never pollutes (or reads) the real on-disk log
— keeping reliability assertions deterministic regardless of the developer's local
debug/ state. The same fixture redirects the ccc ledger and hides the real ``ai``
router so mocked brain tests can never create actual LLM calls or ledger rows.
"""

from __future__ import annotations

import os

import pytest

# Other repos' checkouts (claude-command-center, mydotfiles, browser-login) resolve
# the legacy way (my_stt_tts/repo_resolver.py), so module constants computed at
# import and every child process see a fixed layout, never this host's code-root
# registry. tests/test_repo_resolver.py removes the variable for its own children.
os.environ["MSTT_NO_CODEROOT"] = "1"


@pytest.fixture(autouse=True)
def _isolate_wake_stats(tmp_path_factory, monkeypatch):
    """Isolate persistent diagnostics and prohibit real routed/ledger LLM calls."""
    root = tmp_path_factory.mktemp("test_state")
    target = root / "wake_stats.json"
    monkeypatch.setattr("my_stt_tts.config.wake_stats_path", lambda: str(target))
    monkeypatch.setenv("CCC_HOME", str(root / "ccc"))
    monkeypatch.setenv("AI_BIN", str(root / "missing-ai"))
    return target
