"""Other repos' checkouts are found in either layout (my_stt_tts/repo_resolver.py).

Regression: the paths into claude-command-center (the spikes' venv and
``command_center``, its inspect fixtures), mydotfiles (``bin/ai.py``) and
browser-login (``bin/secret-run``) spelled the vault layout
``~/obsidian/42-Git/<category>/<name>``, and the SwiftBar plugin named this
repo's own vault path; they broke once a repo moved to
``$CODE_ROOT/<host>/<owner>/<repo>``. A child process with a temp ``HOME``
(holding a copy of the installed coderoot resolver) and a temp
``XDG_CONFIG_HOME`` registry prints the import-time values; they follow the
registry with every target ``moved`` and with every target ``legacy``, and
without the resolver they stay the legacy vault paths. The shell scripts ask
``repos path`` and fall back to the vault path without it; the plugin finds
``mac-voice`` beside the file its link chain ends in.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
INSTALLED = Path.home() / ".local" / "lib" / "coderoot" / "coderoot.py"
OFF_ENV = "MSTT_NO_CODEROOT"
#: id -> legacy key of every repo this one reaches.
TARGETS = {
    "claude-command-center": "llms/claude-command-center",
    "mydotfiles": "home/mydotfiles",
    "browser-login": "home/browser-login",
}
#: The import-time values a child process prints.
CHILD = """
import sys
sys.path[:0] = [sys.argv[1] + "/src", sys.argv[1] + "/scripts", sys.argv[1] + "/scripts/spikes"]
import _bootstrap, bridge_spike_lib, s_inspect_check
from my_stt_tts import brain, decide
print(_bootstrap.CCC_CHECKOUT)
print(bridge_spike_lib.CCC_REPO)
print(s_inspect_check.FIXTURES)
print(brain.Brain._ai_bin())
print(decide.SECRET_RUN_FALLBACK)
"""
CCC_LINE = re.compile(r"^CCC_REPO=.*$", re.MULTILINE)


def _registry(config: Path, root: Path, legacy: Path, state: str) -> dict[str, Path]:
    """`config`/repos/registry.json holding TARGETS in `state`; their checkouts."""
    entries, where = {}, {}
    for rid, key in TARGETS.items():
        where[rid] = root / "github.com/glensk" / rid if state == "moved" else legacy / key
        bin_dir = where[rid] / "bin"
        bin_dir.mkdir(parents=True, exist_ok=True)
        ai = bin_dir / "ai.py"
        ai.write_text("#!/bin/sh\n", encoding="utf-8")
        ai.chmod(0o755)
        entries[rid] = {
            "id": rid,
            "legacy": key,
            "category": key.split("/", maxsplit=1)[0],
            "host": "github.com",
            "owner": "glensk",
            "repo": rid,
            "aliases": [],
            "state": state,
        }
    (config / "repos").mkdir(parents=True)
    body = {"version": 1, "host": "m1", "root": str(root), "legacyBase": str(legacy)}
    (config / "repos" / "registry.json").write_text(
        json.dumps({**body, "repos": entries}), encoding="utf-8"
    )
    return where


def _child(home: Path, xdg: Path, off: bool = False) -> list[str]:
    env = {"HOME": str(home), "XDG_CONFIG_HOME": str(xdg), "PATH": "/usr/bin:/bin"}
    if off:
        env[OFF_ENV] = "1"
    out = subprocess.run(
        [sys.executable, "-c", CHILD, str(REPO)],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=True,
    )
    return out.stdout.splitlines()


def _home(tmp_path: Path) -> Path:
    home = Path(os.path.realpath(tmp_path)) / "home"
    lib = home / ".local" / "lib" / "coderoot"
    lib.mkdir(parents=True)
    shutil.copy2(INSTALLED, lib / "coderoot.py")
    return home


def _expected(ccc: Path, dots: Path, login: Path) -> list[str]:
    return [
        str(ccc),
        str(ccc),
        str(ccc / "tests/fixtures/inspect"),
        str(dots / "bin/ai.py"),
        str(login / "bin"),
    ]


needs_resolver = pytest.mark.skipif(
    not INSTALLED.is_file(), reason="no installed coderoot resolver"
)


@needs_resolver
@pytest.mark.parametrize("state", ["moved", "legacy"])
def test_constants_follow_the_registry(tmp_path: Path, state: str) -> None:
    home = _home(tmp_path)
    xdg = home / "xdg"
    where = _registry(xdg, home / "code", home / "vault", state)
    assert _child(home, xdg) == _expected(
        where["claude-command-center"], where["mydotfiles"], where["browser-login"]
    )


@needs_resolver
def test_without_resolver_the_legacy_vault_paths_stay(tmp_path: Path) -> None:
    home = _home(tmp_path)
    xdg = home / "xdg"
    _registry(xdg, home / "code", home / "vault", "moved")
    legacy = home / "obsidian/42-Git"
    for key in TARGETS.values():
        ai = legacy / key / "bin/ai.py"
        ai.parent.mkdir(parents=True)
        ai.write_text("#!/bin/sh\n", encoding="utf-8")
        ai.chmod(0o755)
    expected = _expected(
        legacy / "llms/claude-command-center",
        legacy / "home/mydotfiles",
        legacy / "home/browser-login",
    )
    assert _child(home, xdg, off=True) == expected
    (home / ".local/lib/coderoot/coderoot.py").unlink()
    assert _child(home, xdg) == expected


@pytest.mark.parametrize(
    "script", ["scripts/acceptance_setup.sh", "scripts/spikes/scratch_setup.sh"]
)
@pytest.mark.parametrize("with_repos", [True, False])
def test_shell_ccc_checkout_asks_repos_path(tmp_path: Path, script: str, with_repos: bool) -> None:
    line = CCC_LINE.findall((REPO / script).read_text(encoding="utf-8"))
    assert len(line) == 1
    stub = tmp_path / "bin"
    stub.mkdir()
    moved = tmp_path / "code/github.com/glensk/claude-command-center"
    if with_repos:
        repos = stub / "repos"
        repos.write_text(
            f'#!/bin/sh\n[ "$1 $2" = "path claude-command-center" ] && echo {moved}\n',
            encoding="utf-8",
        )
        repos.chmod(0o755)
    home = tmp_path / "home"
    out = subprocess.run(
        ["/bin/bash", "-c", f'{line[0]}\nprintf %s "$CCC_REPO"'],
        env={"HOME": str(home), "PATH": f"{stub}:/usr/bin:/bin"},
        capture_output=True,
        text=True,
        timeout=30,
        check=True,
    )
    legacy = home / "obsidian/42-Git/llms/claude-command-center"
    assert out.stdout == str(moved if with_repos else legacy)


def test_swiftbar_plugin_runs_the_mac_voice_beside_its_link_target(tmp_path: Path) -> None:
    checkout = Path(os.path.realpath(tmp_path)) / "checkout"
    (checkout / "swiftbar").mkdir(parents=True)
    plugin = checkout / "swiftbar/mac-voice.5s.sh"
    shutil.copy2(REPO / "swiftbar/mac-voice.5s.sh", plugin)
    # SwiftBar's dir -> a store-style link -> the checkout file, as Home Manager links it.
    (tmp_path / "store").mkdir()
    (tmp_path / "store/mac-voice.5s.sh").symlink_to(plugin)
    (tmp_path / "plugins").mkdir()
    (tmp_path / "plugins/mac-voice.5s.sh").symlink_to(tmp_path / "store/mac-voice.5s.sh")
    state = tmp_path / "state"
    state.mkdir()
    (state / "status.json").write_text(
        json.dumps({"pid": os.getpid(), "state": "idle", "wake": False}), encoding="utf-8"
    )
    out = subprocess.run(
        ["/bin/bash", str(tmp_path / "plugins/mac-voice.5s.sh")],
        env={
            "HOME": str(tmp_path / "home"),
            "MAC_VOICE_STATE_DIR": str(state),
            "PATH": "/usr/bin:/bin",
        },
        capture_output=True,
        text=True,
        timeout=30,
        check=True,
    )
    assert f"bash={checkout}/mac-voice param1=-n" in out.stdout
