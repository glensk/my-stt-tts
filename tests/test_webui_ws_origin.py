"""Origin / token access check on the WebUI's browser-audio routes.

``/ws/audio`` and ``POST /api/webrtc/offer`` carry live mic audio into the turn loop,
and browsers apply no same-origin policy to WebSockets. :func:`audio_access_ok` lets
a loopback same-origin page in without a token and demands ``WEBUI_TOKEN`` (plus an
allowed Origin) from everything else. The unit tests cover the rule; the server tests
start a real :class:`WebUI` on an ephemeral loopback port (audio session stubbed).
"""

from __future__ import annotations

import base64
import http.client
import json
import os
import queue
import socket
import threading
from collections.abc import Iterator
from pathlib import Path

import pytest

from my_stt_tts.config import Config, parse_allowed_origins
from my_stt_tts.events import bus
from my_stt_tts.webui import WebUI, audio_access_ok

# pylint: disable=redefined-outer-name  # pytest fixtures are injected by name

_TOKEN = "fixture-token-1234"
_GH = "https://glensk.github.io"


def _check(
    headers: dict[str, str],
    query: str = "",
    token: str | None = None,
    allowed: tuple[str, ...] = (),
) -> bool:
    ok, _reason = audio_access_ok(
        headers=headers, query=query, token=token, allowed_origins=allowed
    )
    return ok


# --- unit tests of the rule ---------------------------------------------------------


def test_loopback_without_origin_allowed() -> None:
    assert _check({"Host": "127.0.0.1:8765"})


def test_loopback_same_origin_allowed() -> None:
    assert _check({"Host": "127.0.0.1:8765", "Origin": "http://127.0.0.1:8765"})


def test_localhost_and_ipv6_same_origin_allowed() -> None:
    assert _check({"Host": "localhost:8765", "Origin": "http://localhost:8765"})
    assert _check({"Host": "[::1]:8765", "Origin": "http://[::1]:8765"})


def test_upper_case_and_trailing_dot_loopback_allowed() -> None:
    assert _check({"Host": "LOCALHOST:8765", "Origin": "http://localhost:8765"})
    assert _check({"Host": "localhost.:8765"})


def test_header_names_are_case_insensitive() -> None:
    assert _check({"host": "127.0.0.1:8765", "ORIGIN": "http://127.0.0.1:8765"})
    assert not _check({"host": "127.0.0.1:8765", "origin": "https://evil.example"})


def test_missing_host_refused() -> None:
    assert not _check({})
    assert not _check({"Origin": _GH}, query=f"token={_TOKEN}", token=_TOKEN, allowed=(_GH,))


def test_foreign_origin_on_loopback_refused() -> None:
    ok, reason = audio_access_ok(
        headers={"Host": "127.0.0.1:8765", "Origin": "https://evil.example"},
        query="",
        token=None,
        allowed_origins=(),
    )
    assert not ok
    assert reason == "Origin not allowed"


def test_dns_rebinding_refused() -> None:
    assert not _check({"Host": "evil.example:8765", "Origin": "http://evil.example:8765"})


def test_forwarded_loopback_without_token_refused() -> None:
    assert not _check({"Host": "127.0.0.1:8765", "X-Forwarded-For": "203.0.113.7"})
    assert not _check({"Host": "localhost:8765", "CF-Connecting-IP": "203.0.113.7"})


def test_origin_null_always_refused() -> None:
    assert not _check(
        {"Host": "tunnel.example", "Origin": "null"},
        query=f"token={_TOKEN}",
        token=_TOKEN,
        allowed=("null",),
    )
    assert not _check({"Host": "127.0.0.1:8765", "Origin": "null"})


def test_allowlisted_origin_without_configured_token_refused() -> None:
    assert not _check(
        {"Host": "tunnel.example", "Origin": _GH}, query="token=anything", allowed=(_GH,)
    )


def test_allowlisted_origin_with_right_token_allowed() -> None:
    assert _check(
        {"Host": "tunnel.example", "Origin": _GH},
        query=f"token={_TOKEN}",
        token=_TOKEN,
        allowed=(_GH,),
    )


def test_tunnel_without_origin_with_right_token_allowed() -> None:
    assert _check(
        {"Host": "tunnel.example", "X-Forwarded-For": "203.0.113.7"},
        query=f"token={_TOKEN}",
        token=_TOKEN,
    )


def test_wrong_token_refused() -> None:
    ok, reason = audio_access_ok(
        headers={"Host": "tunnel.example", "Origin": _GH},
        query="token=wrong",
        token=_TOKEN,
        allowed_origins=(_GH,),
    )
    assert not ok
    assert _TOKEN not in reason


def test_duplicate_token_refused() -> None:
    assert not _check(
        {"Host": "tunnel.example", "Origin": _GH},
        query=f"token={_TOKEN}&token={_TOKEN}",
        token=_TOKEN,
        allowed=(_GH,),
    )


def test_configured_empty_token_never_matches() -> None:
    assert not _check(
        {"Host": "tunnel.example", "Origin": _GH}, query="token=", token="", allowed=(_GH,)
    )


def test_non_allowlisted_origin_with_right_token_refused() -> None:
    assert not _check(
        {"Host": "tunnel.example", "Origin": "https://evil.example"},
        query=f"token={_TOKEN}",
        token=_TOKEN,
        allowed=(_GH,),
    )


def test_parse_allowed_origins_normalises() -> None:
    assert parse_allowed_origins(" https://Glensk.GitHub.io/ ,, http://a.example") == (
        _GH,
        "http://a.example",
    )
    assert not parse_allowed_origins(None)
    assert not parse_allowed_origins("")


def test_from_env_reads_webui_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("WEBUI_TOKEN", _TOKEN)
    monkeypatch.setenv("WEBUI_ALLOWED_ORIGINS", "https://glensk.github.io/")
    cfg = Config.from_env(dotenv_path=os.devnull)
    assert cfg.webui_token == _TOKEN
    assert cfg.webui_allowed_origins == (_GH,)
    monkeypatch.setenv("WEBUI_TOKEN", "")
    monkeypatch.delenv("WEBUI_ALLOWED_ORIGINS")
    cfg = Config.from_env(dotenv_path=os.devnull)
    assert cfg.webui_token is None
    assert not cfg.webui_allowed_origins


# --- real-server tests ------------------------------------------------------------


@pytest.fixture()
def audio_ui() -> Iterator[tuple[WebUI, int, list[object]]]:
    """A running audio-enabled WebUI on 127.0.0.1:<ephemeral>; sessions are recorded."""
    cfg = Config(sample_rate=16000)
    cfg.webui_token = _TOKEN
    cfg.webui_allowed_origins = (_GH,)
    ui = WebUI(
        cfg,
        on_turn=lambda _t: None,
        on_action=lambda _n, _d: None,
        port=0,
        on_audio_session=lambda _transport: None,
    )
    sessions: list[object] = []
    ui.run_audio_session = sessions.append  # type: ignore[method-assign,assignment]
    answer = {"sdp": "answer", "type": "answer"}
    ui.run_webrtc_session = lambda _offer: answer  # type: ignore[method-assign,assignment]
    port = ui._server.server_address[1]  # type: ignore[attr-defined]
    thread = threading.Thread(target=ui.serve_forever, daemon=True)
    thread.start()
    try:
        yield ui, port, sessions
    finally:
        ui._server.shutdown()  # type: ignore[attr-defined]
        ui._server.server_close()  # type: ignore[attr-defined]


def _upgrade(port: int, path: str = "/ws/audio", **headers: str) -> int:
    """Send a raw RFC 6455 upgrade and return the HTTP status code of the reply."""
    key = base64.b64encode(os.urandom(16)).decode("ascii")
    lines = [
        f"GET {path} HTTP/1.1",
        f"Host: 127.0.0.1:{port}",
        "Upgrade: websocket",
        "Connection: Upgrade",
        f"Sec-WebSocket-Key: {key}",
        "Sec-WebSocket-Version: 13",
    ]
    lines += [f"{name.replace('_', '-')}: {value}" for name, value in headers.items()]
    with socket.create_connection(("127.0.0.1", port), timeout=5) as sock:
        sock.sendall(("\r\n".join(lines) + "\r\n\r\n").encode("ascii"))
        status_line = sock.makefile("rb").readline().decode("ascii")
    return int(status_line.split()[1])


def test_server_foreign_origin_refused(audio_ui: tuple[WebUI, int, list[object]]) -> None:
    _ui, port, sessions = audio_ui
    assert _upgrade(port, Origin="https://evil.example") == 403
    assert not sessions


def test_server_same_origin_loopback_upgrades(
    audio_ui: tuple[WebUI, int, list[object]],
) -> None:
    _ui, port, _sessions = audio_ui
    assert _upgrade(port, Origin=f"http://127.0.0.1:{port}") == 101
    assert _upgrade(port) == 101


def test_server_allowlisted_origin_needs_the_token(
    audio_ui: tuple[WebUI, int, list[object]],
) -> None:
    _ui, port, _sessions = audio_ui
    assert _upgrade(port, f"/ws/audio?token={_TOKEN}", Origin=_GH) == 101
    assert _upgrade(port, Origin=_GH) == 403
    assert _upgrade(port, "/ws/audio?token=wrong", Origin=_GH) == 403


def test_server_webrtc_offer_foreign_origin_refused_as_json(
    audio_ui: tuple[WebUI, int, list[object]],
) -> None:
    _ui, port, _sessions = audio_ui
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        conn.request(
            "POST",
            "/api/webrtc/offer",
            body=json.dumps({"sdp": "v=0", "type": "offer"}),
            headers={"Origin": "https://evil.example", "Content-Type": "text/plain"},
        )
        resp = conn.getresponse()
        body = json.loads(resp.read())
        assert resp.status == 403
        assert "application/json" in (resp.getheader("Content-Type") or "")
        assert "error" in body
    finally:
        conn.close()


def test_server_webrtc_offer_local_still_answers(
    audio_ui: tuple[WebUI, int, list[object]],
) -> None:
    _ui, port, _sessions = audio_ui
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        conn.request(
            "POST",
            "/api/webrtc/offer",
            body=json.dumps({"sdp": "v=0", "type": "offer"}),
            headers={"Content-Type": "application/json"},
        )
        resp = conn.getresponse()
        assert resp.status == 200
        assert json.loads(resp.read())["type"] == "answer"
    finally:
        conn.close()


def _refusal_logs(sub: object) -> list[str]:
    out: list[str] = []
    while True:
        try:
            frame = json.loads(sub.get(timeout=0.2))  # type: ignore[attr-defined]
        except queue.Empty:
            return out
        if frame.get("type") == "log" and "audio access refused" in frame.get("message", ""):
            out.append(frame["message"])


def test_server_refusals_logged_once_per_minute(
    audio_ui: tuple[WebUI, int, list[object]],
) -> None:
    _ui, port, _sessions = audio_ui
    sub = bus.subscribe()
    try:
        long_origin = "https://" + "x" * 200 + ".example"
        assert _upgrade(port, f"/ws/audio?token={_TOKEN}", Origin=long_origin) == 403
        assert _upgrade(port, Origin="https://evil.example") == 403
        logs = _refusal_logs(sub)
    finally:
        bus.unsubscribe(sub)
    assert len(logs) == 1
    assert "/ws/audio" in logs[0]
    assert _TOKEN not in logs[0]
    assert "x" * 100 not in logs[0]  # the attacker-chosen Origin is truncated


def test_settings_payload_never_carries_the_token(
    audio_ui: tuple[WebUI, int, list[object]],
) -> None:
    ui, port, _sessions = audio_ui
    assert _TOKEN not in json.dumps(ui.settings_payload())
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        conn.request("GET", "/api/settings")
        resp = conn.getresponse()
        body = resp.read().decode("utf-8")
        assert resp.status == 200
    finally:
        conn.close()
    assert _TOKEN not in body
    assert "webui_token" not in body
    assert "WEBUI_TOKEN" not in body


def test_docs_and_clients_describe_the_audio_token() -> None:
    root = Path(__file__).resolve().parent.parent

    def read(rel: str) -> str:
        return (root / rel).read_text(encoding="utf-8")

    for rel in (".env.example", "clients/PROTOCOL.md", "clients/web/README.md"):
        assert "WEBUI_TOKEN" in read(rel), rel
    assert "ignores it" not in read("clients/web/README.md")
    assert "token=" in read("clients/web/my-stt-tts-client.js")
