"""Tests for opt-in Claude-Mem tools, HTTP client invariants, and MCP helpers."""

from __future__ import annotations

import json
import socket
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, urlparse

import pytest
from langchain_core.messages import AIMessage, ToolMessage
from langgraph.graph import END, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode

from agents.claude_mem_tools import (
    CLAUDE_MEM_REMOTE_MCP_URL,
    CLAUDE_MEM_STDIO_MCP_COMMAND,
    CLAUDE_MEM_USER_AGENT,
    ClaudeMemClient,
    get_claude_mem_mcp_connection,
    get_claude_mem_tools,
    redact_metadata,
    redact_sensitive_text,
    strip_private_tags,
)
from agents.tools import (
    claude_mem_get_observations,
    claude_mem_recall,
    claude_mem_save,
    claude_mem_timeline,
)


class _RecordedRequest:
    def __init__(
        self,
        method: str,
        path: str,
        query: dict[str, list[str]],
        headers: dict[str, str],
        body: Any,
    ) -> None:
        self.method = method
        self.path = path
        self.query = query
        self.headers = headers
        self.body = body


class _LoopbackWorkerState:
    def __init__(self) -> None:
        self.requests: list[_RecordedRequest] = []
        self.search_observations: list[dict[str, Any]] = []
        self.semantic_context: str = ""
        self.timeline_text: str = ""
        self.batch_observations: list[dict[str, Any]] = []
        self.batch_as_list: bool = False
        self.force_status: int | None = None


@contextmanager
def _loopback_worker() -> Iterator[tuple[str, _LoopbackWorkerState]]:
    state = _LoopbackWorkerState()

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def _handle(self, method: str) -> None:
            parsed = urlparse(self.path)
            length = int(self.headers.get("Content-Length", "0") or 0)
            raw_body = self.rfile.read(length) if length > 0 else b""
            parsed_body = json.loads(raw_body.decode("utf-8")) if raw_body else None
            header_map = {k.lower(): v for k, v in self.headers.items()}
            state.requests.append(
                _RecordedRequest(
                    method=method,
                    path=parsed.path,
                    query=parse_qs(parsed.query),
                    headers=header_map,
                    body=parsed_body,
                )
            )

            if state.force_status is not None:
                self._send_json(state.force_status, {"error": "forced"})
                return

            if method == "GET" and parsed.path == "/api/health":
                self._send_json(200, {"status": "ok"})
            elif method == "GET" and parsed.path == "/api/search":
                self._send_json(
                    200,
                    {
                        "observations": state.search_observations,
                        "sessions": [{"id": 1, "project": "alpha"}, {"id": 2, "project": "beta"}],
                        "prompts": [{"id": 10, "project": "alpha"}],
                        "totalResults": len(state.search_observations),
                        "query": parse_qs(parsed.query).get("query", [""])[0],
                    },
                )
            elif method == "POST" and parsed.path == "/api/context/semantic":
                self._send_json(200, {"context": state.semantic_context, "count": 1})
            elif method == "GET" and parsed.path == "/api/timeline":
                self._send_json(
                    200,
                    {"content": [{"type": "text", "text": state.timeline_text}]},
                )
            elif method == "POST" and parsed.path == "/api/observations/batch":
                if state.batch_as_list:
                    self._send_json(200, state.batch_observations)
                else:
                    self._send_json(200, {"observations": state.batch_observations})
            elif method == "POST" and parsed.path == "/api/memory/save":
                self._send_json(200, {"id": 99, "saved": True})
            else:
                self._send_json(404, {"error": f"unexpected route {method} {parsed.path}"})

        def _send_json(self, status_code: int, payload: Any) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(status_code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            self._handle("GET")

        def do_POST(self) -> None:
            self._handle("POST")

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        host, port = server.server_address
        yield f"http://{host}:{port}", state
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def _assert_security_headers(requests: list[_RecordedRequest], expected_token: str | None) -> None:
    for req in requests:
        assert req.headers.get("user-agent") == CLAUDE_MEM_USER_AGENT
        assert "origin" not in req.headers
        assert "referer" not in req.headers
        assert not any(h.startswith("sec-fetch-") for h in req.headers)
        if req.path != "/api/health":
            if expected_token:
                assert req.headers.get("x-claude-mem-token") == expected_token
                assert req.headers.get("authorization") == f"Bearer {expected_token}"
            else:
                assert "x-claude-mem-token" not in req.headers
                assert "authorization" not in req.headers


def test_progressive_disclosure_recall_and_headers() -> None:
    with _loopback_worker() as (base_url, state):
        state.search_observations = [
            {"id": 11, "project": "alpha", "title": "Auth decision"},
            {"id": 99, "project": "beta", "title": "Cross-project leak"},
        ]
        state.timeline_text = "Surrounding notes: #11 and #12"
        state.batch_observations = [
            {"id": 11, "project": "alpha", "text": "Use JWT rotation"},
            {"id": 12, "project": "alpha", "text": "Refresh token TTL 7d"},
            {"id": 99, "project": "beta", "text": "Secret from beta"},
        ]

        client = ClaudeMemClient(base_url=base_url, token="tok-secret")
        health = client.health()
        assert health["ok"] is True

        result = client.recall("auth decision", project="alpha", limit=5)

        assert result["offline"] is False
        assert result["ids"] == [11, 12]
        assert [obs["id"] for obs in result["observations"]] == [11, 12]
        assert all(obs["project"] == "alpha" for obs in result["observations"])

        routes = [(req.method, req.path) for req in state.requests]
        assert routes == [
            ("GET", "/api/health"),
            ("GET", "/api/search"),
            ("GET", "/api/timeline"),
            ("POST", "/api/observations/batch"),
        ]
        search_req, timeline_req, batch_req = (
            state.requests[1],
            state.requests[2],
            state.requests[3],
        )
        assert search_req.query["format"] == ["json"]
        assert search_req.query["project"] == ["alpha"]
        assert "anchor" in timeline_req.query and "query" not in timeline_req.query
        assert batch_req.body["countAccess"] is False
        assert batch_req.body["ids"] == [11, 12]
        _assert_security_headers(state.requests, "tok-secret")


def test_semantic_fallback_threshold_and_list_batch_shape() -> None:
    with _loopback_worker() as (base_url, state):
        state.search_observations = []
        state.semantic_context = "## Relevant Past Work\n- #41 Cache design\n- #42 Retry policy"
        state.timeline_text = "No extra anchors"
        state.batch_observations = [
            {"id": 41, "project": "alpha", "text": "Cache TTL 60s"},
            {"id": 42, "project": "alpha", "text": "Jittered backoff"},
        ]
        state.batch_as_list = True

        client = ClaudeMemClient(base_url=base_url)

        short_res = client.recall("go", project="alpha")
        assert short_res["observations"] == []
        assert ("POST", "/api/context/semantic") not in [(r.method, r.path) for r in state.requests]

        state.requests.clear()
        semantic_res = client.recall("cache retry", project="alpha", limit=5)
        assert [obs["id"] for obs in semantic_res["observations"]] == [41, 42]

        routes = [(req.method, req.path) for req in state.requests]
        assert routes == [
            ("GET", "/api/search"),
            ("POST", "/api/context/semantic"),
            ("GET", "/api/timeline"),
            ("POST", "/api/observations/batch"),
        ]
        sem_req = state.requests[1]
        assert sem_req.body == {
            "q": "cache retry",
            "project": "alpha",
            "limit": 5,
            "format": "index",
        }
        assert state.requests[3].body["countAccess"] is False
        _assert_security_headers(state.requests, None)


def test_timeline_anchor_query_mutual_exclusivity_and_project_fail_closed() -> None:
    with _loopback_worker() as (base_url, state):
        client = ClaudeMemClient(base_url=base_url)

        with pytest.raises(ValueError, match="exactly one"):
            client.timeline(project="alpha", anchor=10, query="overlap")
        with pytest.raises(ValueError, match="exactly one"):
            client.timeline(project="alpha")

        for bad_project in ("", "   ", "\t\n"):
            with pytest.raises(ValueError, match="project"):
                client.search("query", project=bad_project)
            with pytest.raises(ValueError, match="project"):
                client.semantic_search("query", project=bad_project)
            with pytest.raises(ValueError, match="project"):
                client.timeline(project=bad_project, anchor=1)
            with pytest.raises(ValueError, match="project"):
                client.get_observations([1], project=bad_project)
            with pytest.raises(ValueError, match="project"):
                client.recall("query", project=bad_project)
            with pytest.raises(ValueError, match="project"):
                client.save_memory("note", project=bad_project)

        assert state.requests == []

        state.timeline_text = "Anchor #7 -> Next #8"
        tl = client.timeline(project="alpha", query="anchor search")
        assert tl["ids"] == [7, 8]
        assert state.requests[0].query["query"] == ["anchor search"]
        assert "anchor" not in state.requests[0].query


def test_nested_private_and_case_insensitive_bearer_redaction_on_save() -> None:
    nested = "Keep <private>outer <private>inner secret</private> outer</private> text"
    assert strip_private_tags(nested) == "Keep  text"

    reconstructed = "Visible <pri<private>x</private>vate>hidden</private> end"
    assert strip_private_tags(reconstructed) == "Visible  end"

    split_bearer = "Header Bea<private>x</private>rer my.jwt.token-123"
    assert redact_sensitive_text(split_bearer) == "Header Bearer [REDACTED]"

    mixed = (
        "bearer lower_tok_123 | BEARER UPPER_TOK_456 | "
        "sk-ant-api03-secret1234567890 | ghp_abcdefghijklmnopqrst | "
        "AIzaSyDummyKey1234567890123 | AKIAIOSFODNN7EXAMPLE | xoxb-1234567890-abcdef"
    )
    redacted = redact_sensitive_text(mixed)
    for leaked in (
        "lower_tok_123",
        "UPPER_TOK_456",
        "sk-ant-api03-secret1234567890",
        "ghp_abcdefghijklmnopqrst",
        "AIzaSyDummyKey1234567890123",
        "AKIAIOSFODNN7EXAMPLE",
        "xoxb-1234567890-abcdef",
    ):
        assert leaked not in redacted

    meta = redact_metadata(
        {
            "auth": "bearer abc.def.ghi",
            "nested": ["<private>secret</private>ok", {"key": "sk-proj-secret1234567890"}],
        }
    )
    assert meta == {
        "auth": "Bearer [REDACTED]",
        "nested": ["ok", {"key": "[REDACTED_API_KEY]"}],
    }

    with _loopback_worker() as (base_url, state):
        client = ClaudeMemClient(base_url=base_url)

        with pytest.raises(ValueError, match="empty"):
            client.save_memory("<private>only secret</private>", project="alpha")
        assert state.requests == []

        res = client.save_memory(
            "Decision: rotated key <private>val <private>nested</private></private> bearer tok123",
            project="alpha",
            title="Key note <private>hidden</private> sk-proj-secret1234567890",
            metadata={"headers": {"Authorization": "BEARER secret_jwt_token"}},
            cwd="/workspace/app",
        )
        assert res["saved"] is True
        save_req = state.requests[0]
        assert save_req.method == "POST"
        assert save_req.path == "/api/memory/save"
        body_str = json.dumps(save_req.body)
        assert "<private>" not in body_str.lower()
        assert "nested" not in body_str
        assert "tok123" not in body_str
        assert "sk-proj-secret1234567890" not in body_str
        assert "secret_jwt_token" not in body_str
        assert "Bearer [REDACTED]" in save_req.body["text"]
        assert "[REDACTED_API_KEY]" in save_req.body["title"]
        assert save_req.body["metadata"]["headers"]["Authorization"] == "Bearer [REDACTED]"


def test_unclosed_private_tag_fail_closed_across_text_title_and_metadata() -> None:
    assert strip_private_tags("Body keep <private>dangling_secret") == "Body keep "
    assert strip_private_tags("Keep <PRIVATE attr='1'>line1\nline2") == "Keep "
    assert strip_private_tags("<pri<private>x</private>vate>dangling") == ""

    with _loopback_worker() as (base_url, state):
        client = ClaudeMemClient(base_url=base_url)

        for all_private in ("<private>dangling", "  <PRIVATE>dangling\nsecret"):
            with pytest.raises(ValueError, match="empty"):
                client.save_memory(all_private, project="alpha")
        assert state.requests == []

        res = client.save_memory(
            "Body keep <private>dangling_secret",
            project="alpha",
            title="Title keep <private>dangling_secret",
            metadata={
                "top": "keep <private>dangling_secret",
                "nested": {
                    "list": [
                        "keep <private>dangling_secret",
                        {"deep": "keep <private>dangling_secret"},
                    ]
                },
                "key keep <private>dangling_secret": "val",
            },
        )
        assert res["saved"] is True
        assert len(state.requests) == 1
        sent = state.requests[0].body
        assert sent["text"] == "Body keep"
        assert sent["title"] == "Title keep"
        assert sent["metadata"] == {
            "top": "keep ",
            "nested": {
                "list": [
                    "keep ",
                    {"deep": "keep "},
                ]
            },
            "key keep ": "val",
        }
        assert "dangling" not in json.dumps(sent)
        assert "<private" not in json.dumps(sent).lower()


def test_offline_graceful_degradation() -> None:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        unused_port = sock.getsockname()[1]

    offline_client = ClaudeMemClient(base_url=f"http://127.0.0.1:{unused_port}", timeout=0.5)
    assert offline_client.health()["ok"] is False
    assert offline_client.recall("anything", project="alpha")["offline"] is True
    assert offline_client.get_observations([1, 2], project="alpha") == []
    assert offline_client.save_memory("durable note", project="alpha")["saved"] is False

    with _loopback_worker() as (base_url, state):
        state.force_status = 503
        failing_client = ClaudeMemClient(base_url=base_url)
        assert failing_client.health()["ok"] is False
        assert failing_client.search("test", project="alpha")["offline"] is True
        assert failing_client.save_memory("note", project="alpha")["saved"] is False


def test_langchain_tools_toolnode_and_mcp_connections(monkeypatch: pytest.MonkeyPatch) -> None:
    default_tools = get_claude_mem_tools()
    assert [t.name for t in default_tools] == [
        "Claude_Mem_Recall",
        "Claude_Mem_Timeline",
        "Claude_Mem_Get_Observations",
    ]
    all_tools = get_claude_mem_tools(include_save=True)
    assert [t.name for t in all_tools] == [
        "Claude_Mem_Recall",
        "Claude_Mem_Timeline",
        "Claude_Mem_Get_Observations",
        "Claude_Mem_Save",
    ]

    stdio_conn = get_claude_mem_mcp_connection("stdio")
    assert stdio_conn["transport"] == "stdio"
    assert stdio_conn["command"] == CLAUDE_MEM_STDIO_MCP_COMMAND[0]
    assert stdio_conn["args"] == list(CLAUDE_MEM_STDIO_MCP_COMMAND[1:])

    http_conn = get_claude_mem_mcp_connection(
        "streamable_http",
        headers={
            "Origin": "https://evil.example",
            "Referer": "https://evil.example/page",
            "Sec-Fetch-Mode": "cors",
            "X-Test": "allowed",
        },
    )
    assert http_conn["transport"] == "streamable_http"
    assert http_conn["url"] == CLAUDE_MEM_REMOTE_MCP_URL
    conn_headers = http_conn.get("headers") or {}
    assert conn_headers["User-Agent"] == CLAUDE_MEM_USER_AGENT
    assert conn_headers["X-Test"] == "allowed"
    assert "Origin" not in conn_headers
    assert "Referer" not in conn_headers
    assert "Sec-Fetch-Mode" not in conn_headers

    with _loopback_worker() as (base_url, state):
        state.search_observations = [{"id": 5, "project": "alpha", "title": "Loopback hit"}]
        state.timeline_text = "Context #5"
        state.batch_observations = [
            {"id": 5, "project": "alpha", "text": "Verified ToolNode recall"}
        ]

        monkeypatch.setenv("CLAUDE_MEM_BASE_URL", base_url)
        direct_payload = json.loads(
            claude_mem_recall.invoke({"query": "loopback", "project": "alpha", "limit": 3})
        )
        assert direct_payload["project"] == "alpha"
        assert direct_payload["observations"][0]["text"] == "Verified ToolNode recall"

        with pytest.raises(ValueError, match="project"):
            claude_mem_recall.invoke({"query": "loopback", "project": "   "})

        graph_builder = StateGraph(MessagesState)
        graph_builder.add_node(
            "tools",
            ToolNode(
                [
                    claude_mem_recall,
                    claude_mem_timeline,
                    claude_mem_get_observations,
                    claude_mem_save,
                ]
            ),
        )
        graph_builder.set_entry_point("tools")
        graph_builder.add_edge("tools", END)
        graph = graph_builder.compile()

        msg = AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "Claude_Mem_Recall",
                    "args": {"query": "loopback", "project": "alpha", "limit": 3},
                    "id": "call_recall_1",
                }
            ],
        )
        output = graph.invoke({"messages": [msg]})
        last_msg = output["messages"][-1]
        assert isinstance(last_msg, ToolMessage)
        tool_payload = json.loads(str(last_msg.content))
        assert tool_payload["project"] == "alpha"
        assert tool_payload["observations"][0]["text"] == "Verified ToolNode recall"
        _assert_security_headers(state.requests, None)
