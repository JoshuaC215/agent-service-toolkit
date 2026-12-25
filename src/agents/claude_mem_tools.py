"""Opt-in Claude-Mem progressive disclosure recall and memory tools for LangGraph agents."""

from __future__ import annotations

import json
import os
import re
from collections.abc import Sequence
from typing import Any, Literal, cast

import httpx
from langchain_core.tools import BaseTool, StructuredTool
from langchain_mcp_adapters.sessions import StdioConnection, StreamableHttpConnection

DEFAULT_CLAUDE_MEM_BASE_URL = "http://127.0.0.1:37777"
CLAUDE_MEM_USER_AGENT = "claude-mem-agent-service-toolkit/0.1.0"
CLAUDE_MEM_STDIO_MCP_COMMAND = ("npx", "-y", "claude-mem@17.18.1", "mcp")
CLAUDE_MEM_REMOTE_MCP_URL = "https://cmem.ai/api/mcp"

# Match innermost <private> blocks so nested or reconstructed tags collapse safely across passes.
_INNER_PRIVATE_BLOCK_RE = re.compile(
    r"<private\b[^>]*>(?:(?!<private\b).)*?</private>",
    re.IGNORECASE | re.DOTALL,
)
_UNCLOSED_PRIVATE_TAG_RE = re.compile(
    r"<private\b[^>]*>.*",
    re.IGNORECASE | re.DOTALL,
)
_OBS_ID_RE = re.compile(r"#(\d+)\b")

_SECRET_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(
            r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----.*?-----END [A-Z0-9 ]*PRIVATE KEY-----",
            re.IGNORECASE | re.DOTALL,
        ),
        "[REDACTED_PRIVATE_KEY]",
    ),
    (
        re.compile(r"\bBearer\s+[A-Za-z0-9._~+/=-]+", re.IGNORECASE),
        "Bearer [REDACTED]",
    ),
    (re.compile(r"\bsk-[A-Za-z0-9_-]{16,}\b"), "[REDACTED_API_KEY]"),
    (re.compile(r"\bgh[pousr]_[A-Za-z0-9_]{16,}\b"), "[REDACTED_TOKEN]"),
    (re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b"), "[REDACTED_TOKEN]"),
    (re.compile(r"\bAIza[0-9A-Za-z_-]{20,}\b"), "[REDACTED_API_KEY]"),
    (re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"), "[REDACTED_AWS_KEY]"),
    (re.compile(r"\bxox[bpas]-[0-9A-Za-z-]{10,}\b"), "[REDACTED_TOKEN]"),
)

_FORBIDDEN_BROWSER_HEADERS = frozenset({"origin", "referer"})


def _is_forbidden_browser_header(name: str) -> bool:
    lowered = name.lower()
    return lowered in _FORBIDDEN_BROWSER_HEADERS or lowered.startswith("sec-fetch-")


def require_project(project: str) -> str:
    """Validate and normalize a non-empty project scope."""
    if not isinstance(project, str) or not project.strip():
        raise ValueError("project must be a non-empty string")
    return project.strip()


def strip_private_tags(text: str) -> str:
    """Iteratively strip nested <private>...</private> blocks and fail-close unclosed tags."""
    current = text
    while True:
        updated = _INNER_PRIVATE_BLOCK_RE.sub("", current)
        if updated == current:
            break
        current = updated
    return _UNCLOSED_PRIVATE_TAG_RE.sub("", current)


def redact_sensitive_text(text: str) -> str:
    """Strip <private> blocks and redact Bearer tokens, API keys, and private keys."""
    sanitized = strip_private_tags(text)
    for pattern, replacement in _SECRET_PATTERNS:
        sanitized = pattern.sub(replacement, sanitized)
    return sanitized


def redact_metadata(value: Any) -> Any:
    """Recursively redact sensitive content across strings, dicts, and sequences."""
    if isinstance(value, str):
        return redact_sensitive_text(value)
    if isinstance(value, dict):
        return {
            (redact_sensitive_text(k) if isinstance(k, str) else k): redact_metadata(v)
            for k, v in value.items()
        }
    if isinstance(value, list):
        return [redact_metadata(item) for item in value]
    if isinstance(value, tuple):
        return [redact_metadata(item) for item in value]
    return value


def extract_observation_ids(text: str) -> list[int]:
    """Extract ordered unique integer observation IDs formatted as #<id>."""
    seen: set[int] = set()
    ids: list[int] = []
    for match in _OBS_ID_RE.findall(text):
        obs_id = int(match)
        if obs_id > 0 and obs_id not in seen:
            seen.add(obs_id)
            ids.append(obs_id)
    return ids


def _matches_project(item: Any, project: str) -> bool:
    if not isinstance(item, dict):
        return False
    if "project" in item:
        return item["project"] == project
    return True


def _filter_items_by_project(items: Any, project: str) -> list[dict[str, Any]]:
    if not isinstance(items, list):
        return []
    return [item for item in items if _matches_project(item, project)]


def _build_headers(
    token: str | None = None, *, include_json_content_type: bool = False
) -> dict[str, str]:
    # Never emit Origin, Referer, or Sec-Fetch-* headers; worker write routes reject foreign Origins.
    headers = {
        "User-Agent": CLAUDE_MEM_USER_AGENT,
        "Accept": "application/json",
    }
    if include_json_content_type:
        headers["Content-Type"] = "application/json"
    if token:
        headers["X-Claude-Mem-Token"] = token
        headers["Authorization"] = f"Bearer {token}"
    return headers


def get_claude_mem_mcp_connection(
    transport: Literal["stdio", "streamable_http"] = "stdio",
    *,
    url: str | None = None,
    headers: dict[str, str] | None = None,
) -> StdioConnection | StreamableHttpConnection:
    """Build a pinned LangChain MCP connection config for local stdio or remote Claude-Mem."""
    if transport == "stdio":
        return StdioConnection(
            transport="stdio",
            command=CLAUDE_MEM_STDIO_MCP_COMMAND[0],
            args=list(CLAUDE_MEM_STDIO_MCP_COMMAND[1:]),
        )
    if transport == "streamable_http":
        merged_headers: dict[str, str] = {"User-Agent": CLAUDE_MEM_USER_AGENT}
        if headers:
            for key, value in headers.items():
                if not _is_forbidden_browser_header(key):
                    merged_headers[key] = value
        return StreamableHttpConnection(
            transport="streamable_http",
            url=url or CLAUDE_MEM_REMOTE_MCP_URL,
            headers=merged_headers,
        )
    raise ValueError(f"Unsupported MCP transport: {transport}")


class ClaudeMemClient:
    """HTTP client for the local Claude-Mem worker API on http://127.0.0.1:37777."""

    def __init__(
        self,
        base_url: str | None = None,
        token: str | None = None,
        timeout: float = 5.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        resolved_url = (
            base_url
            if base_url is not None
            else os.getenv("CLAUDE_MEM_BASE_URL", DEFAULT_CLAUDE_MEM_BASE_URL)
        )
        self.base_url = (resolved_url or DEFAULT_CLAUDE_MEM_BASE_URL).rstrip("/")
        resolved_token = token if token is not None else os.getenv("CLAUDE_MEM_TOKEN")
        self.token = resolved_token.strip() if resolved_token and resolved_token.strip() else None
        self.timeout = timeout
        self._transport = transport

    def _request(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        json_body: dict[str, Any] | None = None,
        include_auth: bool = True,
    ) -> httpx.Response:
        headers = _build_headers(
            self.token if include_auth else None,
            include_json_content_type=json_body is not None,
        )
        with httpx.Client(
            base_url=self.base_url,
            timeout=self.timeout,
            transport=self._transport,
            trust_env=False,
        ) as client:
            return client.request(
                method,
                path,
                params=params,
                json=json_body,
                headers=headers,
            )

    def health(self) -> dict[str, Any]:
        """Probe GET /api/health and degrade gracefully when offline."""
        try:
            response = self._request("GET", "/api/health", include_auth=False)
            response.raise_for_status()
            payload = response.json()
            if isinstance(payload, dict):
                return {"ok": True, "offline": False, **payload}
            return {"ok": True, "offline": False, "status": "ok"}
        except (httpx.HTTPError, ValueError) as exc:
            return {"ok": False, "offline": True, "status": "offline", "error": str(exc)}

    def search(
        self,
        query: str,
        *,
        project: str,
        obs_type: str | None = None,
        limit: int = 10,
    ) -> dict[str, Any]:
        """Step 1 index discovery via GET /api/search?format=json."""
        scoped_project = require_project(project)
        bounded_limit = max(1, min(int(limit), 100))
        params: dict[str, Any] = {
            "query": query.strip(),
            "project": scoped_project,
            "limit": bounded_limit,
            "format": "json",
        }
        if obs_type and obs_type.strip():
            params["type"] = obs_type.strip()

        try:
            response = self._request("GET", "/api/search", params=params)
            response.raise_for_status()
            payload = response.json()
            if not isinstance(payload, dict):
                raise ValueError("Invalid search response payload")
            observations = _filter_items_by_project(payload.get("observations"), scoped_project)
            sessions = _filter_items_by_project(payload.get("sessions"), scoped_project)
            prompts = _filter_items_by_project(payload.get("prompts"), scoped_project)
            return {
                "observations": observations,
                "sessions": sessions,
                "prompts": prompts,
                "totalResults": len(observations) + len(sessions) + len(prompts),
                "query": payload.get("query", query.strip()),
                "project": scoped_project,
                "offline": False,
            }
        except (httpx.HTTPError, ValueError) as exc:
            return {
                "observations": [],
                "sessions": [],
                "prompts": [],
                "totalResults": 0,
                "query": query.strip(),
                "project": scoped_project,
                "offline": True,
                "error": str(exc),
            }

    def semantic_search(
        self,
        query: str,
        *,
        project: str,
        limit: int = 10,
    ) -> dict[str, Any]:
        """Step 1b semantic fallback via POST /api/context/semantic (requires query len >= 3)."""
        scoped_project = require_project(project)
        clean_query = query.strip()
        if len(clean_query) < 3:
            return {
                "context": "",
                "count": 0,
                "ids": [],
                "project": scoped_project,
                "skipped": True,
                "offline": False,
            }

        bounded_limit = max(1, min(int(limit), 100))
        body = {
            "q": clean_query,
            "project": scoped_project,
            "limit": bounded_limit,
            "format": "index",
        }
        try:
            response = self._request("POST", "/api/context/semantic", json_body=body)
            response.raise_for_status()
            payload = response.json()
            if not isinstance(payload, dict):
                raise ValueError("Invalid semantic search response payload")
            context = str(payload.get("context") or "")
            ids = extract_observation_ids(context)
            return {
                "context": context,
                "count": int(payload.get("count") or len(ids)),
                "ids": ids,
                "project": scoped_project,
                "offline": False,
            }
        except (httpx.HTTPError, ValueError, TypeError) as exc:
            return {
                "context": "",
                "count": 0,
                "ids": [],
                "project": scoped_project,
                "offline": True,
                "error": str(exc),
            }

    def timeline(
        self,
        *,
        project: str,
        anchor: int | None = None,
        query: str | None = None,
        depth_before: int = 5,
        depth_after: int = 5,
    ) -> dict[str, Any]:
        """Step 2 chronological context via GET /api/timeline (anchor XOR query)."""
        scoped_project = require_project(project)
        clean_query = query.strip() if isinstance(query, str) else ""
        has_anchor = anchor is not None
        has_query = bool(clean_query)
        if has_anchor == has_query:
            raise ValueError("Provide exactly one of 'anchor' or 'query'")

        params: dict[str, Any] = {
            "project": scoped_project,
            "depth_before": max(0, int(depth_before)),
            "depth_after": max(0, int(depth_after)),
        }
        if anchor is not None:
            if int(anchor) <= 0:
                raise ValueError("anchor must be a positive integer")
            params["anchor"] = int(anchor)
        else:
            params["query"] = clean_query

        try:
            response = self._request("GET", "/api/timeline", params=params)
            response.raise_for_status()
            payload = response.json()
            if not isinstance(payload, dict):
                raise ValueError("Invalid timeline response payload")
            content = payload.get("content")
            text_parts: list[str] = []
            if isinstance(content, list):
                for block in content:
                    if isinstance(block, dict) and isinstance(block.get("text"), str):
                        text_parts.append(block["text"])
            timeline_text = "\n".join(text_parts)
            return {
                "content": content if isinstance(content, list) else [],
                "text": timeline_text,
                "ids": extract_observation_ids(timeline_text),
                "project": scoped_project,
                "offline": False,
            }
        except (httpx.HTTPError, ValueError) as exc:
            return {
                "content": [],
                "text": "",
                "ids": [],
                "project": scoped_project,
                "offline": True,
                "error": str(exc),
            }

    def get_observations(
        self,
        ids: Sequence[int],
        *,
        project: str,
        limit: int | None = None,
    ) -> list[dict[str, Any]]:
        """Step 3 full observations via POST /api/observations/batch with countAccess=false."""
        scoped_project = require_project(project)
        seen: set[int] = set()
        unique_ids: list[int] = []
        for raw_id in ids:
            obs_id = int(raw_id)
            if obs_id > 0 and obs_id not in seen:
                seen.add(obs_id)
                unique_ids.append(obs_id)
        if not unique_ids:
            return []

        bounded_limit = max(1, min(int(limit or len(unique_ids)), 100))
        body = {
            "ids": unique_ids,
            "project": scoped_project,
            "countAccess": False,
            "limit": bounded_limit,
        }
        try:
            response = self._request("POST", "/api/observations/batch", json_body=body)
            response.raise_for_status()
            payload = response.json()
            if isinstance(payload, list):
                return _filter_items_by_project(payload, scoped_project)
            if isinstance(payload, dict):
                return _filter_items_by_project(payload.get("observations"), scoped_project)
            return []
        except (httpx.HTTPError, ValueError):
            return []

    def recall(
        self,
        query: str,
        *,
        project: str,
        obs_type: str | None = None,
        limit: int = 5,
        depth_before: int = 3,
        depth_after: int = 3,
        include_timeline: bool = True,
    ) -> dict[str, Any]:
        """Execute 3-step progressive disclosure recall (search -> semantic -> timeline -> batch)."""
        scoped_project = require_project(project)
        bounded_limit = max(1, min(int(limit), 50))
        search_res = self.search(
            query,
            project=scoped_project,
            obs_type=obs_type,
            limit=bounded_limit,
        )
        offline = bool(search_res.get("offline"))
        step1_observations = cast(list[dict[str, Any]], search_res["observations"])

        candidate_ids: list[int] = []
        seen_ids: set[int] = set()

        def _add_id(raw_id: Any) -> None:
            if isinstance(raw_id, int) and not isinstance(raw_id, bool) and raw_id > 0:
                if raw_id not in seen_ids:
                    seen_ids.add(raw_id)
                    candidate_ids.append(raw_id)

        for obs in step1_observations:
            _add_id(obs.get("id"))

        if not candidate_ids and not offline and len(query.strip()) >= 3:
            semantic_res = self.semantic_search(
                query,
                project=scoped_project,
                limit=bounded_limit,
            )
            offline = offline or bool(semantic_res.get("offline"))
            for obs_id in semantic_res["ids"]:
                _add_id(obs_id)

        timeline_text = ""
        if include_timeline and candidate_ids:
            timeline_res = self.timeline(
                project=scoped_project,
                anchor=candidate_ids[0],
                depth_before=depth_before,
                depth_after=depth_after,
            )
            timeline_text = str(timeline_res.get("text") or "")
            for obs_id in timeline_res.get("ids", []):
                _add_id(obs_id)

        selected_ids = candidate_ids[:bounded_limit]
        batch_observations = (
            self.get_observations(selected_ids, project=scoped_project, limit=bounded_limit)
            if selected_ids
            else []
        )
        observations = (
            batch_observations if batch_observations else step1_observations[:bounded_limit]
        )

        return {
            "project": scoped_project,
            "query": query.strip(),
            "ids": selected_ids,
            "observations": observations,
            "timeline": timeline_text,
            "offline": offline,
        }

    def save_memory(
        self,
        text: str,
        *,
        project: str,
        title: str | None = None,
        metadata: dict[str, Any] | None = None,
        cwd: str | None = None,
    ) -> dict[str, Any]:
        """Opt-in durable save via POST /api/memory/save with nested <private> and secret redaction."""
        scoped_project = require_project(project)
        clean_text = redact_sensitive_text(text).strip()
        if not clean_text:
            raise ValueError("text must not be empty after redaction")

        payload: dict[str, Any] = {
            "text": clean_text,
            "project": scoped_project,
        }
        if title is not None:
            clean_title = redact_sensitive_text(title).strip()
            if clean_title:
                payload["title"] = clean_title
        if metadata is not None:
            payload["metadata"] = redact_metadata(metadata)
        if cwd is not None and cwd.strip():
            payload["cwd"] = cwd.strip()

        try:
            response = self._request("POST", "/api/memory/save", json_body=payload)
            response.raise_for_status()
            data = response.json()
            return {"saved": True, "offline": False, "response": data}
        except (httpx.HTTPError, ValueError) as exc:
            return {"saved": False, "offline": True, "error": str(exc)}


def _format_observations(result: dict[str, Any]) -> str:
    if result.get("offline") and not result.get("observations"):
        return json.dumps(
            {
                "status": "offline",
                "project": result["project"],
                "observations": [],
                "timeline": "",
            }
        )
    return json.dumps(
        {
            "project": result["project"],
            "query": result.get("query", ""),
            "ids": result.get("ids", []),
            "observations": result.get("observations", []),
            "timeline": result.get("timeline", ""),
        }
    )


def get_claude_mem_tools(
    base_url: str | None = None,
    token: str | None = None,
    *,
    include_save: bool = False,
) -> list[BaseTool]:
    """Create LangChain tools for Claude-Mem progressive disclosure recall and opt-in save."""

    def _client() -> ClaudeMemClient:
        return ClaudeMemClient(base_url=base_url, token=token)

    def recall_func(
        query: str,
        project: str,
        limit: int = 5,
        include_timeline: bool = True,
    ) -> str:
        """Recall past project memories via 3-step progressive disclosure (search, timeline, batch)."""
        result = _client().recall(
            query,
            project=project,
            limit=limit,
            include_timeline=include_timeline,
        )
        return _format_observations(result)

    def timeline_func(
        project: str,
        anchor: int | None = None,
        query: str | None = None,
        depth_before: int = 5,
        depth_after: int = 5,
    ) -> str:
        """Fetch chronological Claude-Mem timeline around an observation anchor ID or query."""
        result = _client().timeline(
            project=project,
            anchor=anchor,
            query=query,
            depth_before=depth_before,
            depth_after=depth_after,
        )
        return json.dumps(
            {
                "project": result["project"],
                "ids": result["ids"],
                "text": result["text"],
                "offline": result["offline"],
            }
        )

    def get_observations_func(ids: list[int], project: str) -> str:
        """Fetch full Claude-Mem observation records by integer ID without incrementing access counts."""
        observations = _client().get_observations(ids, project=project)
        return json.dumps({"project": require_project(project), "observations": observations})

    def save_func(
        text: str,
        project: str,
        title: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> str:
        """Explicitly save a durable memory note to Claude-Mem after stripping private tags and secrets."""
        result = _client().save_memory(
            text,
            project=project,
            title=title,
            metadata=metadata,
        )
        return json.dumps(result)

    tools: list[BaseTool] = [
        StructuredTool.from_function(
            func=recall_func,
            name="Claude_Mem_Recall",
            description=(
                "Recall relevant cross-session observations from Claude-Mem for a specific project "
                "using 3-step progressive disclosure (index search, timeline context, batch fetch)."
            ),
        ),
        StructuredTool.from_function(
            func=timeline_func,
            name="Claude_Mem_Timeline",
            description=(
                "Fetch chronological Claude-Mem timeline context around an observation ID (anchor) "
                "or a query string (mutually exclusive) within a specific project."
            ),
        ),
        StructuredTool.from_function(
            func=get_observations_func,
            name="Claude_Mem_Get_Observations",
            description=(
                "Fetch full Claude-Mem observation details for a list of integer IDs within a project."
            ),
        ),
    ]
    if include_save:
        tools.append(
            StructuredTool.from_function(
                func=save_func,
                name="Claude_Mem_Save",
                description=(
                    "Explicitly save a durable observation or decision to Claude-Mem for a project. "
                    "Only invoke when the user asks to remember something."
                ),
            )
        )
    return tools


_ALL_DEFAULT_TOOLS = get_claude_mem_tools(include_save=True)
claude_mem_recall: BaseTool = _ALL_DEFAULT_TOOLS[0]
claude_mem_timeline: BaseTool = _ALL_DEFAULT_TOOLS[1]
claude_mem_get_observations: BaseTool = _ALL_DEFAULT_TOOLS[2]
claude_mem_save: BaseTool = _ALL_DEFAULT_TOOLS[3]
