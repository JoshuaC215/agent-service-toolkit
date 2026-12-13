import asyncio
import json

import httpx
import pytest
from langchain_core.messages import AIMessage, AIMessageChunk
from pydantic_core import ValidationError

from schema import StreamInput
from service import app
from service.service import SSE_KEEPALIVE_COMMENT, _create_ai_message, message_generator, settings


@pytest.mark.parametrize(
    "parts, expected",
    [
        # 1) Basic content + tool_calls
        (
            {"content": "Hello", "tool_calls": []},
            {"content": "Hello", "tool_calls": []},
        ),
        # 2) Unknown keys are ignored
        (
            {"content": "Test", "foobar": 123, "tool_calls": []},
            {"content": "Test", "tool_calls": []},
        ),
        # 3) Extra valid AIMessage params (id, type) pass through
        (
            {
                "content": "Hey",
                "id": "abc-123",
                "type": "ai",
                "tool_calls": [],
            },
            {"content": "Hey", "id": "abc-123", "type": "ai", "tool_calls": []},
        ),
    ],
)
def test_create_ai_message_filters_and_passes_through(parts, expected):
    """
    _create_ai_message should:
      - Drop unknown keys ("foobar")
      - Preserve keys that match AIMessage signature
      - Use the final value for duplicate keys in the parts dict
    """
    msg: AIMessage = _create_ai_message(parts)
    for key, val in expected.items():
        assert getattr(msg, key) == val


def test_create_ai_message_missing_required_content_raises():
    """
    AIMessage requires 'content'; if missing, _create_ai_message should
    raise a pydantic ValidationError from the constructor.

    LANGCHAIN V1 MIGRATION NOTE:
    - Previously raised TypeError for missing required arguments
    - In langchain v1 with Pydantic v2, validation errors are now pydantic_core.ValidationError
    - This is more explicit about what failed (validation) vs generic TypeError
    """
    with pytest.raises(ValidationError):
        _create_ai_message({"tool_calls": []})


def test_create_ai_message_empty_dict_raises():
    """
    Completely empty parts should also fail to construct an AIMessage,
    raising a pydantic ValidationError.

    LANGCHAIN V1 MIGRATION NOTE:
    - Exception type changed from TypeError to pydantic_core.ValidationError
    - Reflects the shift to Pydantic v2 for model validation in langchain_core
    """
    with pytest.raises(ValidationError):
        _create_ai_message({})


@pytest.mark.asyncio
async def test_message_generator_emits_keepalive_during_idle(mock_agent, monkeypatch):
    monkeypatch.setattr(settings, "SSE_KEEPALIVE_INTERVAL", 0.03)

    async def slow_astream(**kwargs):
        yield ("messages", (AIMessageChunk(content="Hello"), {"tags": []}))
        await asyncio.sleep(0.11)
        yield ("messages", (AIMessageChunk(content=" world"), {"tags": []}))
        yield ("updates", {"chat_model": {"messages": [AIMessage(content="Hello world")]}})

    mock_agent.astream = slow_astream

    chunks = [
        chunk async for chunk in message_generator(StreamInput(message="hi", stream_tokens=True))
    ]

    keepalives = [c for c in chunks if c == SSE_KEEPALIVE_COMMENT]
    assert len(keepalives) >= 2

    data_chunks = [c for c in chunks if c != SSE_KEEPALIVE_COMMENT]
    assert data_chunks[-1] == "data: [DONE]\n\n"
    assert chunks[-1] == "data: [DONE]\n\n"

    payloads = [json.loads(c.removeprefix("data: ")) for c in data_chunks[:-1]]
    assert payloads[0] == {"type": "token", "content": "Hello"}
    assert payloads[1] == {"type": "token", "content": " world"}
    assert payloads[2]["type"] == "message"
    assert payloads[2]["content"]["content"] == "Hello world"

    first_token_idx = chunks.index(data_chunks[0])
    second_token_idx = chunks.index(data_chunks[1])
    assert SSE_KEEPALIVE_COMMENT in chunks[first_token_idx + 1 : second_token_idx]


@pytest.mark.asyncio
async def test_stream_endpoint_emits_keepalive_over_http(mock_agent, monkeypatch):
    monkeypatch.setattr(settings, "SSE_KEEPALIVE_INTERVAL", 0.03)

    async def slow_astream(**kwargs):
        await asyncio.sleep(0.08)
        yield ("updates", {"chat_model": {"messages": [AIMessage(content="Done")]}})

    mock_agent.astream = slow_astream

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        async with client.stream(
            "POST", "/stream", json={"message": "hi", "stream_tokens": False}
        ) as response:
            assert response.status_code == 200
            lines = [line async for line in response.aiter_lines() if line]

    assert ": ping" in lines
    data_lines = [line for line in lines if line.startswith("data: ")]
    assert data_lines[-1] == "data: [DONE]"
    payload = json.loads(data_lines[0].removeprefix("data: "))
    assert payload["type"] == "message"
    assert payload["content"]["content"] == "Done"


@pytest.mark.asyncio
@pytest.mark.parametrize("interval", [0, 0.0, -1.0])
async def test_message_generator_keepalive_disabled(mock_agent, monkeypatch, interval):
    monkeypatch.setattr(settings, "SSE_KEEPALIVE_INTERVAL", interval)

    async def slow_astream(**kwargs):
        await asyncio.sleep(0.05)
        yield ("updates", {"chat_model": {"messages": [AIMessage(content="Result")]}})

    mock_agent.astream = slow_astream

    chunks = [
        chunk async for chunk in message_generator(StreamInput(message="hi", stream_tokens=False))
    ]

    assert SSE_KEEPALIVE_COMMENT not in chunks
    assert len(chunks) == 2
    assert json.loads(chunks[0].removeprefix("data: "))["content"]["content"] == "Result"
    assert chunks[1] == "data: [DONE]\n\n"


@pytest.mark.asyncio
async def test_message_generator_keepalive_no_task_leak_on_close(mock_agent, monkeypatch):
    monkeypatch.setattr(settings, "SSE_KEEPALIVE_INTERVAL", 0.02)
    started = asyncio.Event()
    closed = False

    async def hanging_astream(**kwargs):
        nonlocal closed
        try:
            started.set()
            await asyncio.sleep(10)
            yield ("updates", {"chat_model": {"messages": [AIMessage(content="Never")]}})
        finally:
            closed = True

    mock_agent.astream = hanging_astream
    baseline_tasks = set(asyncio.all_tasks())

    gen = message_generator(StreamInput(message="hi"))
    try:
        chunk = await anext(gen)
        assert chunk == SSE_KEEPALIVE_COMMENT
        assert started.is_set()
    finally:
        await gen.aclose()

    assert closed is True
    assert set(asyncio.all_tasks()) == baseline_tasks


@pytest.mark.asyncio
async def test_message_generator_keepalive_no_task_leak_on_cancel(mock_agent, monkeypatch):
    monkeypatch.setattr(settings, "SSE_KEEPALIVE_INTERVAL", 0.02)
    got_ping = asyncio.Event()
    closed = False

    async def hanging_astream(**kwargs):
        nonlocal closed
        try:
            await asyncio.sleep(10)
            yield ("updates", {"chat_model": {"messages": [AIMessage(content="Never")]}})
        finally:
            closed = True

    mock_agent.astream = hanging_astream
    baseline_tasks = set(asyncio.all_tasks())

    async def consume():
        async for chunk in message_generator(StreamInput(message="hi")):
            if chunk == SSE_KEEPALIVE_COMMENT:
                got_ping.set()

    consumer = asyncio.create_task(consume())
    await asyncio.wait_for(got_ping.wait(), timeout=2.0)
    consumer.cancel()
    with pytest.raises(asyncio.CancelledError):
        await consumer

    assert closed is True
    assert set(asyncio.all_tasks()) == baseline_tasks


@pytest.mark.asyncio
async def test_message_generator_keepalive_preserves_error_handling(mock_agent, monkeypatch):
    monkeypatch.setattr(settings, "SSE_KEEPALIVE_INTERVAL", 0.02)

    async def failing_astream(**kwargs):
        await asyncio.sleep(0.06)
        raise RuntimeError("boom")
        yield  # pragma: no cover

    mock_agent.astream = failing_astream

    chunks = [chunk async for chunk in message_generator(StreamInput(message="hi"))]

    assert SSE_KEEPALIVE_COMMENT in chunks
    data_chunks = [c for c in chunks if c != SSE_KEEPALIVE_COMMENT]
    assert len(data_chunks) == 2
    assert json.loads(data_chunks[0].removeprefix("data: ")) == {
        "type": "error",
        "content": "Internal server error",
    }
    assert data_chunks[1] == "data: [DONE]\n\n"
