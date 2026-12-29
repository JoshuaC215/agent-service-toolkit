import json
from typing import Any
from unittest.mock import patch

import pytest
from ag_ui.core.events import Event
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, MessagesState, StateGraph
from langgraph.types import interrupt
from pydantic import TypeAdapter

from core import settings
from schema.models import FakeModelName

FAKE_RESPONSE = "The answer is 42"

event_adapter: TypeAdapter[Event] = TypeAdapter(Event)

# Captures the configurable seen by the agent, for the forwardedProps test
captured_configurable: dict[str, Any] = {}
captured_recursion_limit: list[int | None] = []


async def call_model(state: MessagesState, config: RunnableConfig) -> MessagesState:
    captured_configurable.update(config["configurable"])
    captured_recursion_limit.append(config.get("recursion_limit"))
    model = FakeListChatModel(responses=[FAKE_RESPONSE])
    response = await model.ainvoke(state["messages"])
    return {"messages": [response]}


model_graph = StateGraph(MessagesState)
model_graph.add_node("model", call_model)
model_graph.set_entry_point("model")
model_graph.add_edge("model", END)
model_agent = model_graph.compile(checkpointer=MemorySaver())


async def ask_color(state: MessagesState) -> MessagesState:
    answer = interrupt("What is your favorite color?")
    return {"messages": [AIMessage(content=f"Your favorite color is {answer}")]}


interrupt_graph = StateGraph(MessagesState)
interrupt_graph.add_node("ask", ask_color)
interrupt_graph.set_entry_point("ask")
interrupt_graph.add_edge("ask", END)
interrupt_agent = interrupt_graph.compile(checkpointer=MemorySaver())


@pytest.fixture(autouse=True)
def _reset_captured_configurable():
    """Every test using model_agent writes to this shared dict; reset before each test."""
    captured_configurable.clear()
    captured_recursion_limit.clear()
    yield


@pytest.fixture
def allow_fake_model(monkeypatch):
    """Make FakeModelName.FAKE pass the AVAILABLE_MODELS allowlist check."""
    monkeypatch.setattr(settings, "AVAILABLE_MODELS", {FakeModelName.FAKE})


@pytest.fixture
def mock_agui_agent():
    def agent_lookup(agent_id: str):
        agents = {"model-agent": model_agent, "interrupt-agent": interrupt_agent}
        try:
            return agents[agent_id]
        except KeyError:
            raise KeyError(agent_id)

    with patch("service.agui.get_agent", side_effect=agent_lookup):
        yield


def run_input(thread_id: str = "test-thread", **overrides: Any) -> dict[str, Any]:
    body = {
        "threadId": thread_id,
        "runId": "test-run",
        "messages": [{"id": "msg-1", "role": "user", "content": "Hello"}],
        "tools": [],
        "context": [],
        "state": {},
        "forwardedProps": {},
    }
    body.update(overrides)
    return body


def collect_events(test_client, path: str, body: dict[str, Any]) -> list[dict[str, Any]]:
    """POST to an AG-UI endpoint and parse the SSE response into event dicts."""
    with test_client.stream("POST", path, json=body) as response:
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/event-stream")
        events = []
        for line in response.iter_lines():
            if line.startswith("data: "):
                events.append(json.loads(line[len("data: ") :]))
        return events


def test_agui_stream_lifecycle(mock_agui_agent, test_client) -> None:
    """A basic run emits a protocol-conformant AG-UI event stream."""
    events = collect_events(test_client, "/agui/model-agent/run", run_input())

    # Every event must parse as a valid AG-UI event (protocol conformance).
    for event in events:
        event_adapter.validate_python(event)

    types = [e["type"] for e in events]
    assert types[0] == "RUN_STARTED"
    assert types[-1] == "RUN_FINISHED"

    # Tokens assemble into the model response
    text = "".join(e["delta"] for e in events if e["type"] == "TEXT_MESSAGE_CONTENT")
    assert text == FAKE_RESPONSE

    # The final messages snapshot includes the exchange
    snapshots = [e for e in events if e["type"] == "MESSAGES_SNAPSHOT"]
    assert snapshots
    roles = [(m["role"], m.get("content")) for m in snapshots[-1]["messages"]]
    assert ("user", "Hello") in roles
    assert ("assistant", FAKE_RESPONSE) in roles


def test_agui_no_raw_events(mock_agui_agent, test_client) -> None:
    """RAW passthrough events are filtered out - they expose server-side internals."""
    events = collect_events(test_client, "/agui/model-agent/run", run_input())
    assert all(e["type"] != "RAW" for e in events)


def test_agui_default_agent_route(mock_agui_agent, test_client) -> None:
    """POST /agui/run falls back to the default agent."""
    with patch("service.agui.get_agent", return_value=model_agent) as mock_get_agent:
        events = collect_events(test_client, "/agui/run", run_input())
    from agents import DEFAULT_AGENT

    mock_get_agent.assert_called_once_with(DEFAULT_AGENT)
    assert events[-1]["type"] == "RUN_FINISHED"


def test_agui_unknown_agent(mock_agui_agent, test_client) -> None:
    response = test_client.post("/agui/no-such-agent/run", json=run_input())
    assert response.status_code == 404


def test_agui_configurable_passthrough(mock_agui_agent, allow_fake_model, test_client) -> None:
    """forwardedProps.configurable values reach the agent's configurable."""
    body = run_input(
        thread_id="passthrough-thread",
        forwardedProps={"configurable": {"model": "fake", "user_id": "user-123"}},
    )
    collect_events(test_client, "/agui/model-agent/run", body)
    assert captured_configurable.get("model") == "fake"
    assert captured_configurable.get("user_id") == "user-123"


def test_agui_records_thread_metadata(mock_agui_agent, test_client) -> None:
    """AG-UI runs record user_id/agent_id so their threads are listed by /threads."""
    body = run_input(
        thread_id="metadata-thread",
        forwardedProps={"configurable": {"user_id": "user-123"}},
    )
    collect_events(test_client, "/agui/model-agent/run", body)

    tup = model_agent.checkpointer.get_tuple(
        RunnableConfig(configurable={"thread_id": "metadata-thread"})
    )
    assert tup is not None
    assert tup.metadata["user_id"] == "user-123"
    assert tup.metadata["agent_id"] == "model-agent"


def test_agui_generates_user_id_when_missing(mock_agui_agent, test_client) -> None:
    """Without a client-supplied user_id the run still records one, as /invoke does."""
    collect_events(test_client, "/agui/model-agent/run", run_input(thread_id="anon-thread"))

    tup = model_agent.checkpointer.get_tuple(
        RunnableConfig(configurable={"thread_id": "anon-thread"})
    )
    assert tup is not None
    assert tup.metadata["user_id"]
    assert captured_configurable.get("user_id") == tup.metadata["user_id"]


def test_agui_configurable_reserved_keys(mock_agui_agent, test_client) -> None:
    body = run_input(forwardedProps={"configurable": {"thread_id": "hijack"}})
    response = test_client.post("/agui/model-agent/run", json=body)
    assert response.status_code == 422
    assert "reserved" in response.json()["detail"]


def test_agui_configurable_wrong_type(mock_agui_agent, test_client) -> None:
    for bad in ("not-a-dict", [], "", 0, False):
        body = run_input(forwardedProps={"configurable": bad})
        response = test_client.post("/agui/model-agent/run", json=body)
        assert response.status_code == 422, bad


@pytest.mark.parametrize("bad_props", ["not-a-dict", [1, 2], 123, True])
def test_agui_forwarded_props_wrong_type(mock_agui_agent, test_client, bad_props) -> None:
    response = test_client.post("/agui/model-agent/run", json=run_input(forwardedProps=bad_props))
    assert response.status_code == 422
    assert "forwardedProps must be an object" in response.json()["detail"]


def test_agui_applies_agent_recursion_limit(monkeypatch, mock_agui_agent, test_client) -> None:
    monkeypatch.setattr(settings, "AGENT_RECURSION_LIMIT", 42)
    collect_events(test_client, "/agui/model-agent/run", run_input(thread_id="recursion-limit"))
    assert captured_recursion_limit == [42]


def test_agui_configurable_model_not_available(mock_agui_agent, test_client) -> None:
    """A model outside the operator's AVAILABLE_MODELS allowlist is rejected before the run starts."""
    body = run_input(
        thread_id="model-not-available-thread",
        forwardedProps={"configurable": {"model": "not-a-real-model"}},
    )
    response = test_client.post("/agui/model-agent/run", json=body)
    assert response.status_code == 400
    assert "not available" in response.json()["detail"]


def test_agui_interrupt_and_resume(mock_agui_agent, test_client) -> None:
    """An interrupt surfaces as an on_interrupt CUSTOM event and can be resumed."""
    thread_id = "interrupt-thread"
    events = collect_events(test_client, "/agui/interrupt-agent/run", run_input(thread_id))
    assert events[-1]["type"] == "RUN_FINISHED"
    interrupts = [e for e in events if e["type"] == "CUSTOM" and e["name"] == "on_interrupt"]
    assert len(interrupts) == 1
    assert interrupts[0]["value"] == "What is your favorite color?"

    # Resume the run with an answer
    resume_body = run_input(thread_id, messages=[], forwardedProps={"command": {"resume": "blue"}})
    events = collect_events(test_client, "/agui/interrupt-agent/run", resume_body)
    assert events[-1]["type"] == "RUN_FINISHED"
    snapshots = [e for e in events if e["type"] == "MESSAGES_SNAPSHOT"]
    contents = [m.get("content") for m in snapshots[-1]["messages"]]
    assert "Your favorite color is blue" in contents


def test_agui_auth(mock_settings, mock_agui_agent, test_client) -> None:
    """The AG-UI endpoints enforce the same bearer auth as the rest of the service."""
    from pydantic import SecretStr

    mock_settings.AUTH_SECRET = SecretStr("test-secret")
    response = test_client.post("/agui/model-agent/run", json=run_input())
    assert response.status_code == 401

    response = test_client.post(
        "/agui/model-agent/run",
        json=run_input(),
        headers={"Authorization": "Bearer wrong-secret"},
    )
    assert response.status_code == 401

    response = test_client.post(
        "/agui/model-agent/run",
        json=run_input(),
        headers={"Authorization": "Bearer test-secret"},
    )
    assert response.status_code == 200
