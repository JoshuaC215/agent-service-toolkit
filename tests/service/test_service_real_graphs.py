"""Integration tests for /invoke and /stream against real compiled graphs.

The unit tests in test_service.py drive an AsyncMock agent, so every tuple shape and
event ordering they assert is hand-built rather than produced by LangGraph. These run the
same endpoints against real graphs on a real checkpointer, so a change in how LangGraph
reports interrupts, orders stream events, or surfaces pending tasks shows up here.
"""

import json
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from typing import Any
from unittest.mock import patch

import httpx
import pytest
import pytest_asyncio
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableLambda
from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.graph import END, MessagesState, StateGraph
from langgraph.store.memory import InMemoryStore
from langgraph.types import StreamWriter, interrupt

import agents.interrupt_agent as interrupt_agent
import agents.rag_assistant as rag_assistant
import agents.research_assistant as research_assistant
from agents.utils import CustomData
from core import settings
from service import app


async def greet(state: MessagesState) -> MessagesState:
    return {"messages": [AIMessage(content="let me check")]}


async def ask_color(state: MessagesState) -> MessagesState:
    answer = interrupt("What is your favorite color?")
    return {"messages": [AIMessage(content=f"Your favorite color is {answer}")]}


def build_interrupt_agent(checkpointer):
    """Emits a message before interrupting, so the interrupt arrives mid-stream."""
    graph = StateGraph(MessagesState)
    graph.add_node("greet", greet)
    graph.add_node("ask", ask_color)
    graph.set_entry_point("greet")
    graph.add_edge("greet", "ask")
    graph.add_edge("ask", END)
    return graph.compile(checkpointer=checkpointer)


async def count_messages(state: MessagesState) -> MessagesState:
    return {"messages": [AIMessage(content=f"heard {len(state['messages'])} messages")]}


def build_counting_agent(checkpointer):
    graph = StateGraph(MessagesState)
    graph.add_node("count", count_messages)
    graph.set_entry_point("count")
    graph.add_edge("count", END)
    return graph.compile(checkpointer=checkpointer)


async def working(state: MessagesState) -> MessagesState:
    return {"messages": [AIMessage(content="working on it")]}


async def finished(state: MessagesState) -> MessagesState:
    return {"messages": [AIMessage(content="all done")]}


def build_two_step_agent(checkpointer):
    graph = StateGraph(MessagesState)
    graph.add_node("working", working)
    graph.add_node("finished", finished)
    graph.set_entry_point("working")
    graph.add_edge("working", "finished")
    graph.add_edge("finished", END)
    return graph.compile(checkpointer=checkpointer)


async def report_progress(state: MessagesState, writer: StreamWriter) -> MessagesState:
    CustomData(data={"status": "running"}).dispatch(writer)
    return {"messages": [AIMessage(content="all done")]}


def build_custom_data_agent(checkpointer):
    """The bg-task-agent shape: a node writing custom data alongside its messages."""
    graph = StateGraph(MessagesState)
    graph.add_node("report", report_progress)
    graph.set_entry_point("report")
    graph.add_edge("report", END)
    return graph.compile(checkpointer=checkpointer)


@pytest_asyncio.fixture(params=["memory", "sqlite"])
async def checkpointer(request, tmp_path):
    """Pending interrupts and accumulated messages both round-trip through the
    checkpointer, so the tests that depend on them run against a real DB as well."""
    if request.param == "memory":
        yield MemorySaver()
    else:
        async with AsyncSqliteSaver.from_conn_string(str(tmp_path / "checkpoints.db")) as saver:
            yield saver


@asynccontextmanager
async def client_for(agents: dict[str, Any]) -> AsyncGenerator[httpx.AsyncClient, None]:
    transport = httpx.ASGITransport(app=app)
    with patch("service.service.get_agent", side_effect=lambda agent_id: agents[agent_id]):
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            yield client


async def stream_events(client: httpx.AsyncClient, path: str, body: dict) -> list[dict[str, Any]]:
    events = []
    async with client.stream("POST", path, json=body) as response:
        assert response.status_code == 200
        async for line in response.aiter_lines():
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            events.append(json.loads(line.removeprefix("data: ")))
    return events


def streamed_messages(events: list[dict[str, Any]]) -> list[tuple[str, Any]]:
    return [
        (e["content"]["type"], e["content"]["content"]) for e in events if e["type"] == "message"
    ]


async def history_of(client: httpx.AsyncClient, path: str, thread_id: str) -> list[tuple[str, str]]:
    response = await client.post(path, json={"thread_id": thread_id})
    assert response.status_code == 200
    return [(m["type"], m["content"]) for m in response.json()["messages"]]


def test_interrupt_agent_preserves_prior_answers_in_old_checkpoints():
    messages = [
        HumanMessage(content="My birthday is in March"),
        AIMessage(content=""),
        AIMessage(content="What day?"),
        HumanMessage(content="The fifth"),
        AIMessage(content="The zodiac has ancient origins."),
    ]
    conversation = interrupt_agent._conversation({"messages": messages})
    assert [m.content for m in conversation] == [
        "My birthday is in March",
        "What day?",
        "The fifth",
    ]
    assert len(messages) == 5


@pytest.mark.asyncio
@pytest.mark.parametrize("background", ["", "The zodiac has ancient origins."])
async def test_interrupt_agent_keeps_background_out_of_model_input(checkpointer, background):
    question = "I was born on 5 March 1990. What is my star sign?"
    calls = []
    replies = iter(
        [
            AIMessage(content=background),
            interrupt_agent.BirthdateExtraction(birthdate="1990-03-05", reasoning="Given"),
            AIMessage(content="Pisces"),
        ]
    )

    def respond(messages):
        calls.append(messages)
        return next(replies)

    class Model(RunnableLambda):
        def with_structured_output(self, schema):
            return self

    graph = interrupt_agent.agent.compile(checkpointer=checkpointer, store=InMemoryStore())
    with patch.object(interrupt_agent, "get_model", return_value=Model(respond)):
        async with client_for({"interrupt-agent": graph}) as client:
            response = await client.post(
                "/interrupt-agent/invoke", json={"message": question, "thread_id": "t"}
            )
            assert response.status_code == 200
            assert response.json()["content"] == "Pisces"
            if background:
                assert ("ai", background) in await history_of(
                    client, "/interrupt-agent/history", "t"
                )

    assert len(calls) == 3
    for messages in calls:
        assert len(messages) == 2
        assert isinstance(messages[-1], HumanMessage)
        assert messages[-1].content == question
    assert question in calls[-1][0].content


@pytest.mark.asyncio
async def test_invoke_resumes_an_interrupted_thread(checkpointer) -> None:
    """The second call must resume the pending interrupt, not start a fresh turn."""
    agents = {"interrupt-graph": build_interrupt_agent(checkpointer)}
    async with client_for(agents) as client:
        first = await client.post(
            "/interrupt-graph/invoke", json={"message": "hi", "thread_id": "t"}
        )
        assert first.status_code == 200
        assert (first.json()["type"], first.json()["content"]) == (
            "ai",
            "What is your favorite color?",
        )

        second = await client.post(
            "/interrupt-graph/invoke", json={"message": "blue", "thread_id": "t"}
        )
        assert second.status_code == 200
        assert (second.json()["type"], second.json()["content"]) == (
            "ai",
            "Your favorite color is blue",
        )

        assert await history_of(client, "/interrupt-graph/history", "t") == [
            ("human", "hi"),
            ("ai", "let me check"),
            ("ai", "Your favorite color is blue"),
        ]


@pytest.mark.asyncio
async def test_stream_resumes_an_interrupted_thread(checkpointer) -> None:
    agents = {"interrupt-graph": build_interrupt_agent(checkpointer)}
    async with client_for(agents) as client:
        first = await stream_events(
            client, "/interrupt-graph/stream", {"message": "hi", "thread_id": "t"}
        )
        assert streamed_messages(first) == [
            ("ai", "let me check"),
            ("ai", "What is your favorite color?"),
        ]

        second = await stream_events(
            client, "/interrupt-graph/stream", {"message": "blue", "thread_id": "t"}
        )
        assert streamed_messages(second) == [("ai", "Your favorite color is blue")]

        assert await history_of(client, "/interrupt-graph/history", "t") == [
            ("human", "hi"),
            ("ai", "let me check"),
            ("ai", "Your favorite color is blue"),
        ]


@pytest.mark.asyncio
async def test_invoke_accumulates_state_across_turns(checkpointer) -> None:
    agents = {"counting-agent": build_counting_agent(checkpointer)}
    async with client_for(agents) as client:
        contents = []
        for message in ["first", "second"]:
            response = await client.post(
                "/counting-agent/invoke", json={"message": message, "thread_id": "t"}
            )
            assert response.status_code == 200
            contents.append(response.json()["content"])

        assert contents == ["heard 1 messages", "heard 3 messages"]
        assert await history_of(client, "/counting-agent/history", "t") == [
            ("human", "first"),
            ("ai", "heard 1 messages"),
            ("human", "second"),
            ("ai", "heard 3 messages"),
        ]


@pytest.mark.asyncio
async def test_invoke_returns_only_the_final_message() -> None:
    """Pins the documented limitation: intermediate AIMessages are dropped by /invoke."""
    agents = {"two-step-agent": build_two_step_agent(MemorySaver())}
    async with client_for(agents) as client:
        response = await client.post(
            "/two-step-agent/invoke", json={"message": "hi", "thread_id": "t"}
        )
        assert response.status_code == 200
        assert (response.json()["type"], response.json()["content"]) == ("ai", "all done")

        assert await history_of(client, "/two-step-agent/history", "t") == [
            ("human", "hi"),
            ("ai", "working on it"),
            ("ai", "all done"),
        ]


@pytest.mark.asyncio
async def test_stream_forwards_custom_data() -> None:
    agents = {"custom-agent": build_custom_data_agent(MemorySaver())}
    async with client_for(agents) as client:
        events = await stream_events(
            client, "/custom-agent/stream", {"message": "hi", "thread_id": "t"}
        )

        messages = [e["content"] for e in events if e["type"] == "message"]
        assert [m["type"] for m in messages] == ["custom", "ai"]
        assert messages[0]["custom_data"] == {"status": "running"}
        assert messages[1]["content"] == "all done"


@pytest.mark.asyncio
async def test_history_for_new_thread_is_empty(checkpointer) -> None:
    async with client_for({"counting-agent": build_counting_agent(checkpointer)}) as client:
        response = await client.post("/counting-agent/history", json={"thread_id": "new-thread"})
        assert response.status_code == 200
        assert response.json() == {"messages": []}

        response = await client.post(
            "/counting-agent/invoke", json={"message": "hi", "thread_id": "new-thread"}
        )
        assert response.status_code == 200
        assert await history_of(client, "/counting-agent/history", "new-thread") == [
            ("human", "hi"),
            ("ai", "heard 1 messages"),
        ]


@pytest.mark.asyncio
@pytest.mark.parametrize("node_name", ["supervisor", "research-sub-agent"])
@pytest.mark.parametrize("update", [None, {}, {"messages": []}])
async def test_stream_continues_after_empty_supervisor_update(node_name, update) -> None:
    async def no_messages(state: MessagesState):
        return update

    graph = StateGraph(MessagesState)
    graph.add_node(node_name, no_messages)
    graph.add_node("finished", finished)
    graph.set_entry_point(node_name)
    graph.add_edge(node_name, "finished")
    graph.add_edge("finished", END)

    async with client_for(
        {"empty-update-agent": graph.compile(checkpointer=MemorySaver())}
    ) as client:
        events = await stream_events(
            client, "/empty-update-agent/stream", {"message": "hi", "thread_id": "t"}
        )

        assert [event["type"] for event in events] == ["message"]
        assert streamed_messages(events) == [("ai", "all done")]


NEED_MORE_STEPS = "Sorry, need more steps to process this request."


class ToolLoopModel(GenericFakeChatModel):
    """A fake model for the agents' tool loop; tools are bound but never consulted.
    Streaming is off because the fake model's token stream drops tool calls."""

    disable_streaming: bool = True

    def bind_tools(self, tools, **kwargs):
        return self


def tool_call_message(n: int) -> AIMessage:
    # An unknown tool name: ToolNode answers with an error ToolMessage and the loop goes on.
    call = {"name": "no_such_tool", "args": {}, "id": f"call_{n}", "type": "tool_call"}
    return AIMessage(content="", tool_calls=[call])


def looping_model(calls: list[int]) -> ToolLoopModel:
    """Asks for a tool on every call and never answers."""

    def responses():
        while True:
            calls.append(1)
            yield tool_call_message(len(calls))

    return ToolLoopModel(messages=responses())


def finishing_model(calls: list[int], tool_rounds: int) -> ToolLoopModel:
    """Asks for a tool `tool_rounds` times, then answers."""

    def responses():
        while True:
            calls.append(1)
            if len(calls) <= tool_rounds:
                yield tool_call_message(len(calls))
            else:
                yield AIMessage(content=f"answer after {tool_rounds} tool calls")

    return ToolLoopModel(messages=responses())


AGENT_MODULES = [research_assistant, rag_assistant]


def agent_id(module) -> str:
    return module.__name__.split(".")[-1]


@pytest.mark.asyncio
@pytest.mark.parametrize("agent_module", AGENT_MODULES, ids=agent_id)
@pytest.mark.parametrize("limit", [3, 4, 25, 26])
async def test_invoke_bounds_a_model_that_keeps_calling_tools(
    checkpointer, agent_module, limit
) -> None:
    """/invoke passes AGENT_RECURSION_LIMIT to the real agents, and their RemainingSteps
    guard ends a model that keeps calling tools with a message, for odd and even limits,
    instead of LangGraph's default of about 5,000 model calls."""
    calls: list[int] = []
    agents = {"looping": agent_module.agent.compile(checkpointer=checkpointer)}
    with (
        patch.object(agent_module, "get_model", lambda *a, **k: looping_model(calls)),
        patch.object(settings, "AGENT_RECURSION_LIMIT", limit),
    ):
        async with client_for(agents) as client:
            response = await client.post(
                "/looping/invoke", json={"message": "hi", "thread_id": "t"}
            )
    assert response.status_code == 200
    assert response.json()["content"] == NEED_MORE_STEPS
    # For these graphs (input guard, then model <-> tools): one step for the guard, then
    # two per model/tool round. A property of this graph shape, not of LangGraph.
    assert len(calls) == (limit - 1) // 2


@pytest.mark.asyncio
@pytest.mark.parametrize("agent_module", AGENT_MODULES, ids=agent_id)
@pytest.mark.parametrize("limit", [3, 4, 25, 26])
@pytest.mark.parametrize("extra_rounds", [0, 1], ids=["fits", "one-too-many"])
async def test_invoke_returns_the_answer_when_the_model_finishes_within_the_limit(
    checkpointer, agent_module, limit, extra_rounds
) -> None:
    """Control for the guard: a model that uses the most tool rounds the limit allows and
    then answers gets its answer back. One more round gets the "need more steps" reply,
    so the guard stops neither earlier nor later than the limit requires."""
    most_rounds = (limit - 1) // 2 - 1
    rounds = most_rounds + extra_rounds
    calls: list[int] = []
    agents = {"finishing": agent_module.agent.compile(checkpointer=checkpointer)}
    with (
        patch.object(agent_module, "get_model", lambda *a, **k: finishing_model(calls, rounds)),
        patch.object(settings, "AGENT_RECURSION_LIMIT", limit),
    ):
        async with client_for(agents) as client:
            response = await client.post(
                "/finishing/invoke", json={"message": "hi", "thread_id": "t"}
            )
    assert response.status_code == 200
    if extra_rounds == 0:
        assert response.json()["content"] == f"answer after {rounds} tool calls"
    else:
        assert response.json()["content"] == NEED_MORE_STEPS
    assert len(calls) == most_rounds + 1


@pytest.mark.asyncio
@pytest.mark.parametrize("agent_module", AGENT_MODULES, ids=agent_id)
async def test_stream_bounds_a_model_that_keeps_calling_tools(checkpointer, agent_module) -> None:
    """/stream builds its run config in the same _handle_input, so it gets the limit too."""
    calls: list[int] = []
    agents = {"looping": agent_module.agent.compile(checkpointer=checkpointer)}
    with (
        patch.object(agent_module, "get_model", lambda *a, **k: looping_model(calls)),
        patch.object(settings, "AGENT_RECURSION_LIMIT", 25),
    ):
        async with client_for(agents) as client:
            events = await stream_events(
                client,
                "/looping/stream",
                {"message": "hi", "thread_id": "t", "stream_tokens": False},
            )
    assert streamed_messages(events)[-1] == ("ai", NEED_MORE_STEPS)
    assert len(calls) == 12
