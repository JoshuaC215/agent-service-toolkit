"""Check the date delivered to models across a long-running process."""

import importlib
from datetime import datetime, timedelta
from unittest.mock import patch

import pytest
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import HumanMessage

from core.llm import FakeToolModel


class PromptCapture(BaseCallbackHandler):
    def __init__(self):
        self.prompts = []

    def on_chat_model_start(self, serialized, messages, **kwargs):
        self.prompts.append(messages[0][0].content)


@pytest.mark.asyncio
@pytest.mark.parametrize("async_call", [False, True])
@pytest.mark.parametrize("module_name", ["research_assistant", "rag_assistant"])
async def test_reused_model_runnable_refreshes_date(module_name, async_call):
    module = importlib.import_module(f"agents.{module_name}")
    capture = PromptCapture()
    first = datetime.now().replace(hour=23, minute=59)
    later = (first + timedelta(days=2)).replace(hour=12)
    with patch.object(module, "datetime", wraps=datetime) as clock:
        clock.now.return_value = first
        runnable = module.wrap_model(FakeToolModel(["first", "second", "third"]))
        state = {"messages": [HumanMessage(content="hello")]}
        for now in [
            first,
            later,
            later + timedelta(minutes=1),
        ]:
            clock.now.return_value = now
            if async_call:
                await runnable.ainvoke(state, config={"callbacks": [capture]})
            else:
                runnable.invoke(state, config={"callbacks": [capture]})
    assert first.strftime("%B %d, %Y") in capture.prompts[0]
    assert later.strftime("%B %d, %Y") in capture.prompts[1]
    assert capture.prompts[1] == capture.prompts[2]
    assert (
        capture.prompts[0].replace(first.strftime("%B %d, %Y"), later.strftime("%B %d, %Y"))
        == capture.prompts[1]
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("async_call", [False, True])
async def test_reused_github_graph_refreshes_date(async_call):
    module = importlib.import_module("agents.github_mcp_agent.github_mcp_agent")
    capture = PromptCapture()
    first = datetime.now().replace(hour=23, minute=59)
    later = (first + timedelta(days=2)).replace(hour=12)
    with (
        patch.object(module, "datetime", wraps=datetime) as clock,
        patch.object(module, "get_model", return_value=FakeToolModel(["first", "second", "third"])),
    ):
        clock.now.return_value = first
        graph = module.GitHubMCPAgent()._create_graph()
        for now in [
            first,
            later,
            later + timedelta(minutes=1),
        ]:
            clock.now.return_value = now
            state = {"messages": [HumanMessage(content="hello")]}
            if async_call:
                await graph.ainvoke(state, config={"callbacks": [capture]})
            else:
                graph.invoke(state, config={"callbacks": [capture]})
    assert first.strftime("%B %d, %Y") in capture.prompts[0]
    assert later.strftime("%B %d, %Y") in capture.prompts[1]
    assert capture.prompts[1] == capture.prompts[2]
    assert (
        capture.prompts[0].replace(first.strftime("%B %d, %Y"), later.strftime("%B %d, %Y"))
        == capture.prompts[1]
    )
