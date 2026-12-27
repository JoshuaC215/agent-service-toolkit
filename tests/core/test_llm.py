import io
import json
import os
from unittest.mock import MagicMock, patch

import pytest
from google.auth.credentials import AnonymousCredentials
from langchain_anthropic import ChatAnthropic
from langchain_aws import ChatBedrock
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq
from langchain_ollama import ChatOllama
from langchain_openai import AzureChatOpenAI, ChatOpenAI
from pydantic import SecretStr

from core.llm import BEDROCK_MAX_TOKENS, get_model
from schema.models import (
    AnthropicModelName,
    AWSModelName,
    AzureOpenAIModelName,
    FakeModelName,
    GroqModelName,
    OllamaModelName,
    OpenAIModelName,
    OpenRouterModelName,
    VertexAIModelName,
)


def test_get_model_openai():
    with patch.dict(os.environ, {"OPENAI_API_KEY": "test_key"}):
        model = get_model(OpenAIModelName.GPT_6_LUNA)
        assert isinstance(model, ChatOpenAI)
        assert model.model_name == "gpt-6-luna"
        assert model.streaming is True


@pytest.mark.parametrize("name", list(AnthropicModelName))
def test_get_model_anthropic_omits_temperature(name):
    with patch.dict(os.environ, {"ANTHROPIC_API_KEY": "test_key"}):
        model = get_model(name)
        assert isinstance(model, ChatAnthropic)
        assert model.model == name.value
        assert model.temperature is None
        assert model.streaming is True


@pytest.mark.parametrize("name", list(AnthropicModelName))
def test_get_model_anthropic_drops_thinking_from_other_agents(name):
    with patch.dict(os.environ, {"ANTHROPIC_API_KEY": "test_key"}):
        payload = get_model(name)._get_request_payload("hi")
    assert payload["thinking"]["block_binding"] == {"prefix_mismatch_behavior": "drop_block"}
    assert "thinking-binding-controls-2026-08-01" in payload["betas"]


def test_get_model_vertexai_ignores_gemini_api_key():
    credentials = AnonymousCredentials()
    with (
        patch.dict(os.environ, {"GOOGLE_API_KEY": "gemini_key"}),
        patch("core.llm.google.auth.default", return_value=(credentials, "test-project")),
    ):
        model = get_model(VertexAIModelName.GEMINI_38_FLASH)
    assert isinstance(model, ChatGoogleGenerativeAI)
    assert model.model == "gemini-3.8-flash"
    api_client = model.client._api_client
    assert api_client.vertexai is True
    assert api_client.project == "test-project"
    assert api_client.api_key is None


def test_get_model_groq():
    with patch.dict(os.environ, {"GROQ_API_KEY": "test_key"}):
        model = get_model(GroqModelName.GPT_OSS_20B)
        assert isinstance(model, ChatGroq)
        assert model.model_name == "openai/gpt-oss-20b"
        assert model.temperature == 0.5


def test_get_model_groq_guard():
    with patch.dict(os.environ, {"GROQ_API_KEY": "test_key"}):
        model = get_model(GroqModelName.GPT_OSS_SAFEGUARD_20B)
        assert isinstance(model, ChatGroq)
        assert model.model_name == "openai/gpt-oss-safeguard-20b"
        assert model.temperature < 0.01


def test_get_model_groq_gpt_oss():
    with patch.dict(os.environ, {"GROQ_API_KEY": "test_key"}):
        model = get_model(GroqModelName.GPT_OSS_120B)
        assert isinstance(model, ChatGroq)
        assert model.model_name == "openai/gpt-oss-120b"
        # Only the safeguard variant gets the temperature=0.0 override.
        assert model.temperature == 0.5


def test_get_model_ollama():
    with patch("core.settings.settings.OLLAMA_MODEL", "llama3.3"):
        model = get_model(OllamaModelName.OLLAMA_GENERIC)
        assert isinstance(model, ChatOllama)
        assert model.model == "llama3.3"
        assert model.temperature == 0.5


# get_model is @cache'd, so these call the uncached function directly: clearing the
# shared cache would evict entries later tests (and app startup) rely on.
_get_model_uncached = get_model.__wrapped__


def test_get_model_openrouter():
    with patch("core.settings.settings.OPENROUTER_API_KEY", SecretStr("test_key")):
        model = _get_model_uncached(OpenRouterModelName.GEMINI_36_FLASH)
        assert isinstance(model, ChatOpenAI)
        assert model.model_name == "google/gemini-3.6-flash"
        assert model.openai_api_base == "https://openrouter.ai/api/v1/"
        assert model.openai_api_key is not None
        assert model.openai_api_key.get_secret_value() == "test_key"
        assert model.temperature == 0.5
        assert model.streaming is True


def test_get_model_openrouter_requires_key():
    # An unset key must fail loudly: the openai SDK would otherwise fall back to
    # OPENAI_API_KEY and send it to openrouter.ai.
    with patch("core.settings.settings.OPENROUTER_API_KEY", None):
        with pytest.raises(ValueError, match="OpenRouter API key must be configured"):
            _get_model_uncached(OpenRouterModelName.GEMINI_36_FLASH)


def test_get_model_azure_uses_deployment_map():
    with (
        patch("core.settings.settings.AZURE_OPENAI_API_KEY", SecretStr("test_key")),
        patch("core.settings.settings.AZURE_OPENAI_ENDPOINT", "https://test.openai.azure.com"),
        patch(
            "core.settings.settings.AZURE_OPENAI_DEPLOYMENT_MAP",
            {"gpt-6.1-terra": "my-terra", "gpt-6-luna": "my-luna"},
        ),
    ):
        model = _get_model_uncached(AzureOpenAIModelName.AZURE_GPT_6_LUNA)
        assert isinstance(model, AzureChatOpenAI)
        assert model.deployment_name == "my-luna"


def test_get_model_azure_requires_mapped_deployment():
    with (
        patch("core.settings.settings.AZURE_OPENAI_API_KEY", SecretStr("test_key")),
        patch("core.settings.settings.AZURE_OPENAI_ENDPOINT", "https://test.openai.azure.com"),
        patch("core.settings.settings.AZURE_OPENAI_DEPLOYMENT_MAP", {"gpt-6.1-terra": "my-terra"}),
    ):
        with pytest.raises(ValueError, match="No Azure deployment mapped"):
            _get_model_uncached(AzureOpenAIModelName.AZURE_GPT_6_LUNA)


def test_get_model_fake():
    model = get_model(FakeModelName.FAKE)
    assert isinstance(model, FakeListChatModel)
    assert model.responses == ["This is a test response from the fake model."]


def test_get_model_invalid():
    with pytest.raises(ValueError, match="Unsupported model:"):
        # Using type: ignore since we're intentionally testing invalid input
        get_model("invalid_model")  # type: ignore


def _bedrock_stub_client():
    """A boto bedrock-runtime stand-in that records the InvokeModel body."""
    client = MagicMock()
    reply = {
        "id": "msg_test",
        "type": "message",
        "role": "assistant",
        "content": [{"type": "text", "text": "ok"}],
        "stop_reason": "end_turn",
        "usage": {"input_tokens": 3, "output_tokens": 1},
    }
    client.invoke_model.side_effect = lambda **kwargs: {
        "body": io.BytesIO(json.dumps(reply).encode()),
        "ResponseMetadata": {"HTTPHeaders": {}},
    }
    events = [
        {"type": "message_start", "message": {**reply, "content": [], "stop_reason": None}},
        {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "ok"}},
        {"type": "content_block_stop", "index": 0},
        {
            "type": "message_delta",
            "delta": {"stop_reason": "end_turn"},
            "usage": {"output_tokens": 1},
        },
        {"type": "message_stop"},
    ]
    client.invoke_model_with_response_stream.side_effect = lambda **kwargs: {
        "body": [{"chunk": {"bytes": json.dumps(e).encode()}} for e in events]
    }
    return client


@pytest.mark.parametrize("name", list(AWSModelName))
def test_get_model_bedrock_sends_explicit_max_tokens(name):
    # ChatBedrock builds a boto client on init, which needs a region.
    with patch.dict(os.environ, {"AWS_DEFAULT_REGION": "us-east-1"}):
        model = _get_model_uncached(name)
    assert isinstance(model, ChatBedrock)
    assert model.model_id == name.value
    assert model.max_tokens == BEDROCK_MAX_TOKENS

    client = _bedrock_stub_client()
    model.client = client
    model.invoke([HumanMessage(content="hi")])
    body = json.loads(client.invoke_model.call_args.kwargs["body"])
    assert body["max_tokens"] == BEDROCK_MAX_TOKENS

    list(model.stream([HumanMessage(content="hi")]))
    body = json.loads(client.invoke_model_with_response_stream.call_args.kwargs["body"])
    assert body["max_tokens"] == BEDROCK_MAX_TOKENS
