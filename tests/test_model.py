# tests/test_model.py
from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from upryaga.model import ClaudeModel
from upryaga.types import TokenUsage


@pytest.fixture
def model():
    with patch("upryaga.model.anthropic.AsyncAnthropic"):
        return ClaudeModel(model="claude-sonnet-4-6", max_tokens=1024)


def test_model_init(model: ClaudeModel):
    assert model.model == "claude-sonnet-4-6"
    assert model.max_tokens == 1024
    assert model.total_usage == TokenUsage()


def test_token_usage_accumulates():
    usage = TokenUsage()
    usage2 = TokenUsage(input_tokens=100, output_tokens=50)
    total = usage + usage2
    assert total.input_tokens == 100


@pytest.mark.asyncio
async def test_generate(model: ClaudeModel):
    mock_response = MagicMock()
    mock_response.content = [MagicMock(type="text", text="Hello world")]
    mock_response.usage.input_tokens = 10
    mock_response.usage.output_tokens = 5
    mock_response.usage.cache_read_input_tokens = 0
    mock_response.usage.cache_creation_input_tokens = 0
    model.client.messages.create = AsyncMock(return_value=mock_response)

    response = await model.generate(
        messages=[{"role": "user", "content": "Hi"}],
    )

    assert response.content == "Hello world"
    assert response.thinking is None
    assert response.usage.input_tokens == 10
    assert response.usage.output_tokens == 5
    assert model.total_usage.input_tokens == 10


@pytest.mark.asyncio
async def test_generate_with_thinking(model: ClaudeModel):
    mock_response = MagicMock()
    mock_response.content = [
        MagicMock(type="thinking", thinking="Let me think..."),
        MagicMock(type="text", text="The answer is 4"),
    ]
    mock_response.usage.input_tokens = 20
    mock_response.usage.output_tokens = 30
    mock_response.usage.cache_read_input_tokens = 0
    mock_response.usage.cache_creation_input_tokens = 0
    model.client.messages.create = AsyncMock(return_value=mock_response)

    response = await model.generate_with_thinking(
        messages=[{"role": "user", "content": "What is 2+2?"}],
        budget_tokens=4096,
    )

    assert response.content == "The answer is 4"
    assert response.thinking == "Let me think..."
    assert model.total_usage.input_tokens == 20
