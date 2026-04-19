# src/upryaga/model.py
from __future__ import annotations

from typing import Any, cast

import anthropic
from anthropic.types import Message

from upryaga.types import ModelResponse, TokenUsage


class ClaudeModel:
    client: anthropic.AsyncAnthropic
    model: str
    max_tokens: int
    total_usage: TokenUsage

    def __init__(self, model: str = "claude-sonnet-4-6", max_tokens: int = 4096):
        self.client = anthropic.AsyncAnthropic()
        self.model = model
        self.max_tokens = max_tokens
        self.total_usage = TokenUsage()

    def _extract_usage(self, response: Message) -> TokenUsage:
        usage = TokenUsage(
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
            cache_read_tokens=getattr(response.usage, "cache_read_input_tokens", 0) or 0,
            cache_creation_tokens=getattr(response.usage, "cache_creation_input_tokens", 0) or 0,
        )
        self.total_usage = self.total_usage + usage
        return usage

    def _extract_content(self, response: Message) -> tuple[str, str | None]:
        text = ""
        thinking = None
        for block in response.content:
            if block.type == "thinking":
                thinking = block.thinking
            elif block.type == "text":
                text = block.text
        return text, thinking

    async def generate(
        self,
        messages: list[dict[str, str]],
        system: str | None = None,
        temperature: float = 1.0,
    ) -> ModelResponse:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "messages": messages,
            "temperature": temperature,
        }
        if system:
            kwargs["system"] = system

        response = cast(Message, await self.client.messages.create(**kwargs))
        content, thinking = self._extract_content(response)
        usage = self._extract_usage(response)

        return ModelResponse(content=content, thinking=thinking, usage=usage)

    async def generate_with_thinking(
        self,
        messages: list[dict[str, str]],
        system: str | None = None,
        budget_tokens: int = 8192,
    ) -> ModelResponse:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "messages": messages,
            "thinking": {"type": "enabled", "budget_tokens": budget_tokens},
            "temperature": 1.0,
        }
        if system:
            kwargs["system"] = system

        response = cast(Message, await self.client.messages.create(**kwargs))
        content, thinking = self._extract_content(response)
        usage = self._extract_usage(response)

        return ModelResponse(content=content, thinking=thinking, usage=usage)
