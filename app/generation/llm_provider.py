from __future__ import annotations

import asyncio
from abc import ABC, abstractmethod

from app.config import Settings


class LLMProvider(ABC):
    @abstractmethod
    async def generate(self, system_prompt: str, user_prompt: str, max_tokens: int, timeout_s: float) -> str:
        raise NotImplementedError


class OpenAIGenerationProvider(LLMProvider):
    def __init__(self, api_key: str | None, model: str):
        from openai import AsyncOpenAI

        self._client = AsyncOpenAI(api_key=api_key)
        self._model = model

    async def generate(self, system_prompt: str, user_prompt: str, max_tokens: int, timeout_s: float) -> str:
        resp = await asyncio.wait_for(
            self._client.chat.completions.create(
                model=self._model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                max_tokens=max_tokens,
                temperature=0.0,  # grounded Q&A wants determinism, not creativity
            ),
            timeout=timeout_s,
        )
        return resp.choices[0].message.content or ""


class AnthropicGenerationProvider(LLMProvider):
    def __init__(self, api_key: str | None, model: str):
        from anthropic import AsyncAnthropic

        self._client = AsyncAnthropic(api_key=api_key)
        self._model = model

    async def generate(self, system_prompt: str, user_prompt: str, max_tokens: int, timeout_s: float) -> str:
        resp = await asyncio.wait_for(
            self._client.messages.create(
                model=self._model,
                system=system_prompt,
                messages=[{"role": "user", "content": user_prompt}],
                max_tokens=max_tokens,
                temperature=0.0,
            ),
            timeout=timeout_s,
        )
        return "".join(block.text for block in resp.content if block.type == "text")


def build_llm_provider(settings: Settings) -> LLMProvider:
    if settings.llm_backend == "anthropic":
        return AnthropicGenerationProvider(settings.anthropic_api_key, settings.anthropic_model)
    return OpenAIGenerationProvider(settings.openai_api_key, settings.openai_model)
