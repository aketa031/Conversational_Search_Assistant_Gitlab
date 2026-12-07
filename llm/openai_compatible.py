"""OpenAI-compatible LLM adapter (works with OpenAI, Azure, Gemini OpenAI endpoint, Ollama, vLLM)."""

from __future__ import annotations

import json
import os
from typing import Any

from config.schema import GraphSchema
from config.settings import TranslatorSettings
from llm.base import CypherTranslationOutput, TranslatorLLM, build_translator_system_prompt


class OpenAICompatibleTranslatorLLM(TranslatorLLM):
    """Lightweight adapter calling any OpenAI-compatible chat completions API."""

    def __init__(
        self,
        model: str | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        temperature: float = 0.0,
        client: Any | None = None,
    ) -> None:
        self.model = model or os.getenv("LLM_MODEL", "gpt-4o-mini")
        self.temperature = temperature
        if client is not None:
            self._client = client
        else:
            from openai import OpenAI

            self._client = OpenAI(
                api_key=api_key or os.getenv("LLM_API_KEY"),
                base_url=base_url or os.getenv("LLM_BASE_URL") or None,
            )

    def translate_nl_to_cypher(
        self,
        *,
        question: str,
        schema: GraphSchema,
        settings: TranslatorSettings,
        validation_feedback: list[str] | None = None,
    ) -> CypherTranslationOutput:
        system_prompt = build_translator_system_prompt(schema, settings)
        user_content = f"Question:\n{question}"
        if validation_feedback:
            issues = "\n".join(f"- {err}" for err in validation_feedback)
            user_content += (
                "\n\nYour previous Cypher output failed validation. "
                "Fix every issue below while staying strictly read-only:\n"
                f"{issues}"
            )

        response = self._client.chat.completions.create(
            model=self.model,
            temperature=self.temperature,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
            ],
        )
        raw_content = response.choices[0].message.content or "{}"
        data = json.loads(raw_content)
        return CypherTranslationOutput.model_validate(data)
