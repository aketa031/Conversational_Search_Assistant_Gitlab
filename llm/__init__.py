"""Pluggable LLM adapters for the NL-to-Cypher Translator Agent."""

from llm.base import CypherTranslationOutput, TranslatorLLM, build_translator_system_prompt
from llm.openai_compatible import OpenAICompatibleTranslatorLLM
from llm.stub import StubTranslatorLLM

__all__ = [
    "CypherTranslationOutput",
    "OpenAICompatibleTranslatorLLM",
    "StubTranslatorLLM",
    "TranslatorLLM",
    "build_translator_system_prompt",
]
