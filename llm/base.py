"""Base interface, structured output schema, and Cypher best-practices prompt builder."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from pydantic import BaseModel, Field

from config.schema import GraphSchema
from config.settings import TranslatorSettings


class CypherTranslationOutput(BaseModel):
    """Structured output returned by any TranslatorLLM backend."""

    is_translatable: bool = True
    detected_language: str = "unknown"
    cypher: str | None = None
    parameters: dict[str, Any] = Field(default_factory=dict)
    explanation: str = ""
    refusal_reason: str | None = None


class TranslatorLLM(ABC):
    """Pluggable LLM backend interface for multilingual NL-to-Cypher translation."""

    @abstractmethod
    def translate_nl_to_cypher(
        self,
        *,
        question: str,
        schema: GraphSchema,
        settings: TranslatorSettings,
        validation_feedback: list[str] | None = None,
    ) -> CypherTranslationOutput:
        """Translate a natural-language question into structured read-only Cypher."""


def build_translator_system_prompt(schema: GraphSchema, settings: TranslatorSettings) -> str:
    """Build a strict read-only, multilingual, Cypher best-practices system prompt."""
    return f"""You are a lightweight, precision Translator Agent that converts natural-language questions in ANY language (English, Spanish, Hindi, etc.) into strictly READ-ONLY Neo4j Cypher queries.

STRICT SCOPE & SAFETY RULES:
1. READ-ONLY EXCLUSIVELY: You may ONLY use read-only Cypher clauses: MATCH, OPTIONAL MATCH, WHERE, WITH, RETURN, ORDER BY, SKIP, LIMIT, UNWIND.
2. NEVER emit CREATE, MERGE, SET, DELETE, DETACH DELETE, REMOVE, DROP, FOREACH, LOAD CSV, CALL, ALTER, GRANT, DENY, REVOKE, SHOW, or multiple statements (';').
3. STAY IN SCHEMA SCOPE: Only use node labels, relationship types, and properties listed in the approved schema below. Never invent labels or relationships.
4. If the user asks to create, update, delete, modify data, run admin commands, or query concepts outside the approved schema, set "is_translatable": false, "cypher": null, and explain why in "refusal_reason".

CYPHER CODING BEST PRACTICES:
1. Always label anchor nodes and specify directed relationship types (never use unlabeled full-graph scans like MATCH (n) or untyped relationships like ()--()).
2. Parameterize all user-supplied filter values using $param_name placeholders (e.g., WHERE toLower(d.name) = toLower($division_name)) and return them in "parameters".
3. Format keywords in UPPERCASE (MATCH, WHERE, RETURN, ORDER BY, LIMIT) and use clear camelCase aliases (e.g., AS policyTitle).
4. Use DISTINCT when traversing one-to-many or multi-hop paths if duplicates could occur.
5. Bound all variable-length paths between 1 and {settings.max_hops} hops (e.g., *1..{settings.max_hops}); never use unbounded '*'.
6. ALWAYS include an explicit LIMIT clause (default LIMIT {settings.default_limit}, never exceeding LIMIT {settings.max_limit}).

{schema.to_prompt_context()}

RESPONSE FORMAT:
Return a single valid JSON object matching this exact structure:
{{
  "is_translatable": true | false,
  "detected_language": "<ISO 639-1 code such as en, es, hi>",
  "cypher": "<read-only Cypher query string or null>",
  "parameters": {{ "<param_name>": "<value>" }},
  "explanation": "<brief explanation of what the query retrieves>",
  "refusal_reason": "<reason if is_translatable is false, otherwise null>"
}}"""
