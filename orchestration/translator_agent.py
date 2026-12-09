"""Lightweight LangGraph Read-Only NL-to-Cypher Translator Agent."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Literal, TypedDict

from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from config.schema import GraphSchema
from config.settings import AppConfig, TranslatorSettings, load_config
from llm.base import TranslatorLLM
from llm.openai_compatible import OpenAICompatibleTranslatorLLM
from llm.stub import StubTranslatorLLM
from safety.cypher_validator import CypherValidator
from safety.intent_guard import check_read_only_intent


class TranslatorState(TypedDict, total=False):
    """LangGraph state for the NL-to-Cypher Translator Agent."""

    question: str
    status: Literal["pending", "approved", "rejected"]
    detected_language: str
    cypher: str | None
    parameters: dict[str, Any]
    explanation: str
    refusal_reason: str | None
    validation_errors: list[str]
    is_read_only: bool
    used_labels: list[str]
    used_relationships: list[str]
    attempt: int
    step_traces: list[str]


class TranslationResponse(BaseModel):
    """Final typed response returned by CypherTranslatorAgent.translate()."""

    question: str
    status: Literal["approved", "rejected"]
    is_read_only: bool
    detected_language: str = "unknown"
    cypher: str | None = None
    parameters: dict[str, Any] = Field(default_factory=dict)
    explanation: str = ""
    refusal_reason: str | None = None
    used_labels: list[str] = Field(default_factory=list)
    used_relationships: list[str] = Field(default_factory=list)
    validation_errors: list[str] = Field(default_factory=list)
    attempts: int = 0
    step_traces: list[str] = Field(default_factory=list)


def build_translator_graph(
    llm: TranslatorLLM,
    schema: GraphSchema,
    settings: TranslatorSettings,
):
    """Compile the lightweight LangGraph StateGraph for read-only NL-to-Cypher translation."""
    validator = CypherValidator(schema=schema, settings=settings)

    def guardrail_node(state: TranslatorState) -> dict[str, Any]:
        traces = list(state.get("step_traces", []))
        check = check_read_only_intent(state.get("question", ""))
        if not check.allowed:
            traces.append("guardrail:blocked")
            return {
                "status": "rejected",
                "is_read_only": False,
                "cypher": None,
                "parameters": {},
                "refusal_reason": check.reason,
                "validation_errors": [check.reason] if check.reason else [],
                "step_traces": traces,
            }
        traces.append("guardrail:passed")
        return {
            "status": "pending",
            "is_read_only": True,
            "attempt": 0,
            "validation_errors": [],
            "step_traces": traces,
        }

    def translate_node(state: TranslatorState) -> dict[str, Any]:
        traces = list(state.get("step_traces", []))
        attempt = state.get("attempt", 0) + 1
        feedback = state.get("validation_errors") or None

        output = llm.translate_nl_to_cypher(
            question=state["question"],
            schema=schema,
            settings=settings,
            validation_feedback=feedback,
        )

        if not output.is_translatable or not output.cypher:
            traces.append(f"translate:refused_attempt_{attempt}")
            return {
                "status": "rejected",
                "is_read_only": False,
                "detected_language": output.detected_language,
                "cypher": None,
                "parameters": {},
                "explanation": output.explanation,
                "refusal_reason": output.refusal_reason
                or "Question is out of scope or cannot be answered with a read-only Cypher query.",
                "attempt": attempt,
                "step_traces": traces,
            }

        traces.append(f"translate:attempt_{attempt}")
        return {
            "status": "pending",
            "detected_language": output.detected_language,
            "cypher": output.cypher,
            "parameters": output.parameters,
            "explanation": output.explanation,
            "refusal_reason": None,
            "attempt": attempt,
            "step_traces": traces,
        }

    def validate_node(state: TranslatorState) -> dict[str, Any]:
        traces = list(state.get("step_traces", []))
        attempt = state.get("attempt", 1)
        result = validator.validate(
            state.get("cypher") or "",
            parameters=state.get("parameters"),
        )

        if result.is_valid and result.is_read_only:
            traces.append("validate:approved")
            return {
                "status": "approved",
                "is_read_only": True,
                "cypher": result.cypher,
                "validation_errors": [],
                "used_labels": result.used_labels,
                "used_relationships": result.used_relationships,
                "step_traces": traces,
            }

        # Zero tolerance for non-read-only / write / admin Cypher: reject immediately without retrying.
        if not result.is_read_only:
            traces.append("validate:blocked_non_read_only")
            return {
                "status": "rejected",
                "is_read_only": False,
                "cypher": None,
                "parameters": {},
                "validation_errors": result.errors,
                "refusal_reason": "Blocked non-read-only Cypher: " + "; ".join(result.errors),
                "step_traces": traces,
            }

        if attempt <= settings.max_retries:
            traces.append(f"validate:retry_{attempt}")
            return {
                "status": "pending",
                "validation_errors": result.errors,
                "step_traces": traces,
            }

        traces.append("validate:rejected")
        return {
            "status": "rejected",
            "is_read_only": False,
            "cypher": None,
            "parameters": {},
            "validation_errors": result.errors,
            "refusal_reason": "Cypher validation failed: " + "; ".join(result.errors),
            "step_traces": traces,
        }

    def route_after_guardrail(state: TranslatorState) -> str:
        return END if state.get("status") == "rejected" else "translate"

    def route_after_translate(state: TranslatorState) -> str:
        return END if state.get("status") == "rejected" else "validate"

    def route_after_validate(state: TranslatorState) -> str:
        if state.get("status") in ("approved", "rejected"):
            return END
        return "translate"

    graph = StateGraph(TranslatorState)
    graph.add_node("guardrail", guardrail_node)
    graph.add_node("translate", translate_node)
    graph.add_node("validate", validate_node)

    graph.add_edge(START, "guardrail")
    graph.add_conditional_edges("guardrail", route_after_guardrail, {"translate": "translate", END: END})
    graph.add_conditional_edges("translate", route_after_translate, {"validate": "validate", END: END})
    graph.add_conditional_edges("validate", route_after_validate, {"translate": "translate", END: END})

    return graph.compile()


class CypherTranslatorAgent:
    """Ready-to-use LangGraph Translator Agent converting multilingual NL to read-only Cypher."""

    def __init__(
        self,
        llm: TranslatorLLM | None = None,
        config: AppConfig | None = None,
    ) -> None:
        self.config = config or AppConfig()
        self.llm = llm or _default_llm_from_env()
        self._graph = build_translator_graph(
            llm=self.llm,
            schema=self.config.graph_schema,
            settings=self.config.translator,
        )

    @classmethod
    def from_config(
        cls,
        config_path: str | Path | None = None,
        llm: TranslatorLLM | None = None,
    ) -> CypherTranslatorAgent:
        """Instantiate the agent from a YAML configuration file."""
        return cls(llm=llm, config=load_config(config_path))

    def update_schema(self, schema: GraphSchema) -> None:
        """Swap in an updated or Neo4j-introspected GraphSchema and recompile the graph."""
        self.config = AppConfig(translator=self.config.translator, graph_schema=schema)
        self._graph = build_translator_graph(
            llm=self.llm,
            schema=self.config.graph_schema,
            settings=self.config.translator,
        )

    def translate(self, question: str) -> TranslationResponse:
        """Translate a natural-language question (any language) into validated read-only Cypher."""
        final_state: TranslatorState = self._graph.invoke({"question": question})
        status: Literal["approved", "rejected"] = (
            "approved" if final_state.get("status") == "approved" else "rejected"
        )
        return TranslationResponse(
            question=question,
            status=status,
            is_read_only=bool(final_state.get("is_read_only", False)) and status == "approved",
            detected_language=final_state.get("detected_language", "unknown"),
            cypher=final_state.get("cypher") if status == "approved" else None,
            parameters=final_state.get("parameters", {}) if status == "approved" else {},
            explanation=final_state.get("explanation", ""),
            refusal_reason=final_state.get("refusal_reason"),
            used_labels=final_state.get("used_labels", []),
            used_relationships=final_state.get("used_relationships", []),
            validation_errors=final_state.get("validation_errors", []),
            attempts=final_state.get("attempt", 0),
            step_traces=final_state.get("step_traces", []),
        )


def _default_llm_from_env() -> TranslatorLLM:
    provider = os.getenv("LLM_PROVIDER", "stub").strip().lower()
    if provider in ("openai", "openai_compatible") and os.getenv("LLM_API_KEY"):
        return OpenAICompatibleTranslatorLLM()
    return StubTranslatorLLM()
