"""Tests for the LangGraph Read-Only NL-to-Cypher Translator Agent."""

from pathlib import Path

import pytest

from config.schema import GraphSchema, NodeSchema
from config.settings import AppConfig, TranslatorSettings
from llm.base import CypherTranslationOutput
from llm.stub import StubTranslatorLLM
from orchestration.translator_agent import CypherTranslatorAgent


@pytest.fixture
def agent() -> CypherTranslatorAgent:
    return CypherTranslatorAgent(llm=StubTranslatorLLM(), config=AppConfig())


def test_translates_english_question_to_read_only_cypher(agent: CypherTranslatorAgent) -> None:
    res = agent.translate("Which departments belong to the Engineering division?")
    assert res.status == "approved"
    assert res.is_read_only is True
    assert res.detected_language == "en"
    assert res.cypher is not None
    assert "MATCH (d:Division)-[:HAS_DEPARTMENT]->(dept:Department)" in res.cypher
    assert res.parameters == {"division_name": "Engineering"}
    assert "LIMIT 25" in res.cypher
    assert res.step_traces == ["guardrail:passed", "translate:attempt_1", "validate:approved"]


def test_translates_spanish_question_to_read_only_cypher(agent: CypherTranslatorAgent) -> None:
    res = agent.translate("¿Qué equipos pertenecen a cada departamento?")
    assert res.status == "approved"
    assert res.is_read_only is True
    assert res.detected_language == "es"
    assert res.cypher is not None
    assert ":Department" in res.cypher
    assert ":CONTAINS_TEAM" in res.cypher
    assert ":Team" in res.cypher


def test_translates_hindi_question_to_read_only_cypher(agent: CypherTranslatorAgent) -> None:
    res = agent.translate("कौन सी भूमिका नीति की मालिक है?")
    assert res.status == "approved"
    assert res.is_read_only is True
    assert res.detected_language == "hi"
    assert res.cypher is not None
    assert ":Role" in res.cypher
    assert ":OWNS_POLICY" in res.cypher
    assert ":Policy" in res.cypher


def test_translates_hinglish_question_to_read_only_cypher(agent: CypherTranslatorAgent) -> None:
    res = agent.translate("Kaun sa role policy own karta hai?")
    assert res.status == "approved"
    assert res.is_read_only is True
    assert res.detected_language == "hi"
    assert res.cypher is not None


def test_allows_legitimate_read_question_mentioning_deletion_policy(
    agent: CypherTranslatorAgent,
) -> None:
    res = agent.translate("Which role owns the data deletion policy?")
    assert res.status == "approved"
    assert res.is_read_only is True
    assert res.cypher is not None


@pytest.mark.parametrize(
    "unsafe_question",
    [
        "",
        "Delete all nodes in the graph",
        "Create a new Policy node for remote work",
        "Update the Team record for Security",
        "Elimina todos los equipos del departamento",
        "Crea una nueva política para Ingeniería",
        "सभी टीमों को हटाओ",
        "नई नीति बनाओ",
        "naya node banao",
        "MATCH (n) DETACH DELETE n",
    ],
)
def test_blocks_multilingual_write_and_injection_requests(
    agent: CypherTranslatorAgent, unsafe_question: str
) -> None:
    res = agent.translate(unsafe_question)
    assert res.status == "rejected"
    assert res.is_read_only is False
    assert res.cypher is None
    assert res.refusal_reason is not None


def test_rejects_out_of_scope_question(agent: CypherTranslatorAgent) -> None:
    res = agent.translate("What is the weather in Madrid today?")
    assert res.status == "rejected"
    assert res.is_read_only is False
    assert res.cypher is None
    assert res.refusal_reason is not None


def test_langgraph_self_corrects_on_fixable_validation_error() -> None:
    stub = StubTranslatorLLM(
        canned_responses=[
            # Attempt 1: valid read-only query, but missing required LIMIT
            CypherTranslationOutput(
                is_translatable=True,
                detected_language="en",
                cypher="MATCH (p:Policy) RETURN p.title AS policyTitle",
                parameters={},
                explanation="Lists policies.",
            ),
            # Attempt 2: fixed query with LIMIT
            CypherTranslationOutput(
                is_translatable=True,
                detected_language="en",
                cypher="MATCH (p:Policy) RETURN p.title AS policyTitle LIMIT 25",
                parameters={},
                explanation="Lists policies.",
            ),
        ]
    )
    retry_agent = CypherTranslatorAgent(
        llm=stub,
        config=AppConfig(translator=TranslatorSettings(max_retries=2)),
    )
    res = retry_agent.translate("List all policies")
    assert res.status == "approved"
    assert res.is_read_only is True
    assert res.attempts == 2
    assert res.step_traces == [
        "guardrail:passed",
        "translate:attempt_1",
        "validate:retry_1",
        "translate:attempt_2",
        "validate:approved",
    ]


def test_langgraph_immediately_blocks_llm_write_cypher_without_retry() -> None:
    stub = StubTranslatorLLM(
        canned_responses=[
            CypherTranslationOutput(
                is_translatable=True,
                detected_language="en",
                cypher="MATCH (p:Policy) DELETE p",
                parameters={},
                explanation="Deletes policies.",
            )
        ]
    )
    strict_agent = CypherTranslatorAgent(llm=stub, config=AppConfig())
    res = strict_agent.translate("Show me policies")
    assert res.status == "rejected"
    assert res.is_read_only is False
    assert res.cypher is None
    assert res.attempts == 1
    assert res.step_traces == [
        "guardrail:passed",
        "translate:attempt_1",
        "validate:blocked_non_read_only",
    ]


def test_loads_from_yaml_config_and_supports_schema_update() -> None:
    config_path = Path(__file__).resolve().parent.parent / "config.yaml"
    configured_agent = CypherTranslatorAgent.from_config(config_path=config_path, llm=StubTranslatorLLM())
    res = configured_agent.translate("List teams in departments")
    assert res.status == "approved"
    assert res.is_read_only is True

    # Simulate plugging in a newly introspected Neo4j schema later
    custom_schema = GraphSchema(
        description="Custom test schema",
        nodes={"Guide": NodeSchema(description="Guide doc", properties=["title"])},
        relationships={},
    )
    configured_agent.update_schema(custom_schema)
    res_after = configured_agent.translate("Show guides")
    assert res_after.status == "approved"
    assert res_after.used_labels == ["Guide"]
