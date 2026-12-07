"""Offline deterministic stub LLM for unit tests and Neo4j-free local verification."""

from __future__ import annotations

import re
from collections.abc import Sequence

from config.schema import GraphSchema
from config.settings import TranslatorSettings
from llm.base import CypherTranslationOutput, TranslatorLLM


def _detect_language(text: str) -> str:
    """Lightweight heuristic language detector for EN / ES / HI offline stubbing."""
    if any("\u0900" <= ch <= "\u097F" for ch in text):
        return "hi"
    lower = text.lower()
    hinglish_markers = ("kaun", "kya", "sabhi", "dikhao", "batao", "niti", "karta", "hai")
    if any(re.search(rf"\b{m}\b", lower) for m in hinglish_markers):
        return "hi"
    spanish_markers = (
        "qué",
        "cuál",
        "cuáles",
        "política",
        "políticas",
        "equipo",
        "equipos",
        "departamento",
        "división",
        "rol",
        "muestra",
        "lista",
        "quién",
        "pertenecen",
    )
    if any(re.search(rf"\b{re.escape(marker)}\b", lower) for marker in spanish_markers) or "¿" in text:
        return "es"
    return "en"


class StubTranslatorLLM(TranslatorLLM):
    """Deterministic multilingual NL-to-Cypher stub requiring no external API or Neo4j DB."""

    def __init__(self, canned_responses: Sequence[CypherTranslationOutput] | None = None) -> None:
        self._canned = list(canned_responses) if canned_responses else []

    def translate_nl_to_cypher(
        self,
        *,
        question: str,
        schema: GraphSchema,
        settings: TranslatorSettings,
        validation_feedback: list[str] | None = None,
    ) -> CypherTranslationOutput:
        if self._canned:
            return self._canned.pop(0)

        lang = _detect_language(question)
        lower = question.lower()
        limit = min(settings.default_limit, settings.max_limit)

        # Scope check: refuse obvious out-of-scope domains in stub mode
        out_of_scope_terms = ("weather", "clima", "मौसम", "bitcoin", "stock price", "recipe")
        if any(term in lower for term in out_of_scope_terms):
            return CypherTranslationOutput(
                is_translatable=False,
                detected_language=lang,
                cypher=None,
                parameters={},
                explanation="",
                refusal_reason="Out of scope: the question does not map to the approved GitLab Handbook graph schema.",
            )

        # Pattern 1: Division -> Departments (EN / ES / HI)
        if any(k in lower for k in ("department", "departamento", "departamentos", "विभाग")) and any(
            k in lower for k in ("division", "división", "डिवीजन", "engineering", "product")
        ):
            div_match = re.search(r"\b(engineering|product|sales|marketing|finance|security)\b", lower)
            if div_match:
                return CypherTranslationOutput(
                    is_translatable=True,
                    detected_language=lang,
                    cypher=(
                        "MATCH (d:Division)-[:HAS_DEPARTMENT]->(dept:Department)\n"
                        "WHERE toLower(d.name) = toLower($division_name)\n"
                        "RETURN DISTINCT dept.name AS departmentName, dept.handbook_url AS handbookUrl\n"
                        "ORDER BY departmentName ASC\n"
                        f"LIMIT {limit}"
                    ),
                    parameters={"division_name": div_match.group(1).title()},
                    explanation="Lists departments belonging to the specified division.",
                )
            return CypherTranslationOutput(
                is_translatable=True,
                detected_language=lang,
                cypher=(
                    "MATCH (d:Division)-[:HAS_DEPARTMENT]->(dept:Department)\n"
                    "RETURN DISTINCT d.name AS divisionName, dept.name AS departmentName, dept.handbook_url AS handbookUrl\n"
                    "ORDER BY divisionName ASC, departmentName ASC\n"
                    f"LIMIT {limit}"
                ),
                parameters={},
                explanation="Lists divisions and their departments.",
            )

        # Pattern 2: Role -> Policy ownership / approval (EN / ES / HI)
        if any(k in lower for k in ("approval", "aprobación", "अनुमोदन", "मंजूरी")):
            return CypherTranslationOutput(
                is_translatable=True,
                detected_language=lang,
                cypher=(
                    "MATCH (p:Policy)-[rel:REQUIRES_APPROVAL_FROM]->(approver:Role)\n"
                    "RETURN DISTINCT p.title AS policyTitle, rel.stage AS approvalStage, approver.title AS approverRole\n"
                    "ORDER BY policyTitle ASC\n"
                    f"LIMIT {limit}"
                ),
                parameters={},
                explanation="Lists policies and the roles from which they require approval.",
            )

        if any(k in lower for k in ("policy", "policies", "política", "políticas", "नीति", "पॉलिसी")) and any(
            k in lower for k in ("role", "owner", "owns", "rol", "dueño", "भूमिका", "रोल", "कौन", "quién")
        ):
            return CypherTranslationOutput(
                is_translatable=True,
                detected_language=lang,
                cypher=(
                    "MATCH (r:Role)-[:OWNS_POLICY]->(p:Policy)\n"
                    "RETURN DISTINCT r.title AS roleTitle, p.title AS policyTitle, p.status AS status, p.handbook_url AS handbookUrl\n"
                    "ORDER BY roleTitle ASC, policyTitle ASC\n"
                    f"LIMIT {limit}"
                ),
                parameters={},
                explanation="Lists roles and the Handbook policies they own.",
            )

        # Pattern 3: Teams within a Department (EN / ES / HI)
        if any(k in lower for k in ("team", "teams", "equipo", "equipos", "टीम", "टीमें")):
            return CypherTranslationOutput(
                is_translatable=True,
                detected_language=lang,
                cypher=(
                    "MATCH (dept:Department)-[:CONTAINS_TEAM]->(t:Team)\n"
                    "RETURN DISTINCT dept.name AS departmentName, t.name AS teamName, t.handbook_url AS handbookUrl\n"
                    "ORDER BY departmentName ASC, teamName ASC\n"
                    f"LIMIT {limit}"
                ),
                parameters={},
                explanation="Lists departments and their constituent teams.",
            )

        # Pattern 4: Workflows (EN / ES / HI)
        if any(k in lower for k in ("workflow", "workflows", "flujo", "वर्कफ़्लो")):
            return CypherTranslationOutput(
                is_translatable=True,
                detected_language=lang,
                cypher=(
                    "MATCH (owner:Role)-[:OWNS_WORKFLOW]->(w:Workflow)\n"
                    "RETURN DISTINCT w.name AS workflowName, w.category AS category, owner.title AS ownerRole, w.handbook_url AS handbookUrl\n"
                    "ORDER BY workflowName ASC\n"
                    f"LIMIT {limit}"
                ),
                parameters={},
                explanation="Lists workflows and their owning roles.",
            )

        # Default fallback over Policy nodes (schema-grounded read-only query)
        if "Policy" in schema.nodes:
            return CypherTranslationOutput(
                is_translatable=True,
                detected_language=lang,
                cypher=(
                    "MATCH (p:Policy)\n"
                    "RETURN p.title AS policyTitle, p.category AS category, p.status AS status, p.handbook_url AS handbookUrl\n"
                    "ORDER BY policyTitle ASC\n"
                    f"LIMIT {limit}"
                ),
                parameters={},
                explanation="Lists approved Handbook policies.",
            )

        first_label = next(iter(schema.nodes))
        return CypherTranslationOutput(
            is_translatable=True,
            detected_language=lang,
            cypher=f"MATCH (n:{first_label})\nRETURN n\nLIMIT {limit}",
            parameters={},
            explanation=f"Lists {first_label} nodes from the approved schema.",
        )
