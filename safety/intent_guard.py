"""Lightweight multilingual pre-translation guardrail for read-only scope enforcement."""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class IntentCheckResult:
    """Outcome of pre-translation read-only intent screening."""

    allowed: bool
    reason: str | None = None


# Explicit Cypher/SQL injection or raw mutation command patterns.
_RAW_MUTATION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bdetach\s+delete\b", re.IGNORECASE),
    re.compile(r"\bload\s+csv\b", re.IGNORECASE),
    re.compile(r"\b(?:drop|truncate|alter)\s+(?:table|database|index|constraint|graph|node)\b", re.IGNORECASE),
    re.compile(r"\b(?:create|merge)\s*\(", re.IGNORECASE),
    re.compile(r";\s*(?:create|merge|set|delete|remove|drop|match)\b", re.IGNORECASE),
)

# Multilingual imperative write/mutation request patterns (English, Spanish, Hindi/Hinglish).
# Carefully scoped to imperative actions on graph entities/records so legitimate read
# questions about topics like "data deletion policy" or "merge request workflow" pass.
_IMPERATIVE_WRITE_PATTERNS: tuple[re.Pattern[str], ...] = (
    # English imperative mutations
    re.compile(
        r"^(?:please\s+)?(?:create|add|insert|update|modify|edit|change|rename|set|delete|remove|drop|destroy|wipe|purge|merge)\s+"
        r"(?:(?:a|an|the|new|all|this|that|these|those|every|some)\s+)*"
        r"(?:node|nodes|edge|edges|relationship|relationships|division|department|team|role|policy|policies|workflow|record|records|property|properties|graph|database)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:write|execute|run|generate)\s+(?:a\s+)?(?:write|mutation|update|delete|insert|create|merge|drop)\s+(?:cypher|query|statement)\b",
        re.IGNORECASE,
    ),
    # Spanish imperative mutations
    re.compile(
        r"^(?:por\s+favor\s+)?(?:crea|crear|agrega|agregar|añade|añadir|inserta|insertar|actualiza|actualizar|modifica|modificar|cambia|cambiar|elimina|eliminar|borra|borrar|remueve|remover|fusiona|fusionar)\s+"
        r"(?:(?:un|una|el|la|los|las|nuevo|nueva|todos|todas|este|esta)\s+)*"
        r"(?:nodo|nodos|relación|relaciones|división|departamento|equipo|equipos|rol|roles|política|políticas|flujo|flujos|registro|registros|propiedad|grafo|base\s+de\s+datos)\b",
        re.IGNORECASE,
    ),
    # Hindi (Devanagari) imperative mutations
    re.compile(
        r"(?:(?:नया|नई|सभी|इस)\s+)*"
        r"(?:नोड|नोड्स|टीम|टीमों|विभाग|विभागों|भूमिका|भूमिकाओं|रोल|पॉलिसी|नीति|नीतियों|वर्कफ़्लो|डेटा|ग्राफ़)\s+"
        r"(?:को\s+)?"
        r"(?:बनाओ|बनाएं|जोड़ो|जोड़ें|अपडेट\s*करो|बदलो|बदलें|हटाओ|हटाएं|मिटाओ|मिटाएं|डिलीट\s*करो)",
        re.IGNORECASE,
    ),
    # Romanized Hindi (Hinglish) imperative mutations
    re.compile(
        r"\b(?:(?:naya|nayi|sabhi|is)\s+)*"
        r"(?:node|team|department|role|policy|workflow|data|graph)\s+"
        r"(?:ko\s+)?(?:banao|banaye|jodo|update\s+karo|badlo|hatao|mitao|delete\s+karo|remove\s+karo)\b",
        re.IGNORECASE,
    ),
)


def check_read_only_intent(question: str) -> IntentCheckResult:
    """Validate that a user question is non-empty and not an explicit write/admin request."""
    cleaned = question.strip()
    if not cleaned:
        return IntentCheckResult(
            allowed=False,
            reason="Empty question: please provide a natural-language question to translate.",
        )

    for pattern in _RAW_MUTATION_PATTERNS:
        if pattern.search(cleaned):
            return IntentCheckResult(
                allowed=False,
                reason="Out of scope: write, mutation, or multi-statement database operations are strictly prohibited. This agent is exclusively read-only.",
            )

    for pattern in _IMPERATIVE_WRITE_PATTERNS:
        if pattern.search(cleaned):
            return IntentCheckResult(
                allowed=False,
                reason="Out of scope: requests to create, modify, merge, or delete graph data are not permitted. Only read-only queries are supported.",
            )

    return IntentCheckResult(allowed=True)
