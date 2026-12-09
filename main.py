"""Quick standalone demo entrypoint for the Read-Only NL-to-Cypher Translator Agent."""

from __future__ import annotations

import json
import sys

from orchestration.translator_agent import CypherTranslatorAgent


def main() -> None:
    agent = CypherTranslatorAgent.from_config()
    if len(sys.argv) > 1:
        questions = [" ".join(sys.argv[1:])]
    else:
        questions = [
            "Which departments belong to the Engineering division?",
            "¿Qué equipos pertenecen a cada departamento?",
            "कौन सी भूमिका नीति की मालिक है?",
            "Delete all nodes in the graph",
        ]

    for q in questions:
        result = agent.translate(q)
        print(json.dumps(result.model_dump(), indent=2, ensure_ascii=False))
        print("-" * 60)


if __name__ == "__main__":
    main()
