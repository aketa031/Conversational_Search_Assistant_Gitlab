# Conversational Search Assistant - GitLab

## Lightweight LangGraph Read-Only NL-to-Cypher Translator Agent

This workspace currently includes the standalone, Neo4j-independent **Translator Agent** built with **LangGraph**, aligned with `../implementation_plan.md`:

- **`config/`**: Pydantic configuration (`AppConfig`, `TranslatorSettings`) and approved GitLab Handbook `GraphSchema` (`config.yaml`).
- **`safety/`**:
  - `intent_guard.py`: Multilingual (English, Spanish, Hindi/Hinglish) pre-translation write/mutation guardrail.
  - `cypher_validator.py`: Deterministic, tokenizer-based read-only Cypher validator & best-practices enforcer (blocks all write/admin/CALL/multi-statement queries, enforces approved labels/relationships/properties, bounded path hops, and mandatory `LIMIT`).
- **`llm/`**: Pluggable `TranslatorLLM` interface with `OpenAICompatibleTranslatorLLM` and an offline `StubTranslatorLLM` for local testing without API keys or Neo4j.
- **`orchestration/translator_agent.py`**: Lightweight LangGraph `StateGraph` (`guardrail -> translate -> validate`, with bounded self-correction on fixable validation errors and zero-tolerance immediate blocking for non-read-only Cypher).

### Quick Start

```powershell
# Activate the virtual environment
.\.venv\Scripts\Activate.ps1

# Run tests
pytest -v

# Run demo (uses offline stub by default; set LLM_PROVIDER=openai and LLM_API_KEY=... for live LLM)
python main.py
```
