"""Application and translator configuration loader."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field

from config.schema import GraphSchema

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent / "config.yaml"


class TranslatorSettings(BaseModel):
    """Safety and Cypher coding-practice settings for the Translator Agent."""

    enforce_read_only: bool = True
    default_limit: int = Field(default=25, ge=1, le=1000)
    max_limit: int = Field(default=100, ge=1, le=1000)
    max_hops: int = Field(default=4, ge=1, le=10)
    max_retries: int = Field(default=2, ge=0, le=5)
    require_limit: bool = True
    require_labeled_patterns: bool = True
    require_parameterized_literals: bool = False


class AppConfig(BaseModel):
    """Root configuration model."""

    translator: TranslatorSettings = Field(default_factory=TranslatorSettings)
    graph_schema: GraphSchema = Field(default_factory=GraphSchema.default_gitlab_handbook_schema)


def load_config(path: str | Path | None = None) -> AppConfig:
    """Load configuration from YAML, falling back to safe defaults if missing."""
    config_path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    if not config_path.exists():
        return AppConfig()

    raw: dict[str, Any] = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    return AppConfig.model_validate(raw)
