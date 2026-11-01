#!/usr/bin/env python
"""Ask the LLM how each headline affects each sector, newest first, until none are left. Can be re-run to continue.

Backfilled scores can carry hindsight (docs/AGENTIC_DECISIONS.md, D-009). Writes silver_news_sector_impact.
"""

from __future__ import annotations

import json
import sys
from typing import Any

from pydantic import BaseModel, Field, ValidationError

from mdk_trading_oracle.agents.news_classifier import build_user_prompt
from mdk_trading_oracle.agents.providers import ProviderError, get_provider, load_agents_config, read_prompt
from mdk_trading_oracle.core.db import PostgresManager
from mdk_trading_oracle.data.bronze.news import now_trt

SECTORS = ("banks", "holdings", "aviation", "defense", "energy", "materials", "autos", "consumer", "telecom", "real_estate")
PROMPT_FILE = "config/agents/prompts/news_sector_impact_v1.md"
PROMPT_VERSION = "news_sector_impact_v1"
BATCH = 40
TIMEOUT_SECONDS = 300
DDL = f"""
CREATE TABLE IF NOT EXISTS silver_news_sector_impact (
    headline_id VARCHAR(32) NOT NULL,
    prompt_version VARCHAR(48) NOT NULL,
    provider VARCHAR(32) NOT NULL,
    model VARCHAR(64) NOT NULL,
    {", ".join(f"{s} DOUBLE PRECISION NOT NULL" for s in SECTORS)},
    labeled_at_trt TIMESTAMP NOT NULL,
    PRIMARY KEY (headline_id, prompt_version, provider, model)
);
"""


class SectorLabel(BaseModel):
    id: int
    banks: float = Field(ge=-1.0, le=1.0)
    holdings: float = Field(ge=-1.0, le=1.0)
    aviation: float = Field(ge=-1.0, le=1.0)
    defense: float = Field(ge=-1.0, le=1.0)
    energy: float = Field(ge=-1.0, le=1.0)
    materials: float = Field(ge=-1.0, le=1.0)
    autos: float = Field(ge=-1.0, le=1.0)
    consumer: float = Field(ge=-1.0, le=1.0)
    telecom: float = Field(ge=-1.0, le=1.0)
    real_estate: float = Field(ge=-1.0, le=1.0)


SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "items": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"id": {"type": "integer"}, **{s: {"type": "number", "minimum": -1, "maximum": 1} for s in SECTORS}},
                "required": ["id", *SECTORS],
                "additionalProperties": False,
            },
        }
    },
    "required": ["items"],
    "additionalProperties": False,
}


def main() -> None:
    db = PostgresManager()
    db.execute(DDL)
    provider = get_provider()
    model = provider.model_for_tier(load_agents_config()["tasks"]["news_classifier"]["model_tier"])
    system = read_prompt(PROMPT_FILE).replace("{schema_json}", json.dumps(SCHEMA, separators=(",", ":")))
    total = 0
    while True:
        batch = db.query_df(
            """
            SELECT h.headline_id, h.title FROM bronze_news_headlines h
            WHERE NOT EXISTS (
                SELECT 1 FROM silver_news_sector_impact l
                WHERE l.headline_id = h.headline_id AND l.prompt_version = %s AND l.provider = %s AND l.model = %s
            )
            ORDER BY h.published_at_trt DESC, h.headline_id LIMIT %s
            """,
            [PROMPT_VERSION, provider.name, model, BATCH],
        )
        if batch.empty:
            print(f"Done, {total} labeled")
            return
        try:
            result = provider.complete_json(system, build_user_prompt(batch["title"].tolist()), SCHEMA, model, TIMEOUT_SECONDS)
            labels = [SectorLabel(**item) for item in result.data.get("items", [])]
            if sorted(x.id for x in labels) != list(range(len(batch))):
                raise ProviderError("Expected one label per headline")
        except (ProviderError, TypeError, ValidationError) as e:
            print(f"[STOPPED after {total}] {e}", file=sys.stderr)
            sys.exit(1)
        ids = batch["headline_id"].tolist()
        for label in labels:
            db.execute(
                f"""
                INSERT INTO silver_news_sector_impact (headline_id, prompt_version, provider, model, {", ".join(SECTORS)}, labeled_at_trt)
                VALUES (%s, %s, %s, %s, {", ".join(["%s"] * len(SECTORS))}, %s) ON CONFLICT DO NOTHING
                """,
                [ids[label.id], PROMPT_VERSION, provider.name, model, *[getattr(label, s) for s in SECTORS], now_trt()],
            )
        total += len(labels)
        print(f"Labeled {total}", flush=True)


if __name__ == "__main__":
    main()
