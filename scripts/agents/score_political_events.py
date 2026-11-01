#!/usr/bin/env python
"""Score each political calendar event's text with the LLM, so events carry a direction and not only a type.

Only the description is sent, with no date or market data. Writes config/political_events_scored.csv.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from mdk_trading_oracle.agents.news_classifier import LABEL_SCHEMA, TASK, build_user_prompt, validate_labels
from mdk_trading_oracle.agents.providers import get_provider, load_agents_config, read_prompt

CONFIG = Path(__file__).parents[2] / "config"
BATCH = 30


def main() -> None:
    events = pd.read_csv(CONFIG / "political_events.csv", dtype=str, keep_default_na=False)
    task = load_agents_config()["tasks"][TASK]
    provider = get_provider()
    model = provider.model_for_tier(task["model_tier"])
    system = read_prompt(task["prompt_file"]).replace("{schema_json}", json.dumps(LABEL_SCHEMA, separators=(",", ":")))
    rows = []
    for start in range(0, len(events), BATCH):
        batch = events.iloc[start:start + BATCH]
        result = provider.complete_json(system, build_user_prompt(batch["description"].tolist()), LABEL_SCHEMA, model, int(task["timeout_seconds"]))
        for label in validate_labels(result.data, len(batch)):
            e = batch.iloc[label.id]
            rows.append({
                "event_date": e["event_date"],
                "description": e["description"],
                "domestic_political_risk": label.domestic_political_risk,
                "domestic_political_relief": label.domestic_political_relief,
                "foreign_relations_tone": label.foreign_relations_tone,
                "foreign_counterpart": label.foreign_counterpart,
                "provider": provider.name,
                "model": model,
                "prompt_version": task["prompt_version"],
            })
    pd.DataFrame(rows).sort_values("event_date").to_csv(CONFIG / "political_events_scored.csv", index=False)
    print(f"Scored {len(rows)} events")


if __name__ == "__main__":
    main()
