#!/usr/bin/env python
"""Label stored headlines newest-first until none are left, for building LLM covariates.

Backfilled labels can carry hindsight (docs/AGENTIC_DECISIONS.md, D-009), so results that use them must say so.
Stops at the first provider failure, such as a usage limit, and can be re-run to continue.
"""

from __future__ import annotations

import sys

from mdk_trading_oracle.agents.news_classifier import run_shadow_labeling
from mdk_trading_oracle.agents.providers import ProviderError
from mdk_trading_oracle.core.db import PostgresManager


def main() -> None:
    db = PostgresManager()
    total = 0
    while True:
        try:
            result = run_shadow_labeling(db)
        except ProviderError as e:
            print(f"[STOPPED after {total} labels] {e}", file=sys.stderr)
            sys.exit(1)
        total += result["labeled"]
        print(f"Labeled {total} so far", flush=True)
        if result["labeled"] == 0:
            return


if __name__ == "__main__":
    main()
