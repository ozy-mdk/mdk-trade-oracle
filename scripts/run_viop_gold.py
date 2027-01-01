#!/usr/bin/env python3
"""Standalone CLI runner for the Gold VIOP Two-Engine Decision System (5D/10D Swing + 11:30 Tactical)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from mdk_trading_oracle.core.db import PostgresManager  # noqa: E402
from mdk_trading_oracle.data.gold.viop_decision_engine import update_gold_viop_decisions  # noqa: E402


def main() -> None:
    db = PostgresManager()
    res = update_gold_viop_decisions(db)
    print(res)


if __name__ == "__main__":
    main()
