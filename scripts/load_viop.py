#!/usr/bin/env python3
"""CLI runner for the BIST VIOP (Futures) Bronze & Silver Medallion pipeline.

Examples:
  # Full 2022-2026 VIOP Silver build + recent Bronze ticks (since 2026-10-01):
  .venv/bin/python scripts/load_viop.py

  # Specific symbols only:
  .venv/bin/python scripts/load_viop.py --symbols THYAO,YKBNK,XU030

  # Skip Bronze tick storage (Silver aggregations only):
  .venv/bin/python scripts/load_viop.py --no-bronze-ticks
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from mdk_trading_oracle.data.viop import ViopPipeline


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest BIST VIOP futures archives into Bronze and Silver layers.")
    parser.add_argument(
        "--symbols",
        type=str,
        default=None,
        help="Comma-separated underlying symbols to process (default: all 31 underlyings).",
    )
    parser.add_argument(
        "--bronze-ticks-since",
        type=str,
        default="2026-10-01",
        help="Store tick-level rows in bronze_viop_trades starting from this YYYY-MM-DD date (default: 2026-10-01).",
    )
    parser.add_argument(
        "--no-bronze-ticks",
        action="store_true",
        help="Skip tick-level bronze_viop_trades insertion (build Silver VIOP tables only).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=8,
        help="Number of parallel worker processes (default: 8).",
    )
    args = parser.parse_args()

    symbols = [s.strip().upper() for s in args.symbols.split(",") if s.strip()] if args.symbols else None
    since = None if args.no_bronze_ticks else args.bronze_ticks_since

    pipeline = ViopPipeline()
    res = pipeline.run(symbols=symbols, bronze_ticks_since=since, workers=args.workers)
    print(res)


if __name__ == "__main__":
    main()
