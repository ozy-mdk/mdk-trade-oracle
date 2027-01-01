"""BIST VIOP (Futures) Bronze & Silver Medallion Lakehouse Pipeline.

Processes monthly VIOP tick archives (`BIST30-viop.zip`, `viop2.zip`, or extracted `.csv.zip`/`.csv` files)
into dedicated VIOP Bronze & Silver tables, completely isolated from Spot equity tables:

- `bronze_viop_trades`: Recent/selected tick-level futures executions (TimescaleDB hypertable)
- `bronze_viop_ingestion_log`: Processed archive member tracking
- `silver_viop_daily_summary`: Underlying x Date regular/evening/pre-open prices, basis vs Spot & TCMB,
  rollover dynamics, and unhedged directional institutional flows
- `silver_viop_daily_broker_summary`: Underlying x Broker x Date regular & evening flows + Spot/VIOP
  cash-and-carry arbitrage decomposition (`hedge_ratio`, `combined_directional_flow_tl`)
- `silver_viop_xu030_macro_daily`: `F_XU030` vs BIST 30 aggregate Spot macro table (BofA macro hedge ratio,
  index basis, evening session return, pre-open drift)
"""

from __future__ import annotations

import calendar
import io
import os
import re
import zipfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import date, datetime
from pathlib import Path
from typing import Any, Optional

import polars as pl

from mdk_trading_oracle.core.config import get_settings
from mdk_trading_oracle.core.db import PostgresManager
from mdk_trading_oracle.core.logger import get_logger
from mdk_trading_oracle.data.bronze.viop_schema import initialize_bronze_viop_schema
from mdk_trading_oracle.data.silver.viop_schema import initialize_silver_viop_schema

logger = get_logger("mdk_oracle.data.viop.pipeline")

# Standard BIST VIOP contract multipliers
XU030_MULTIPLIER = 10.0
SSF_MULTIPLIER = 100.0

# Canonical ticker aliases (pre-rename -> current BIST 30 ticker)
CANONICAL_ALIAS = {
    "KOZAA": "TRMET",
    "KOZAL": "TRALT",
}

BIG5_BROKERS = ("IYM", "YKR", "AKM", "GRM")
KAMU_BROKERS = ("ZRY", "VKY", "HLY")

_CONTRACT_RE = re.compile(r"^F_(XU030|[A-Z0-9]+?)(\d{2})(\d{2})(?:[A-Z0-9]*)?$")


def last_weekday_of_month(year: int, month: int) -> date:
    """Return the last Mon-Fri business day of (year, month) — standard BIST VIOP expiry convention."""
    last_day = calendar.monthrange(year, month)[1]
    d = date(year, month, last_day)
    while d.weekday() >= 5:  # Saturday=5, Sunday=6
        d = date(year, month, d.day - 1)
    return d


def parse_viop_contract(contract_symbol: str, fallback_underlying: Optional[str] = None) -> dict[str, Any]:
    """Parse a BIST VIOP contract symbol (e.g. `F_THYAO1226`, `F_XU0301226`) into metadata."""
    sym = (contract_symbol or "").strip().upper()
    m = _CONTRACT_RE.match(sym)
    if m:
        raw_underlying = m.group(1)
        mm = int(m.group(2))
        yy = int(m.group(3))
        year = 2000 + yy
        underlying = CANONICAL_ALIAS.get(raw_underlying, raw_underlying)
        if 1 <= mm <= 12:
            exp_ym = f"{year:04d}-{mm:02d}"
            exp_date = last_weekday_of_month(year, mm)
        else:
            exp_ym = None
            exp_date = None
    else:
        underlying = CANONICAL_ALIAS.get((fallback_underlying or sym).upper(), (fallback_underlying or sym).upper())
        exp_ym = None
        exp_date = None

    is_index = underlying == "XU030"
    multiplier = XU030_MULTIPLIER if is_index else SSF_MULTIPLIER
    return {
        "contract_symbol": sym,
        "underlying_symbol": underlying,
        "expiry_year_month": exp_ym,
        "expiry_date": exp_date,
        "is_index_future": is_index,
        "contract_multiplier": multiplier,
    }


def compute_hedge_ratio(spot_net_tl: float, viop_net_tl: float) -> float:
    """Return [0, 1] hedge overlap when Spot and VIOP flows have opposite signs; 0 if same direction."""
    if spot_net_tl == 0.0 or viop_net_tl == 0.0:
        return 0.0
    if (spot_net_tl > 0 and viop_net_tl > 0) or (spot_net_tl < 0 and viop_net_tl < 0):
        return 0.0
    a, b = abs(spot_net_tl), abs(viop_net_tl)
    return float(min(a, b) / max(a, b))


def _read_inner_csv_bytes(outer_zip_path: Path, inner_member: str) -> bytes:
    """Read raw CSV bytes from a nested `.csv.zip` (or plain `.csv`) inside an outer zip archive."""
    with zipfile.ZipFile(outer_zip_path) as outer:
        raw = outer.read(inner_member)
    if inner_member.endswith(".zip"):
        with zipfile.ZipFile(io.BytesIO(raw)) as inner:
            csv_names = [n for n in inner.namelist() if n.endswith(".csv") and not n.startswith("__MACOSX")]
            if not csv_names:
                return b""
            return inner.read(csv_names[0])
    return raw


def _process_underlying_worker(
    underlying: str,
    sources: list[tuple[str, str]],
    bronze_ticks_since: Optional[str],
) -> dict[str, Any]:
    """Process all monthly VIOP files for a single underlying in a worker process.

    Returns compact Polars DataFrames (serialized via IPC bytes or directly) for:
    - daily_rows: `silver_viop_daily_summary` base metrics
    - broker_rows: `silver_viop_daily_broker_summary` base metrics
    - log_rows: `bronze_viop_ingestion_log` entries
    - bronze_ticks: optional recent ticks (`timestamp >= bronze_ticks_since`) for `bronze_viop_trades`
    """
    os.environ["POLARS_MAX_THREADS"] = "2"
    canon_underlying = CANONICAL_ALIAS.get(underlying.upper(), underlying.upper())
    is_index = canon_underlying == "XU030"
    multiplier = XU030_MULTIPLIER if is_index else SSF_MULTIPLIER
    since_dt = date.fromisoformat(bronze_ticks_since) if bronze_ticks_since else None

    daily_parts: list[pl.DataFrame] = []
    broker_parts: list[pl.DataFrame] = []
    bronze_parts: list[pl.DataFrame] = []
    log_rows: list[dict[str, Any]] = []

    for outer_zip_str, inner_member in sorted(sources):
        outer_path = Path(outer_zip_str)
        source_key = f"{outer_path.name}::{inner_member}"
        ym_match = re.search(r"(\d{4})-(\d{2})", inner_member)
        year_month = f"{ym_match.group(1)}-{ym_match.group(2)}" if ym_match else "unknown"

        raw_bytes = _read_inner_csv_bytes(outer_path, inner_member)
        if not raw_bytes:
            continue

        df = pl.read_csv(
            io.BytesIO(raw_bytes),
            schema_overrides={
                "symbol": pl.Utf8,
                "bidask": pl.Utf8,
                "buyer": pl.Utf8,
                "seller": pl.Utf8,
                "price": pl.Float64,
                "quantity": pl.Float64,
                "signal_time_text": pl.Utf8,
            },
            ignore_errors=True,
        )
        if df.is_empty():
            continue

        ts = (
            pl.col("signal_time_text")
            .str.to_datetime(format="%Y-%m-%dT%H:%M:%S%.f%z", time_zone="Europe/Istanbul", strict=False)
            .dt.replace_time_zone(None)
            .cast(pl.Datetime("us"))
        )

        df = df.select([
            pl.col("symbol").str.strip_chars().alias("contract_symbol"),
            ts.alias("timestamp"),
            pl.col("price").cast(pl.Float64).alias("price"),
            pl.col("quantity").cast(pl.Float64).alias("contracts"),
            pl.col("buyer").str.strip_chars().alias("buyer_broker_id"),
            pl.col("seller").str.strip_chars().alias("seller_broker_id"),
        ]).filter(
            pl.col("contract_symbol").is_not_null()
            & (pl.col("price") > 0)
            & (pl.col("contracts") > 0)
            & pl.col("timestamp").is_not_null()
        ).with_columns([
            pl.col("timestamp").dt.date().alias("trade_date"),
            pl.col("timestamp").dt.time().alias("trade_time"),
            (pl.col("price") * pl.col("contracts") * pl.lit(multiplier)).alias("notional_tl"),
        ]).with_columns([
            (pl.col("trade_time") >= pl.time(19, 0, 0)).alias("is_evening"),
            (pl.col("trade_time") < pl.time(18, 30, 0)).alias("is_regular"),
            (pl.col("trade_time") < pl.time(9, 55, 0)).alias("is_preopen"),
            ((pl.col("trade_time") >= pl.time(18, 10, 0)) & (pl.col("trade_time") < pl.time(18, 30, 0))).alias("is_post_spot"),
        ])

        if df.is_empty():
            continue

        row_count = df.height
        ingested_ticks = False

        # Optionally collect recent ticks for bronze_viop_trades
        if since_dt is not None:
            recent = df.filter(pl.col("trade_date") >= since_dt)
            if not recent.is_empty():
                # Map expiry_year_month per unique contract
                uniq_contracts = recent["contract_symbol"].unique().to_list()
                exp_map = {c: parse_viop_contract(c, canon_underlying)["expiry_year_month"] for c in uniq_contracts}
                trade_id_expr = (
                    pl.col("contract_symbol").fill_null("") + pl.lit("_")
                    + pl.col("timestamp").cast(pl.Utf8).fill_null("") + pl.lit("_")
                    + pl.col("price").cast(pl.Utf8).fill_null("") + pl.lit("_")
                    + pl.col("contracts").cast(pl.Utf8).fill_null("") + pl.lit("_")
                    + pl.col("buyer_broker_id").fill_null("") + pl.lit("_")
                    + pl.col("seller_broker_id").fill_null("")
                ).hash().cast(pl.Utf8)
                bronze_parts.append(
                    recent.select([
                        trade_id_expr.alias("trade_id"),
                        pl.col("timestamp"),
                        pl.col("contract_symbol"),
                        pl.lit(canon_underlying).alias("underlying_symbol"),
                        pl.col("contract_symbol").replace(exp_map, default=None).alias("expiry_year_month"),
                        pl.lit(multiplier).alias("contract_multiplier"),
                        pl.col("price"),
                        pl.col("contracts"),
                        pl.col("notional_tl"),
                        pl.col("buyer_broker_id"),
                        pl.col("seller_broker_id"),
                        pl.col("is_evening").alias("is_evening_session"),
                        pl.lit(source_key).alias("raw_source"),
                    ])
                )
                ingested_ticks = True

        log_rows.append({
            "source_key": source_key,
            "underlying_symbol": canon_underlying,
            "year_month": year_month,
            "rows_processed": row_count,
            "ingested_bronze_ticks": ingested_ticks,
        })

        # --- 1. Daily Summary per trade_date ---
        reg_df = df.filter(pl.col("is_regular"))
        if reg_df.is_empty():
            continue

        # Identify front contract per trade_date (highest regular-session contract volume)
        contract_vols = (
            reg_df.group_by(["trade_date", "contract_symbol"])
            .agg([
                pl.col("contracts").sum().alias("c_contracts"),
                pl.col("notional_tl").sum().alias("c_notional"),
            ])
            .sort(["trade_date", "c_contracts"], descending=[False, True])
        )
        front_contracts = (
            contract_vols.group_by("trade_date")
            .first()
            .select([
                pl.col("trade_date"),
                pl.col("contract_symbol").alias("front_contract_symbol"),
                pl.col("c_contracts").alias("reg_front_contracts"),
            ])
        )

        # Totals across all contracts in regular session
        reg_totals = (
            reg_df.group_by("trade_date")
            .agg([
                pl.col("contracts").sum().alias("reg_total_contracts"),
                pl.col("notional_tl").sum().alias("reg_total_notional_tl"),
                pl.len().cast(pl.Int64).alias("reg_trade_count"),
            ])
        )

        # Front-contract regular session OHLCV & VWAP + post-spot close + pre-open
        reg_front = reg_df.join(
            front_contracts.select(["trade_date", "front_contract_symbol"]),
            left_on=["trade_date", "contract_symbol"],
            right_on=["trade_date", "front_contract_symbol"],
            how="inner",
        )
        reg_ohlc = (
            reg_front.sort("timestamp")
            .group_by("trade_date")
            .agg([
                pl.col("price").first().alias("reg_open_price"),
                pl.col("price").max().alias("reg_high_price"),
                pl.col("price").min().alias("reg_low_price"),
                pl.col("price").last().alias("reg_close_price"),
                ((pl.col("price") * pl.col("contracts")).sum() / pl.col("contracts").sum()).alias("reg_vwap"),
                pl.col("price").filter(pl.col("is_post_spot")).last().alias("post_spot_close_price"),
                pl.col("price").filter(pl.col("is_preopen")).last().alias("preopen_close_price"),
                pl.col("contracts").filter(pl.col("is_preopen")).sum().alias("preopen_contracts"),
                pl.col("notional_tl").filter(pl.col("is_preopen")).sum().alias("preopen_notional_tl"),
            ])
        )

        # Evening session (>= 19:00 TRT) on front contract (strictly isolated!)
        eve_df = df.filter(pl.col("is_evening"))
        if not eve_df.is_empty():
            eve_front = eve_df.join(
                front_contracts.select(["trade_date", "front_contract_symbol"]),
                left_on=["trade_date", "contract_symbol"],
                right_on=["trade_date", "front_contract_symbol"],
                how="inner",
            )
            eve_ohlc = (
                eve_front.sort("timestamp")
                .group_by("trade_date")
                .agg([
                    pl.col("price").first().alias("eve_open_price"),
                    pl.col("price").max().alias("eve_high_price"),
                    pl.col("price").min().alias("eve_low_price"),
                    pl.col("price").last().alias("eve_close_price"),
                    ((pl.col("price") * pl.col("contracts")).sum() / pl.col("contracts").sum()).alias("eve_vwap"),
                    pl.col("contracts").sum().alias("eve_contracts"),
                    pl.col("notional_tl").sum().alias("eve_notional_tl"),
                    pl.len().cast(pl.Int64).alias("eve_trade_count"),
                ])
            )
        else:
            eve_ohlc = pl.DataFrame(
                schema={
                    "trade_date": pl.Date,
                    "eve_open_price": pl.Float64,
                    "eve_high_price": pl.Float64,
                    "eve_low_price": pl.Float64,
                    "eve_close_price": pl.Float64,
                    "eve_vwap": pl.Float64,
                    "eve_contracts": pl.Float64,
                    "eve_notional_tl": pl.Float64,
                    "eve_trade_count": pl.Int64,
                }
            )

        day_df = (
            front_contracts
            .join(reg_totals, on="trade_date", how="left")
            .join(reg_ohlc, on="trade_date", how="left")
            .join(eve_ohlc, on="trade_date", how="left")
        )

        # Parse expiry_date and days_to_expiry for each trade_date's front contract
        front_syms = day_df["front_contract_symbol"].unique().to_list()
        exp_date_map = {c: parse_viop_contract(c, canon_underlying)["expiry_date"] for c in front_syms}
        day_df = day_df.with_columns([
            pl.lit(canon_underlying).alias("underlying_symbol"),
            pl.lit(is_index).alias("is_index_future"),
            pl.lit(multiplier).alias("contract_multiplier"),
            pl.col("front_contract_symbol").replace_strict(exp_date_map, default=None, return_dtype=pl.Date).alias("front_expiry_date"),
            ((pl.col("reg_total_contracts") - pl.col("reg_front_contracts")) / pl.col("reg_total_contracts")).alias("roll_ratio"),
            ((pl.col("eve_close_price") - pl.col("reg_close_price")) / pl.col("reg_close_price") * 100.0).alias("eve_return_pct"),
        ]).with_columns([
            (pl.col("front_expiry_date") - pl.col("trade_date")).dt.total_days().cast(pl.Int32).clip(lower_bound=0).alias("days_to_expiry"),
        ])

        daily_parts.append(day_df)

        # --- 2. Daily Broker Summary (Regular + Evening, across all expiries of this underlying) ---
        reg_buys = (
            reg_df.filter(pl.col("buyer_broker_id").is_not_null() & (pl.col("buyer_broker_id") != ""))
            .group_by(["trade_date", "buyer_broker_id"])
            .agg([
                pl.col("contracts").sum().alias("reg_buy_contracts"),
                pl.col("notional_tl").sum().alias("reg_buy_notional_tl"),
                pl.len().cast(pl.Int64).alias("reg_buy_trades"),
            ])
            .rename({"buyer_broker_id": "broker_id"})
        )
        reg_sells = (
            reg_df.filter(pl.col("seller_broker_id").is_not_null() & (pl.col("seller_broker_id") != ""))
            .group_by(["trade_date", "seller_broker_id"])
            .agg([
                pl.col("contracts").sum().alias("reg_sell_contracts"),
                pl.col("notional_tl").sum().alias("reg_sell_notional_tl"),
                pl.len().cast(pl.Int64).alias("reg_sell_trades"),
            ])
            .rename({"seller_broker_id": "broker_id"})
        )
        brk_reg = reg_buys.join(reg_sells, on=["trade_date", "broker_id"], how="full", coalesce=True).with_columns([
            pl.col("reg_buy_contracts").fill_null(0.0),
            pl.col("reg_sell_contracts").fill_null(0.0),
            pl.col("reg_buy_notional_tl").fill_null(0.0),
            pl.col("reg_sell_notional_tl").fill_null(0.0),
            pl.col("reg_buy_trades").fill_null(0),
            pl.col("reg_sell_trades").fill_null(0),
        ]).with_columns([
            (pl.col("reg_buy_contracts") - pl.col("reg_sell_contracts")).alias("reg_net_contracts"),
            (pl.col("reg_buy_notional_tl") - pl.col("reg_sell_notional_tl")).alias("reg_net_notional_tl"),
            (pl.col("reg_buy_notional_tl") + pl.col("reg_sell_notional_tl")).alias("reg_total_notional_tl"),
            (pl.col("reg_buy_trades") + pl.col("reg_sell_trades")).alias("reg_trade_count"),
        ]).drop(["reg_buy_trades", "reg_sell_trades"])

        if not eve_df.is_empty():
            eve_buys = (
                eve_df.filter(pl.col("buyer_broker_id").is_not_null() & (pl.col("buyer_broker_id") != ""))
                .group_by(["trade_date", "buyer_broker_id"])
                .agg([
                    pl.col("contracts").sum().alias("eve_buy_contracts"),
                    pl.col("notional_tl").sum().alias("eve_buy_notional_tl"),
                ])
                .rename({"buyer_broker_id": "broker_id"})
            )
            eve_sells = (
                eve_df.filter(pl.col("seller_broker_id").is_not_null() & (pl.col("seller_broker_id") != ""))
                .group_by(["trade_date", "seller_broker_id"])
                .agg([
                    pl.col("contracts").sum().alias("eve_sell_contracts"),
                    pl.col("notional_tl").sum().alias("eve_sell_notional_tl"),
                ])
                .rename({"seller_broker_id": "broker_id"})
            )
            brk_eve = eve_buys.join(eve_sells, on=["trade_date", "broker_id"], how="full", coalesce=True).with_columns([
                pl.col("eve_buy_contracts").fill_null(0.0),
                pl.col("eve_sell_contracts").fill_null(0.0),
                pl.col("eve_buy_notional_tl").fill_null(0.0),
                pl.col("eve_sell_notional_tl").fill_null(0.0),
            ]).with_columns([
                (pl.col("eve_buy_contracts") - pl.col("eve_sell_contracts")).alias("eve_net_contracts"),
                (pl.col("eve_buy_notional_tl") - pl.col("eve_sell_notional_tl")).alias("eve_net_notional_tl"),
            ]).drop(["eve_buy_notional_tl", "eve_sell_notional_tl"])

            brk_df = brk_reg.join(brk_eve, on=["trade_date", "broker_id"], how="full", coalesce=True).with_columns([
                pl.col("reg_buy_contracts").fill_null(0.0),
                pl.col("reg_sell_contracts").fill_null(0.0),
                pl.col("reg_net_contracts").fill_null(0.0),
                pl.col("reg_buy_notional_tl").fill_null(0.0),
                pl.col("reg_sell_notional_tl").fill_null(0.0),
                pl.col("reg_net_notional_tl").fill_null(0.0),
                pl.col("reg_total_notional_tl").fill_null(0.0),
                pl.col("reg_trade_count").fill_null(0),
                pl.col("eve_buy_contracts").fill_null(0.0),
                pl.col("eve_sell_contracts").fill_null(0.0),
                pl.col("eve_net_contracts").fill_null(0.0),
                pl.col("eve_net_notional_tl").fill_null(0.0),
            ])
        else:
            brk_df = brk_reg.with_columns([
                pl.lit(0.0).alias("eve_buy_contracts"),
                pl.lit(0.0).alias("eve_sell_contracts"),
                pl.lit(0.0).alias("eve_net_contracts"),
                pl.lit(0.0).alias("eve_net_notional_tl"),
            ])

        brk_df = brk_df.with_columns(pl.lit(canon_underlying).alias("underlying_symbol"))
        broker_parts.append(brk_df)

    daily_out = pl.concat(daily_parts, how="vertical_relaxed") if daily_parts else pl.DataFrame()
    broker_out = pl.concat(broker_parts, how="vertical_relaxed") if broker_parts else pl.DataFrame()
    bronze_out = pl.concat(bronze_parts, how="vertical_relaxed") if bronze_parts else pl.DataFrame()

    # Deduplicate by trade_date if any month archive overlapped (keep last)
    if not daily_out.is_empty():
        daily_out = daily_out.unique(subset=["trade_date", "underlying_symbol"], keep="last").sort("trade_date")
    if not broker_out.is_empty():
        broker_out = broker_out.unique(subset=["trade_date", "underlying_symbol", "broker_id"], keep="last")

    return {
        "underlying": canon_underlying,
        "daily": daily_out,
        "broker": broker_out,
        "bronze": bronze_out,
        "logs": log_rows,
    }


class ViopPipeline:
    """Orchestrates VIOP Bronze tick ingestion and Silver daily/broker/macro transformations."""

    def __init__(self, db: Optional[PostgresManager] = None):
        self.db = db or PostgresManager()
        self.settings = get_settings()

    def discover_viop_archives(self) -> dict[str, list[tuple[str, str]]]:
        """Discover all inner `.csv.zip` VIOP files grouped by canonical underlying symbol."""
        raw_dir = self.settings.raw_data_dir
        archive_candidates = [
            raw_dir / "mdk_december_26_part2" / "transfer-01a24fd4" / "BIST30-viop.zip",
            raw_dir / "mdk_december_26_part3" / "transfer-01a2692f" / "viop2.zip",
        ]
        # Also discover any future viop*.zip files under 00_raw_data/viop/
        viop_dir = raw_dir / "viop"
        if viop_dir.exists():
            archive_candidates.extend(sorted(viop_dir.rglob("*.zip")))

        by_underlying: dict[str, list[tuple[str, str]]] = {}
        seen_archives: set[Path] = set()
        for zp in archive_candidates:
            if not zp.exists() or zp.resolve() in seen_archives:
                continue
            seen_archives.add(zp.resolve())
            with zipfile.ZipFile(zp) as zf:
                for name in zf.namelist():
                    if name.startswith("__MACOSX") or name.endswith("/") or name.endswith(".DS_Store"):
                        continue
                    if not (name.endswith(".csv.zip") or name.endswith(".csv")):
                        continue
                    parts = name.split("/")
                    if len(parts) >= 3:
                        raw_sym = parts[1].upper()
                        canon = CANONICAL_ALIAS.get(raw_sym, raw_sym)
                        by_underlying.setdefault(canon, []).append((zp.as_posix(), name))

        return by_underlying

    def run(
        self,
        symbols: Optional[list[str]] = None,
        bronze_ticks_since: Optional[str] = "2026-10-01",
        workers: int = 8,
    ) -> dict[str, Any]:
        """Run full Phase 1 VIOP Bronze + Silver ingestion and SQL Spot/Macro enrichment."""
        t0 = datetime.now()
        initialize_bronze_viop_schema(self.db)
        initialize_silver_viop_schema(self.db)

        by_underlying = self.discover_viop_archives()
        if symbols:
            wanted = {CANONICAL_ALIAS.get(s.upper(), s.upper()) for s in symbols}
            by_underlying = {k: v for k, v in by_underlying.items() if k in wanted}

        total_files = sum(len(v) for v in by_underlying.values())
        logger.info(
            f"VIOP Pipeline: discovered {total_files} monthly files across {len(by_underlying)} underlyings "
            f"(bronze_ticks_since={bronze_ticks_since}, workers={workers})."
        )

        daily_frames: list[pl.DataFrame] = []
        broker_frames: list[pl.DataFrame] = []
        log_records: list[dict[str, Any]] = []
        bronze_tick_total = 0

        conn = self.db.get_connection()

        # Clear recent bronze_viop_trades window before re-loading if bronze_ticks_since is set
        if bronze_ticks_since:
            if symbols:
                sym_in = ", ".join(f"'{s}'" for s in sorted(by_underlying.keys()))
                conn.execute(
                    f"DELETE FROM bronze_viop_trades WHERE timestamp >= '{bronze_ticks_since}' "
                    f"AND underlying_symbol IN ({sym_in});"
                )
            else:
                conn.execute(f"DELETE FROM bronze_viop_trades WHERE timestamp >= '{bronze_ticks_since}';")

        with ProcessPoolExecutor(max_workers=workers) as ex:
            futures = {
                ex.submit(_process_underlying_worker, sym, srcs, bronze_ticks_since): sym
                for sym, srcs in sorted(by_underlying.items())
            }
            for idx, fut in enumerate(as_completed(futures), 1):
                res = fut.result()
                sym = res["underlying"]
                if not res["daily"].is_empty():
                    daily_frames.append(res["daily"])
                if not res["broker"].is_empty():
                    broker_frames.append(res["broker"])
                log_records.extend(res["logs"])
                if not res["bronze"].is_empty():
                    n_ticks = self.db.copy_df_to_table(res["bronze"], "bronze_viop_trades")
                    bronze_tick_total += n_ticks
                logger.info(
                    f"  [{idx}/{len(by_underlying)}] {sym}: "
                    f"{res['daily'].height} days, {res['broker'].height:,} broker-days, "
                    f"{res['bronze'].height:,} bronze ticks"
                )

        if not daily_frames:
            logger.warning("No VIOP data processed.")
            return {"status": "empty"}

        all_daily = pl.concat(daily_frames, how="vertical_relaxed")
        all_broker = pl.concat(broker_frames, how="vertical_relaxed")

        # Write ingestion logs
        if log_records:
            log_df = pl.DataFrame(log_records)
            conn.execute("DROP TABLE IF EXISTS _tmp_viop_log;")
            conn.execute("""
                CREATE UNLOGGED TABLE _tmp_viop_log (
                    source_key VARCHAR, underlying_symbol VARCHAR, year_month VARCHAR(7),
                    rows_processed BIGINT, ingested_bronze_ticks BOOLEAN
                );
            """)
            self.db.copy_df_to_table(log_df, "_tmp_viop_log")
            conn.execute("""
                INSERT INTO bronze_viop_ingestion_log (
                    source_key, underlying_symbol, year_month, rows_processed, ingested_bronze_ticks, ingested_at
                )
                SELECT source_key, underlying_symbol, year_month, rows_processed, ingested_bronze_ticks, CURRENT_TIMESTAMP
                FROM _tmp_viop_log
                ON CONFLICT (source_key) DO UPDATE SET
                    rows_processed = EXCLUDED.rows_processed,
                    ingested_bronze_ticks = EXCLUDED.ingested_bronze_ticks,
                    ingested_at = CURRENT_TIMESTAMP;
            """)
            conn.execute("DROP TABLE IF EXISTS _tmp_viop_log;")

        # Load Silver base tables & enrich with Spot + Macro + Hedge Ratios in SQL
        self._load_and_enrich_silver(all_daily, all_broker, target_symbols=list(by_underlying.keys()) if symbols else None)

        elapsed = (datetime.now() - t0).total_seconds()
        daily_cnt = conn.execute("SELECT COUNT(*) FROM silver_viop_daily_summary;").fetchone()[0]
        broker_cnt = conn.execute("SELECT COUNT(*) FROM silver_viop_daily_broker_summary;").fetchone()[0]
        macro_cnt = conn.execute("SELECT COUNT(*) FROM silver_viop_xu030_macro_daily;").fetchone()[0]
        logger.info(
            f"VIOP Pipeline complete in {elapsed:.1f}s | "
            f"Bronze ticks: {bronze_tick_total:,} | "
            f"silver_viop_daily_summary: {daily_cnt:,} | "
            f"silver_viop_daily_broker_summary: {broker_cnt:,} | "
            f"silver_viop_xu030_macro_daily: {macro_cnt:,}"
        )
        return {
            "status": "success",
            "elapsed_sec": elapsed,
            "bronze_ticks": bronze_tick_total,
            "silver_viop_daily_summary": daily_cnt,
            "silver_viop_daily_broker_summary": broker_cnt,
            "silver_viop_xu030_macro_daily": macro_cnt,
        }

    def _load_and_enrich_silver(
        self,
        all_daily: pl.DataFrame,
        all_broker: pl.DataFrame,
        target_symbols: Optional[list[str]] = None,
    ) -> None:
        """Stage Polars aggregations and perform SQL Spot/Macro/Arbitrage enrichment."""
        conn = self.db.get_connection()

        # 1. Stage & upsert silver_viop_daily_broker_summary with Spot net flow & hedge_ratio
        broker_cols = [
            "trade_date", "underlying_symbol", "broker_id",
            "reg_buy_contracts", "reg_sell_contracts", "reg_net_contracts",
            "reg_buy_notional_tl", "reg_sell_notional_tl", "reg_net_notional_tl",
            "reg_total_notional_tl", "reg_trade_count",
            "eve_buy_contracts", "eve_sell_contracts", "eve_net_contracts", "eve_net_notional_tl",
        ]
        conn.execute("DROP TABLE IF EXISTS _tmp_viop_broker;")
        conn.execute("""
            CREATE UNLOGGED TABLE _tmp_viop_broker (
                trade_date DATE, underlying_symbol VARCHAR, broker_id VARCHAR,
                reg_buy_contracts DOUBLE PRECISION, reg_sell_contracts DOUBLE PRECISION,
                reg_net_contracts DOUBLE PRECISION, reg_buy_notional_tl DOUBLE PRECISION,
                reg_sell_notional_tl DOUBLE PRECISION, reg_net_notional_tl DOUBLE PRECISION,
                reg_total_notional_tl DOUBLE PRECISION, reg_trade_count BIGINT,
                eve_buy_contracts DOUBLE PRECISION, eve_sell_contracts DOUBLE PRECISION,
                eve_net_contracts DOUBLE PRECISION, eve_net_notional_tl DOUBLE PRECISION
            );
        """)
        self.db.copy_df_to_table(all_broker.select(broker_cols), "_tmp_viop_broker")

        if target_symbols:
            sym_in = ", ".join(f"'{s}'" for s in target_symbols)
            conn.execute(f"DELETE FROM silver_viop_daily_broker_summary WHERE underlying_symbol IN ({sym_in});")
        else:
            conn.execute("TRUNCATE TABLE silver_viop_daily_broker_summary;")

        conn.execute("""
            INSERT INTO silver_viop_daily_broker_summary (
                trade_date, underlying_symbol, broker_id, broker_name, broker_category, is_primary_target,
                reg_buy_contracts, reg_sell_contracts, reg_net_contracts,
                reg_buy_notional_tl, reg_sell_notional_tl, reg_net_notional_tl,
                reg_total_notional_tl, reg_trade_count,
                eve_buy_contracts, eve_sell_contracts, eve_net_contracts, eve_net_notional_tl,
                spot_net_flow_tl, combined_directional_flow_tl, hedge_ratio, calculated_at
            )
            WITH spot_canon AS (
                SELECT
                    s.trade_date,
                    COALESCE(adj.canonical_symbol, s.symbol) AS canon_symbol,
                    s.broker_id,
                    SUM(s.net_flow_tl) AS spot_net_flow_tl
                FROM silver_daily_broker_summary s
                LEFT JOIN silver_corporate_action_adjustment_periods adj
                    ON s.symbol = adj.source_symbol
                   AND s.trade_date >= adj.effective_from
                   AND s.trade_date <= adj.effective_to
                GROUP BY 1, 2, 3
            )
            SELECT
                v.trade_date,
                v.underlying_symbol,
                v.broker_id,
                COALESCE(brk.broker_name, v.broker_id),
                COALESCE(brk.category, 'unknown'),
                COALESCE(brk.is_primary_target, FALSE),
                v.reg_buy_contracts, v.reg_sell_contracts, v.reg_net_contracts,
                v.reg_buy_notional_tl, v.reg_sell_notional_tl, v.reg_net_notional_tl,
                v.reg_total_notional_tl, v.reg_trade_count,
                v.eve_buy_contracts, v.eve_sell_contracts, v.eve_net_contracts, v.eve_net_notional_tl,
                sp.spot_net_flow_tl,
                COALESCE(sp.spot_net_flow_tl, 0.0) + COALESCE(v.reg_net_notional_tl, 0.0) AS combined_directional_flow_tl,
                CASE
                    WHEN sp.spot_net_flow_tl IS NOT NULL
                     AND sp.spot_net_flow_tl != 0
                     AND v.reg_net_notional_tl != 0
                     AND ((sp.spot_net_flow_tl > 0 AND v.reg_net_notional_tl < 0)
                       OR (sp.spot_net_flow_tl < 0 AND v.reg_net_notional_tl > 0))
                    THEN LEAST(ABS(sp.spot_net_flow_tl), ABS(v.reg_net_notional_tl))
                         / NULLIF(GREATEST(ABS(sp.spot_net_flow_tl), ABS(v.reg_net_notional_tl)), 0.0)
                    ELSE 0.0
                END AS hedge_ratio,
                CURRENT_TIMESTAMP
            FROM _tmp_viop_broker v
            LEFT JOIN bronze_brokers brk ON v.broker_id = brk.broker_id
            LEFT JOIN spot_canon sp
                ON v.trade_date = sp.trade_date
               AND v.underlying_symbol = sp.canon_symbol
               AND v.broker_id = sp.broker_id;
        """)
        conn.execute("DROP TABLE IF EXISTS _tmp_viop_broker;")

        # 2. Stage & upsert silver_viop_daily_summary with Spot close, basis, TCMB rate & unhedged flows
        daily_cols = [
            "trade_date", "underlying_symbol", "is_index_future",
            "front_contract_symbol", "front_expiry_date", "days_to_expiry", "contract_multiplier",
            "reg_open_price", "reg_high_price", "reg_low_price", "reg_close_price", "reg_vwap",
            "reg_front_contracts", "reg_total_contracts", "reg_total_notional_tl", "reg_trade_count",
            "roll_ratio", "post_spot_close_price",
            "eve_open_price", "eve_high_price", "eve_low_price", "eve_close_price", "eve_vwap",
            "eve_contracts", "eve_notional_tl", "eve_trade_count", "eve_return_pct",
            "preopen_close_price", "preopen_contracts", "preopen_notional_tl",
        ]
        conn.execute("DROP TABLE IF EXISTS _tmp_viop_daily;")
        conn.execute("""
            CREATE UNLOGGED TABLE _tmp_viop_daily (
                trade_date DATE, underlying_symbol VARCHAR, is_index_future BOOLEAN,
                front_contract_symbol VARCHAR, front_expiry_date DATE, days_to_expiry INTEGER,
                contract_multiplier DOUBLE PRECISION,
                reg_open_price DOUBLE PRECISION, reg_high_price DOUBLE PRECISION,
                reg_low_price DOUBLE PRECISION, reg_close_price DOUBLE PRECISION, reg_vwap DOUBLE PRECISION,
                reg_front_contracts DOUBLE PRECISION, reg_total_contracts DOUBLE PRECISION,
                reg_total_notional_tl DOUBLE PRECISION, reg_trade_count BIGINT,
                roll_ratio DOUBLE PRECISION, post_spot_close_price DOUBLE PRECISION,
                eve_open_price DOUBLE PRECISION, eve_high_price DOUBLE PRECISION,
                eve_low_price DOUBLE PRECISION, eve_close_price DOUBLE PRECISION, eve_vwap DOUBLE PRECISION,
                eve_contracts DOUBLE PRECISION, eve_notional_tl DOUBLE PRECISION,
                eve_trade_count BIGINT, eve_return_pct DOUBLE PRECISION,
                preopen_close_price DOUBLE PRECISION, preopen_contracts DOUBLE PRECISION,
                preopen_notional_tl DOUBLE PRECISION
            );
        """)
        self.db.copy_df_to_table(all_daily.select(daily_cols), "_tmp_viop_daily")

        if target_symbols:
            sym_in = ", ".join(f"'{s}'" for s in target_symbols)
            conn.execute(f"DELETE FROM silver_viop_daily_summary WHERE underlying_symbol IN ({sym_in});")
        else:
            conn.execute("TRUNCATE TABLE silver_viop_daily_summary;")

        conn.execute("""
            INSERT INTO silver_viop_daily_summary (
                trade_date, underlying_symbol, is_index_future,
                front_contract_symbol, front_expiry_date, days_to_expiry, contract_multiplier,
                reg_open_price, reg_high_price, reg_low_price, reg_close_price, reg_vwap,
                reg_front_contracts, reg_total_contracts, reg_total_notional_tl, reg_trade_count,
                roll_ratio, post_spot_close_price,
                eve_open_price, eve_high_price, eve_low_price, eve_close_price, eve_vwap,
                eve_contracts, eve_notional_tl, eve_trade_count, eve_return_pct,
                preopen_close_price, preopen_contracts, preopen_notional_tl,
                spot_close_price, basis_tl, basis_pct, annualized_basis_pct,
                tcmb_repo_rate_pct, excess_basis_pct, viop_to_spot_turnover_ratio,
                mlb_net_contracts, mlb_net_notional_tl, mlb_eve_net_notional_tl,
                big5_net_notional_tl, kamu_net_notional_tl,
                spot_big5_net_flow_tl, big5_unhedged_directional_flow_tl,
                spot_mlb_net_flow_tl, mlb_unhedged_directional_flow_tl,
                calculated_at
            )
            WITH spot_stock AS (
                SELECT
                    trade_date,
                    canonical_symbol AS canon_symbol,
                    -- Use unadjusted raw close_price for exact point-in-time basis vs unadjusted futures price
                    MAX(close_price) AS spot_close_price,
                    SUM(total_turnover_tl) AS spot_turnover_tl,
                    SUM(top_5_domestic_net_flow_tl) AS spot_big5_net_flow_tl,
                    SUM(bofa_net_flow_tl) AS spot_mlb_net_flow_tl
                FROM silver_daily_stock_summary
                GROUP BY 1, 2
            ),
            viop_inst AS (
                SELECT
                    trade_date,
                    underlying_symbol,
                    SUM(CASE WHEN broker_id = 'MLB' THEN reg_net_contracts ELSE 0.0 END) AS mlb_net_contracts,
                    SUM(CASE WHEN broker_id = 'MLB' THEN reg_net_notional_tl ELSE 0.0 END) AS mlb_net_notional_tl,
                    SUM(CASE WHEN broker_id = 'MLB' THEN eve_net_notional_tl ELSE 0.0 END) AS mlb_eve_net_notional_tl,
                    SUM(CASE WHEN broker_id IN ('IYM', 'YKR', 'AKM', 'GRM') THEN reg_net_notional_tl ELSE 0.0 END) AS big5_net_notional_tl,
                    SUM(CASE WHEN broker_id IN ('ZRY', 'VKY', 'HLY') THEN reg_net_notional_tl ELSE 0.0 END) AS kamu_net_notional_tl
                FROM silver_viop_daily_broker_summary
                GROUP BY 1, 2
            ),
            joined AS (
                SELECT
                    d.*,
                    CASE
                        WHEN d.is_index_future THEN bm.close_price
                        ELSE sp.spot_close_price
                    END AS spot_close_price,
                    sp.spot_turnover_tl,
                    sp.spot_big5_net_flow_tl,
                    sp.spot_mlb_net_flow_tl,
                    mr.interest_rate AS tcmb_repo_rate_pct,
                    COALESCE(vi.mlb_net_contracts, 0.0) AS mlb_net_contracts,
                    COALESCE(vi.mlb_net_notional_tl, 0.0) AS mlb_net_notional_tl,
                    COALESCE(vi.mlb_eve_net_notional_tl, 0.0) AS mlb_eve_net_notional_tl,
                    COALESCE(vi.big5_net_notional_tl, 0.0) AS big5_net_notional_tl,
                    COALESCE(vi.kamu_net_notional_tl, 0.0) AS kamu_net_notional_tl
                FROM _tmp_viop_daily d
                LEFT JOIN spot_stock sp
                    ON d.trade_date = sp.trade_date AND d.underlying_symbol = sp.canon_symbol AND NOT d.is_index_future
                LEFT JOIN silver_daily_benchmark_index bm
                    ON d.trade_date = bm.trade_date AND d.is_index_future
                LEFT JOIN silver_daily_macro_rates mr
                    ON d.trade_date = mr.trade_date
                LEFT JOIN viop_inst vi
                    ON d.trade_date = vi.trade_date AND d.underlying_symbol = vi.underlying_symbol
            )
            SELECT
                trade_date, underlying_symbol, is_index_future,
                front_contract_symbol, front_expiry_date, days_to_expiry, contract_multiplier,
                reg_open_price, reg_high_price, reg_low_price, reg_close_price, reg_vwap,
                reg_front_contracts, reg_total_contracts, reg_total_notional_tl, reg_trade_count,
                roll_ratio, post_spot_close_price,
                eve_open_price, eve_high_price, eve_low_price, eve_close_price, eve_vwap,
                eve_contracts, eve_notional_tl, eve_trade_count, eve_return_pct,
                preopen_close_price, preopen_contracts, preopen_notional_tl,
                spot_close_price,
                (reg_close_price - spot_close_price) AS basis_tl,
                ((reg_close_price - spot_close_price) / NULLIF(spot_close_price, 0.0) * 100.0) AS basis_pct,
                (((reg_close_price - spot_close_price) / NULLIF(spot_close_price, 0.0) * 100.0)
                    * 365.0 / GREATEST(COALESCE(days_to_expiry, 1), 1)) AS annualized_basis_pct,
                tcmb_repo_rate_pct,
                ((((reg_close_price - spot_close_price) / NULLIF(spot_close_price, 0.0) * 100.0)
                    * 365.0 / GREATEST(COALESCE(days_to_expiry, 1), 1)) - tcmb_repo_rate_pct) AS excess_basis_pct,
                reg_total_notional_tl / NULLIF(spot_turnover_tl, 0.0) AS viop_to_spot_turnover_ratio,
                mlb_net_contracts, mlb_net_notional_tl, mlb_eve_net_notional_tl,
                big5_net_notional_tl, kamu_net_notional_tl,
                spot_big5_net_flow_tl,
                COALESCE(spot_big5_net_flow_tl, 0.0) + big5_net_notional_tl AS big5_unhedged_directional_flow_tl,
                spot_mlb_net_flow_tl,
                COALESCE(spot_mlb_net_flow_tl, 0.0) + mlb_net_notional_tl AS mlb_unhedged_directional_flow_tl,
                CURRENT_TIMESTAMP
            FROM joined;
        """)
        conn.execute("DROP TABLE IF EXISTS _tmp_viop_daily;")

        # 3. Rebuild silver_viop_xu030_macro_daily
        conn.execute("TRUNCATE TABLE silver_viop_xu030_macro_daily;")
        conn.execute("""
            INSERT INTO silver_viop_xu030_macro_daily (
                trade_date,
                xu030_spot_close, xu030_fut_reg_close, xu030_fut_eve_close, xu030_fut_preopen_close,
                xu030_basis_pct, xu030_annualized_basis_pct, xu030_excess_basis_pct,
                xu030_days_to_expiry, xu030_roll_ratio,
                xu030_eve_return_pct, xu030_preopen_return_pct,
                mlb_xu030_fut_net_tl, mlb_xu030_eve_net_tl, mlb_bist30_spot_net_tl,
                mlb_macro_unhedged_flow_tl, mlb_macro_hedge_ratio,
                big5_xu030_fut_net_tl, kamu_xu030_fut_net_tl,
                calculated_at
            )
            WITH xu AS (
                SELECT
                    d.*,
                    LAG(d.reg_close_price) OVER (ORDER BY d.trade_date) AS prev_reg_close
                FROM silver_viop_daily_summary d
                WHERE d.underlying_symbol = 'XU030'
            ),
            bist30_spot AS (
                SELECT
                    s.trade_date,
                    SUM(s.bofa_net_flow_tl) AS mlb_bist30_spot_net_tl
                FROM silver_daily_stock_summary s
                WHERE s.canonical_symbol IN (
                    SELECT DISTINCT underlying_symbol FROM silver_viop_daily_summary WHERE NOT is_index_future
                )
                GROUP BY 1
            )
            SELECT
                xu.trade_date,
                xu.spot_close_price,
                xu.reg_close_price,
                xu.eve_close_price,
                xu.preopen_close_price,
                xu.basis_pct,
                xu.annualized_basis_pct,
                xu.excess_basis_pct,
                xu.days_to_expiry,
                xu.roll_ratio,
                xu.eve_return_pct,
                ((xu.preopen_close_price - xu.prev_reg_close) / NULLIF(xu.prev_reg_close, 0.0) * 100.0) AS xu030_preopen_return_pct,
                xu.mlb_net_notional_tl,
                xu.mlb_eve_net_notional_tl,
                COALESCE(sp.mlb_bist30_spot_net_tl, 0.0) AS mlb_bist30_spot_net_tl,
                COALESCE(sp.mlb_bist30_spot_net_tl, 0.0) + xu.mlb_net_notional_tl AS mlb_macro_unhedged_flow_tl,
                CASE
                    WHEN COALESCE(sp.mlb_bist30_spot_net_tl, 0.0) != 0
                     AND xu.mlb_net_notional_tl != 0
                     AND ((sp.mlb_bist30_spot_net_tl > 0 AND xu.mlb_net_notional_tl < 0)
                       OR (sp.mlb_bist30_spot_net_tl < 0 AND xu.mlb_net_notional_tl > 0))
                    THEN LEAST(ABS(sp.mlb_bist30_spot_net_tl), ABS(xu.mlb_net_notional_tl))
                         / NULLIF(GREATEST(ABS(sp.mlb_bist30_spot_net_tl), ABS(xu.mlb_net_notional_tl)), 0.0)
                    ELSE 0.0
                END AS mlb_macro_hedge_ratio,
                xu.big5_net_notional_tl,
                xu.kamu_net_notional_tl,
                CURRENT_TIMESTAMP
            FROM xu
            LEFT JOIN bist30_spot sp ON xu.trade_date = sp.trade_date
            ORDER BY xu.trade_date;
        """)
