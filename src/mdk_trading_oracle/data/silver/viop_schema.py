"""Silver layer schema definitions for BIST VIOP (Futures) daily, broker, and macro analytics."""

from mdk_trading_oracle.core.db import PostgresManager
from mdk_trading_oracle.core.logger import get_logger

logger = get_logger("mdk_oracle.data.silver.viop_schema")


def initialize_silver_viop_schema(db: PostgresManager) -> None:
    """Initialize Silver VIOP tables (strictly separating regular, evening, and pre-open sessions)."""

    # 1. Silver VIOP Daily Summary (Underlying x Trade Date)
    db.execute("""
        CREATE TABLE IF NOT EXISTS silver_viop_daily_summary (
            trade_date DATE NOT NULL,
            underlying_symbol VARCHAR NOT NULL,
            is_index_future BOOLEAN NOT NULL DEFAULT FALSE,
            front_contract_symbol VARCHAR,
            front_expiry_date DATE,
            days_to_expiry INTEGER,
            contract_multiplier DOUBLE PRECISION NOT NULL,
            -- Regular session (< 18:30 TRT; zero-leakage for 18:15 EOD models)
            reg_open_price DOUBLE PRECISION,
            reg_high_price DOUBLE PRECISION,
            reg_low_price DOUBLE PRECISION,
            reg_close_price DOUBLE PRECISION,
            reg_vwap DOUBLE PRECISION,
            reg_front_contracts DOUBLE PRECISION,
            reg_total_contracts DOUBLE PRECISION,
            reg_total_notional_tl DOUBLE PRECISION,
            reg_trade_count BIGINT,
            roll_ratio DOUBLE PRECISION,
            post_spot_close_price DOUBLE PRECISION,
            -- Evening session (>= 19:00 TRT; strictly isolated for Pre-Market Gap Radar)
            eve_open_price DOUBLE PRECISION,
            eve_high_price DOUBLE PRECISION,
            eve_low_price DOUBLE PRECISION,
            eve_close_price DOUBLE PRECISION,
            eve_vwap DOUBLE PRECISION,
            eve_contracts DOUBLE PRECISION,
            eve_notional_tl DOUBLE PRECISION,
            eve_trade_count BIGINT,
            eve_return_pct DOUBLE PRECISION,
            -- Pre-open session (09:25 - 09:54:59 TRT, before Spot open)
            preopen_close_price DOUBLE PRECISION,
            preopen_contracts DOUBLE PRECISION,
            preopen_notional_tl DOUBLE PRECISION,
            -- Spot & Macro Basis Metrics
            spot_close_price DOUBLE PRECISION,
            basis_tl DOUBLE PRECISION,
            basis_pct DOUBLE PRECISION,
            annualized_basis_pct DOUBLE PRECISION,
            tcmb_repo_rate_pct DOUBLE PRECISION,
            excess_basis_pct DOUBLE PRECISION,
            viop_to_spot_turnover_ratio DOUBLE PRECISION,
            -- Institutional Flow & Unhedged Directional Decomposition (Regular session)
            mlb_net_contracts DOUBLE PRECISION DEFAULT 0.0,
            mlb_net_notional_tl DOUBLE PRECISION DEFAULT 0.0,
            mlb_eve_net_notional_tl DOUBLE PRECISION DEFAULT 0.0,
            big5_net_notional_tl DOUBLE PRECISION DEFAULT 0.0,
            kamu_net_notional_tl DOUBLE PRECISION DEFAULT 0.0,
            spot_big5_net_flow_tl DOUBLE PRECISION,
            big5_unhedged_directional_flow_tl DOUBLE PRECISION,
            spot_mlb_net_flow_tl DOUBLE PRECISION,
            mlb_unhedged_directional_flow_tl DOUBLE PRECISION,
            calculated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            PRIMARY KEY (trade_date, underlying_symbol)
        );
    """)

    # 2. Silver VIOP Daily Broker Summary (Underlying x Broker x Trade Date)
    db.execute("""
        CREATE TABLE IF NOT EXISTS silver_viop_daily_broker_summary (
            trade_date DATE NOT NULL,
            underlying_symbol VARCHAR NOT NULL,
            broker_id VARCHAR NOT NULL,
            broker_name VARCHAR,
            broker_category VARCHAR,
            is_primary_target BOOLEAN DEFAULT FALSE,
            reg_buy_contracts DOUBLE PRECISION DEFAULT 0.0,
            reg_sell_contracts DOUBLE PRECISION DEFAULT 0.0,
            reg_net_contracts DOUBLE PRECISION DEFAULT 0.0,
            reg_buy_notional_tl DOUBLE PRECISION DEFAULT 0.0,
            reg_sell_notional_tl DOUBLE PRECISION DEFAULT 0.0,
            reg_net_notional_tl DOUBLE PRECISION DEFAULT 0.0,
            reg_total_notional_tl DOUBLE PRECISION DEFAULT 0.0,
            reg_trade_count BIGINT DEFAULT 0,
            eve_buy_contracts DOUBLE PRECISION DEFAULT 0.0,
            eve_sell_contracts DOUBLE PRECISION DEFAULT 0.0,
            eve_net_contracts DOUBLE PRECISION DEFAULT 0.0,
            eve_net_notional_tl DOUBLE PRECISION DEFAULT 0.0,
            spot_net_flow_tl DOUBLE PRECISION,
            combined_directional_flow_tl DOUBLE PRECISION,
            hedge_ratio DOUBLE PRECISION,
            calculated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            PRIMARY KEY (trade_date, underlying_symbol, broker_id)
        );
    """)

    # 3. Silver VIOP XU030 Macro Daily (BofA Macro Hedge Ratio + Index Basis + Evening Gap)
    db.execute("""
        CREATE TABLE IF NOT EXISTS silver_viop_xu030_macro_daily (
            trade_date DATE PRIMARY KEY,
            xu030_spot_close DOUBLE PRECISION,
            xu030_fut_reg_close DOUBLE PRECISION,
            xu030_fut_eve_close DOUBLE PRECISION,
            xu030_fut_preopen_close DOUBLE PRECISION,
            xu030_basis_pct DOUBLE PRECISION,
            xu030_annualized_basis_pct DOUBLE PRECISION,
            xu030_excess_basis_pct DOUBLE PRECISION,
            xu030_days_to_expiry INTEGER,
            xu030_roll_ratio DOUBLE PRECISION,
            xu030_eve_return_pct DOUBLE PRECISION,
            xu030_preopen_return_pct DOUBLE PRECISION,
            mlb_xu030_fut_net_tl DOUBLE PRECISION DEFAULT 0.0,
            mlb_xu030_eve_net_tl DOUBLE PRECISION DEFAULT 0.0,
            mlb_bist30_spot_net_tl DOUBLE PRECISION DEFAULT 0.0,
            mlb_macro_unhedged_flow_tl DOUBLE PRECISION DEFAULT 0.0,
            mlb_macro_hedge_ratio DOUBLE PRECISION DEFAULT 0.0,
            big5_xu030_fut_net_tl DOUBLE PRECISION DEFAULT 0.0,
            kamu_xu030_fut_net_tl DOUBLE PRECISION DEFAULT 0.0,
            calculated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );
    """)

    try:
        db.execute(
            "CREATE INDEX IF NOT EXISTS idx_silver_viop_daily_sym_date "
            "ON silver_viop_daily_summary (underlying_symbol, trade_date DESC);"
        )
        db.execute(
            "CREATE INDEX IF NOT EXISTS idx_silver_viop_broker_sym_date "
            "ON silver_viop_daily_broker_summary (underlying_symbol, trade_date DESC);"
        )
    except Exception as e:
        logger.debug(f"Silver VIOP index notice: {e}")
