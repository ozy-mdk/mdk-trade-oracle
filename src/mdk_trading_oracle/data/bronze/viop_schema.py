"""Bronze layer schema definitions for BIST VIOP (Derivatives / Futures) trades."""

from mdk_trading_oracle.core.db import PostgresManager
from mdk_trading_oracle.core.logger import get_logger

logger = get_logger("mdk_oracle.data.bronze.viop_schema")


def initialize_bronze_viop_schema(db: PostgresManager) -> None:
    """Initialize dedicated Bronze VIOP hypertable and ingestion log (isolated from Spot tables)."""
    db.execute("""
        CREATE TABLE IF NOT EXISTS bronze_viop_trades (
            trade_id VARCHAR,
            timestamp TIMESTAMP NOT NULL,
            contract_symbol VARCHAR NOT NULL,
            underlying_symbol VARCHAR NOT NULL,
            expiry_year_month VARCHAR(7),
            contract_multiplier DOUBLE PRECISION NOT NULL,
            price DOUBLE PRECISION NOT NULL,
            contracts DOUBLE PRECISION NOT NULL,
            notional_tl DOUBLE PRECISION NOT NULL,
            buyer_broker_id VARCHAR,
            seller_broker_id VARCHAR,
            is_evening_session BOOLEAN NOT NULL DEFAULT FALSE,
            raw_source VARCHAR,
            ingested_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );
    """)

    try:
        db.execute(
            "SELECT create_hypertable('bronze_viop_trades', 'timestamp', "
            "chunk_time_interval => INTERVAL '7 days', if_not_exists => TRUE);"
        )
        db.execute("""
            ALTER TABLE bronze_viop_trades SET (
                timescaledb.compress,
                timescaledb.compress_segmentby = 'underlying_symbol',
                timescaledb.compress_orderby = 'timestamp ASC'
            );
        """)
    except Exception as e:
        logger.debug(f"Timescale VIOP hypertable setup notice: {e}")

    try:
        db.execute(
            "CREATE INDEX IF NOT EXISTS idx_bronze_viop_trades_underlying_time "
            "ON bronze_viop_trades (underlying_symbol, timestamp ASC);"
        )
        db.execute(
            "CREATE INDEX IF NOT EXISTS idx_bronze_viop_trades_contract_time "
            "ON bronze_viop_trades (contract_symbol, timestamp ASC);"
        )
    except Exception as e:
        logger.debug(f"VIOP index creation notice: {e}")

    db.execute("""
        CREATE TABLE IF NOT EXISTS bronze_viop_ingestion_log (
            source_key VARCHAR PRIMARY KEY,
            underlying_symbol VARCHAR,
            year_month VARCHAR(7),
            rows_processed BIGINT,
            ingested_bronze_ticks BOOLEAN DEFAULT FALSE,
            ingested_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );
    """)
