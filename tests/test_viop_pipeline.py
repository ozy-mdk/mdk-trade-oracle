"""Unit tests for BIST VIOP contract parsing, expiry dates, and hedge-ratio math."""

from datetime import date

from mdk_trading_oracle.data.viop import (
    compute_hedge_ratio,
    last_weekday_of_month,
    parse_viop_contract,
)


def test_parse_viop_ssf_contract():
    meta = parse_viop_contract("F_THYAO1226")
    assert meta["underlying_symbol"] == "THYAO"
    assert meta["expiry_year_month"] == "2026-12"
    assert meta["expiry_date"] == date(2026, 12, 31)
    assert meta["is_index_future"] is False
    assert meta["contract_multiplier"] == 100.0


def test_parse_viop_xu030_contract():
    meta = parse_viop_contract("F_XU0301226")
    assert meta["underlying_symbol"] == "XU030"
    assert meta["expiry_year_month"] == "2026-12"
    assert meta["expiry_date"] == date(2026, 12, 31)
    assert meta["is_index_future"] is True
    assert meta["contract_multiplier"] == 10.0


def test_parse_viop_canonical_aliases():
    assert parse_viop_contract("F_KOZAA1025")["underlying_symbol"] == "TRMET"
    assert parse_viop_contract("F_KOZAL1025")["underlying_symbol"] == "TRALT"


def test_last_weekday_of_month_skips_weekends():
    # May 2026 ends on Sunday May 31 -> Friday May 29
    assert last_weekday_of_month(2026, 5) == date(2026, 5, 29)
    # October 2026 ends on Saturday Oct 31 -> Friday Oct 30
    assert last_weekday_of_month(2026, 10) == date(2026, 10, 30)


def test_compute_hedge_ratio():
    # Pure cash-and-carry arb: +300M spot, -300M SSF -> hedge_ratio = 1.0
    assert compute_hedge_ratio(300e6, -300e6) == 1.0
    # Partial hedge: +300M spot, -150M SSF -> hedge_ratio = 0.5
    assert compute_hedge_ratio(300e6, -150e6) == 0.5
    # Same direction (leveraged directional): +300M spot, +100M SSF -> hedge_ratio = 0.0
    assert compute_hedge_ratio(300e6, 100e6) == 0.0
    assert compute_hedge_ratio(0.0, -100e6) == 0.0
