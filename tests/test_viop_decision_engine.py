"""Unit tests for Gold VIOP Decision Engine classification logic."""

from mdk_trading_oracle.data.gold.viop_decision_engine import (
    classify_eve_gap_tag,
    classify_macro_regime,
)


def test_classify_eve_gap_tag():
    # Opposing >= 0.35% evening move -> better fade/rebound entry
    assert classify_eve_gap_tag("BUY", -0.50) == "FADE_REBOUND_ENTRY"
    assert classify_eve_gap_tag("SELL", 0.65) == "FADE_REBOUND_ENTRY"
    # Agreeing >= 0.35% evening move -> gap-chasing caution
    assert classify_eve_gap_tag("BUY", 0.50) == "GAP_CHASING_CAUTION"
    assert classify_eve_gap_tag("SELL", -0.45) == "GAP_CHASING_CAUTION"
    # Small or neutral evening move
    assert classify_eve_gap_tag("BUY", 0.15) == "NEUTRAL"
    assert classify_eve_gap_tag("NEUTRAL", -0.80) == "NEUTRAL"
    assert classify_eve_gap_tag("BUY", None) == "NEUTRAL"


def test_classify_macro_regime():
    assert classify_macro_regime(500e6, -450e6, 0.90) == "HEDGED_ARB"
    assert classify_macro_regime(1200e6, 800e6, 0.0) == "UNHEDGED_RISK_ON"
    assert classify_macro_regime(-600e6, -900e6, 0.0) == "UNHEDGED_RISK_OFF"
    assert classify_macro_regime(50e6, 30e6, 0.0) == "BALANCED"
