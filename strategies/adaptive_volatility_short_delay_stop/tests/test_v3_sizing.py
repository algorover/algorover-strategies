from pathlib import Path


SOURCE = Path(__file__).parents[1] / "strategy.py"


def test_strategy_uses_managed_v3_sizing():
    source = SOURCE.read_text()
    for token in (
        "ManagedStrategyConfig",
        "capital_fraction_decision",
        "sizing_snapshot",
        "current_gross_exposure=current_gross_exposure",
        "reserved_open_order_exposure=reserved_open_order_exposure",
        "emit_order_sizing_approved",
        "emit_order_sizing_rejection",
    ):
        assert token in source


def test_preset_uses_v3_risk_controls():
    preset = (SOURCE.parent / "configs" / "default.json").read_text()
    assert "order_fraction" in preset
    assert "max_total_exposure_fraction" in preset
    assert "max_equivalent_leverage" in preset
    assert "notional_fraction" not in preset
