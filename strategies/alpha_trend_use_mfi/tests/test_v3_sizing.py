from pathlib import Path

def test_reversal_sizing_uses_live_exposure_inputs() -> None:
    source = Path(__file__).parents[1].joinpath("strategy.py").read_text()
    assert "current_gross_exposure=gross" in source
    assert "reserved_open_order_exposure=reserved" in source
    assert "strategy_size_multiplier=2.0" in source
