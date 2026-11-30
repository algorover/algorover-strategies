from pathlib import Path


def test_v3_exposure_snapshot_and_events_are_explicit():
    source = (Path(__file__).parents[1] / "strategy.py").read_text()
    assert "capital_fraction_decision" in source
    assert "current_gross_exposure=current_gross_exposure" in source
    assert "reserved_open_order_exposure=reserved_open_order_exposure" in source
    assert "emit_order_sizing_approved" in source
    assert "emit_order_sizing_rejection" in source
