from pathlib import Path


def test_entry_uses_current_and_reserved_exposure() -> None:
    source = Path(__file__).parents[1].joinpath("strategy.py").read_text()
    assert "current_gross_exposure=gross" in source
    assert "reserved_open_order_exposure=reserved" in source
    assert "max_equivalent_leverage" in source
