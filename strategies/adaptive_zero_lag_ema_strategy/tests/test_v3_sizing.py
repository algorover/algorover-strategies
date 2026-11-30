from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.adaptive_zero_lag_ema_strategy.strategy import AdaptiveZeroLagEmaStrategyConfig


def test_v3_config_exposes_managed_risk_fields() -> None:
    config = AdaptiveZeroLagEmaStrategyConfig(
        instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
        bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-2-HOUR-LAST-EXTERNAL"),
    )
    assert config.initial_capital == 100000.0
    assert config.order_fraction == 0.10
    assert config.max_total_exposure_fraction == 1.0
    assert config.max_equivalent_leverage == 10.0


def test_entry_passes_both_current_exposure_inputs() -> None:
    source = Path(__file__).parents[1].joinpath("strategy.py").read_text()
    assert "current_gross_exposure=gross" in source
    assert "reserved_open_order_exposure=reserved" in source
    assert "emit_order_sizing_rejection" in source
    assert "emit_order_sizing_approved" in source
