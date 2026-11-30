from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.advanced_15_minute_chart_trading_signal.strategy import Advanced15MinuteChartTradingSignalConfig


def test_v3_config_replaces_legacy_notional_fraction() -> None:
    config = Advanced15MinuteChartTradingSignalConfig(
        instrument_id=InstrumentId.from_str("ETHUSDT-PERP.BINANCE"),
        bar_type=BarType.from_str("ETHUSDT-PERP.BINANCE-15-MINUTE-LAST-EXTERNAL"),
    )
    assert config.order_fraction == 0.30
    assert config.max_equivalent_leverage == 10.0
    assert config.max_total_exposure_fraction == 1.0


def test_entry_sizing_passes_live_exposure_inputs() -> None:
    source = Path(__file__).parents[1].joinpath("strategy.py").read_text()
    assert "current_gross_exposure=gross" in source
    assert "reserved_open_order_exposure=reserved" in source
    assert "emit_order_sizing_rejection" in source
