import unittest
from datetime import datetime
from datetime import timezone

from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price
from nautilus_trader.model.objects import Quantity
from algorover_backtest_core.order_sizing import OrderSizingError
from algorover_backtest_core.order_sizing import capital_fraction_decision

from strategies.adaptive_vol_ma_engulf_trail_flip import (
    AdaptiveVolMaEngulfTrailFlip,
    AdaptiveVolMaEngulfTrailFlipConfig,
)

BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
FILTER_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-15-MINUTE-LAST-EXTERNAL")


def _make_bar(
    bar_type: BarType,
    close: float,
    *,
    index: int,
    volume: float = 100.0,
) -> Bar:
    ts = int(datetime(2026, 1, 1, 10, tzinfo=timezone.utc).timestamp() * 1_000_000_000)
    ts += index * 3_600_000_000_000
    px = Price.from_str(f"{close:.2f}")
    vol = Quantity.from_str(f"{volume:.3f}")
    return Bar(
        bar_type=bar_type,
        open=px,
        high=px,
        low=px,
        close=px,
        volume=vol,
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = AdaptiveVolMaEngulfTrailFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
            initial_capital=100000.0,
            leverage=1.0,
            order_fraction=0.3,
            max_total_exposure_fraction=1.0,
            max_equivalent_leverage=1.0,
        )
        strategy = AdaptiveVolMaEngulfTrailFlip(config)
        self.assertEqual(strategy.config.fast_length, 9)

    def test_advance_signal_warmup_path(self):
        config = AdaptiveVolMaEngulfTrailFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
            initial_capital=100000.0,
            leverage=1.0,
            order_fraction=0.3,
            max_total_exposure_fraction=1.0,
            max_equivalent_leverage=1.0,
        )
        strategy = AdaptiveVolMaEngulfTrailFlip(config)
        for index in range(1, 25):
            strategy._advance_filter(_make_bar(FILTER_TYPE, 100.0 + index, index=index))
        for index in range(1, 30):
            long_sig, short_sig = strategy._advance_signal(
                _make_bar(BAR_TYPE, 100.0 + index * 0.5, index=index, volume=200.0),
                trade=True,
            )
        self.assertIsInstance(long_sig, bool)
        self.assertIsInstance(short_sig, bool)

    def test_existing_position_or_reserved_order_blocks_another_entry(self):
        kwargs = dict(
            initial_capital=100000.0,
            leverage=1.0,
            order_fraction=0.3,
            max_total_exposure_fraction=1.0,
            price=100.0,
            contract_multiplier=1.0,
            current_equity=100000.0,
            max_equivalent_leverage=1.0,
        )
        with self.assertRaises(OrderSizingError):
            capital_fraction_decision(current_gross_exposure=70001.0, reserved_open_order_exposure=0.0, **kwargs)
        with self.assertRaises(OrderSizingError):
            capital_fraction_decision(current_gross_exposure=0.0, reserved_open_order_exposure=70001.0, **kwargs)


if __name__ == "__main__":
    unittest.main()
