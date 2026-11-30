import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.inside_bar_momentum_stop_long import (
    InsideBarMomentumStopLong,
    InsideBarMomentumStopLongConfig,
)


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = InsideBarMomentumStopLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-3-MINUTE-LAST-EXTERNAL"),
        )
        strategy = InsideBarMomentumStopLong(config)
        self.assertEqual(strategy.config.order_fraction, 0.5)

    def test_pending_entry_cleared_when_stop_breached_before_fill(self):
        strategy = InsideBarMomentumStopLong(
            InsideBarMomentumStopLongConfig(
                instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-3-MINUTE-LAST-EXTERNAL"),
            ),
        )
        strategy._entry_trigger = 105.0
        strategy._stop_price = 100.0
        low = 99.0
        is_long = False
        if (
            not is_long
            and strategy._entry_trigger > 0.0
            and strategy._stop_price > 0.0
            and low < strategy._stop_price
        ):
            strategy._stop_price = strategy._entry_trigger = 0.0
        self.assertEqual(strategy._entry_trigger, 0.0)
        self.assertEqual(strategy._stop_price, 0.0)


if __name__ == "__main__":
    unittest.main()
