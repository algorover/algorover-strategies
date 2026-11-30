import math
import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.close_sma40_cross_long import CloseSma40CrossLong, CloseSma40CrossLongConfig


def _bar(close: float, ts: int) -> Bar:
    bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close - 50:.1f}"),
        high=Price.from_str(f"{close + 50:.1f}"),
        low=Price.from_str(f"{close - 50:.1f}"),
        close=Price.from_str(f"{close:.1f}"),
        volume=Quantity.from_int(100),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = CloseSma40CrossLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            initial_capital=100000,
            order_fraction=0.3,
        )
        CloseSma40CrossLong(config)

    def test_indicator_path_warms(self):
        config = CloseSma40CrossLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            initial_capital=100000,
            order_fraction=0.3,
        )
        strategy = CloseSma40CrossLong(config)
        last = None
        for i in range(50):
            c = 90000.0 + math.sin(i / 4.0) * 1500.0
            last = strategy._advance(_bar(c, i + 1), trade=True)
        self.assertIsNotNone(last)
        self.assertIn("enter", last)


if __name__ == "__main__":
    unittest.main()
