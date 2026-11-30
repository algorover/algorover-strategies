import math
import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.turtle_dual_system_pyramid import (
    TurtleDualSystemPyramid,
    TurtleDualSystemPyramidConfig,
)


def _hour_bar(high: float, low: float, close: float, ts: int) -> Bar:
    bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close - 5:.1f}"),
        high=Price.from_str(f"{high:.1f}"),
        low=Price.from_str(f"{low:.1f}"),
        close=Price.from_str(f"{close:.1f}"),
        volume=Quantity.from_int(2000),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = TurtleDualSystemPyramidConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        TurtleDualSystemPyramid(config)

    def test_indicator_path_warms(self):
        config = TurtleDualSystemPyramidConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        strategy = TurtleDualSystemPyramid(config)
        levels = None
        for i in range(80):
            c = 50000.0 + math.sin(i / 5.0) * 1500.0
            levels = strategy._advance(
                _hour_bar(c + 200, c - 200, c, i + 1),
                trade=False,
            )
        self.assertIsNotNone(levels)


if __name__ == "__main__":
    unittest.main()
