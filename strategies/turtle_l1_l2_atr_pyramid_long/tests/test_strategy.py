import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.turtle_l1_l2_atr_pyramid_long import (
    TurtleL1L2AtrPyramidLong,
    TurtleL1L2AtrPyramidLongConfig,
)


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = TurtleL1L2AtrPyramidLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        strategy = TurtleL1L2AtrPyramidLong(config)
        self.assertEqual(strategy.config.l1_long, 20)

    def test_advance_synthetic_bars(self):
        config = TurtleL1L2AtrPyramidLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            l1_long=3,
            l2_long=5,
            l1_long_exit=3,
            l2_long_exit=5,
            atr_period=3,
            warmup_days=20,
        )
        strategy = TurtleL1L2AtrPyramidLong(config)
        bar_type = config.bar_type
        for i in range(30):
            price = 100.0 + i * 0.5
            bar = Bar(
                bar_type=bar_type,
                open=Price.from_str(f"{price:.2f}"),
                high=Price.from_str(f"{price + 1:.2f}"),
                low=Price.from_str(f"{price - 1:.2f}"),
                close=Price.from_str(f"{price + 0.2:.2f}"),
                volume=Quantity.from_str("1.0"),
                ts_event=i + 1,
                ts_init=i + 1,
            )
            strategy._advance(bar, trade=False)


if __name__ == "__main__":
    unittest.main()
