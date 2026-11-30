import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.turtle_donchian_atr_pyramid_long import (
    TurtleDonchianAtrPyramidLong,
    TurtleDonchianAtrPyramidLongConfig,
)


class PackageTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = TurtleDonchianAtrPyramidLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        strategy = TurtleDonchianAtrPyramidLong(config)
        self.assertEqual(strategy.config.dc_range, 30)

    def test_advance_numeric_path(self) -> None:
        config = TurtleDonchianAtrPyramidLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            dc_range=10,
            atr_length=5,
        )
        strategy = TurtleDonchianAtrPyramidLong(config)
        bar_type = config.bar_type
        close = 50000.0
        for index in range(20):
            close += 50.0
            bar = Bar(
                bar_type=bar_type,
                open=Price.from_str(f"{close - 20:.2f}"),
                high=Price.from_str(f"{close + 30:.2f}"),
                low=Price.from_str(f"{close - 30:.2f}"),
                close=Price.from_str(f"{close:.2f}"),
                volume=Quantity.from_str("100"),
                ts_event=index + 1,
                ts_init=index + 1,
            )
            result = strategy._advance(bar, trade=index >= 10)
            if index < 9:
                self.assertIsNone(result)
            elif result is not None:
                self.assertEqual(len(result), 3)


if __name__ == "__main__":
    unittest.main()
