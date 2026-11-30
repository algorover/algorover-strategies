import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.linreg_bbr_pivot_trail_flip import (
    LinregBbrPivotTrailFlip,
    LinregBbrPivotTrailFlipConfig,
)


class PackageTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = LinregBbrPivotTrailFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        strategy = LinregBbrPivotTrailFlip(config)
        self.assertEqual(strategy.config.linreg_length, 40)

    def test_advance_numeric_path(self) -> None:
        config = LinregBbrPivotTrailFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            linreg_length=5,
        )
        strategy = LinregBbrPivotTrailFlip(config)
        bar_type = config.bar_type
        close = 50000.0
        for index in range(30):
            close += 5.0
            bar = Bar(
                bar_type=bar_type,
                open=Price.from_str(f"{close - 2:.2f}"),
                high=Price.from_str(f"{close + 10:.2f}"),
                low=Price.from_str(f"{close - 10:.2f}"),
                close=Price.from_str(f"{close:.2f}"),
                volume=Quantity.from_str("1"),
                ts_event=index + 1,
                ts_init=index + 1,
            )
            result = strategy._advance(bar, trade=True)
            if index >= 5:
                self.assertIsNotNone(result)


if __name__ == "__main__":
    unittest.main()
