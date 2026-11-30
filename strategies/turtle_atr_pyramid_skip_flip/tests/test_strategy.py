import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.turtle_atr_pyramid_skip_flip import (
    TurtleAtrPyramidSkipFlip,
    TurtleAtrPyramidSkipFlipConfig,
)

BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")


def _bar(i: int, close: float) -> Bar:
    return Bar(
        bar_type=BAR_TYPE,
        open=Price.from_str(f"{close - 200:.2f}"),
        high=Price.from_str(f"{close + 400:.2f}"),
        low=Price.from_str(f"{close - 400:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("500.00"),
        ts_event=i,
        ts_init=i,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = TurtleAtrPyramidSkipFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
        )
        self.assertEqual(TurtleAtrPyramidSkipFlip(config).config.max_units, 4)

    def test_advance_smoke(self) -> None:
        config = TurtleAtrPyramidSkipFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
        )
        strategy = TurtleAtrPyramidSkipFlip(config)
        n_bars = min(3000, config.warmup_days * 1)
        price = 30000.0
        for i in range(n_bars):
            price += (i % 7 - 3) * 500.0
            strategy._advance(_bar(i, price), trade=False)


if __name__ == "__main__":
    unittest.main()
