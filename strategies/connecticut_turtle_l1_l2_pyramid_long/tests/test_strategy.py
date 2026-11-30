import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.connecticut_turtle_l1_l2_pyramid_long import (
    ConnecticutTurtleL1L2PyramidLong,
    ConnecticutTurtleL1L2PyramidLongConfig,
)


def _bar(close: float, ts: int) -> Bar:
    bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{close + 1:.2f}"),
        low=Price.from_str(f"{close - 1:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("1.0"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = ConnecticutTurtleL1L2PyramidLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        strategy = ConnecticutTurtleL1L2PyramidLong(config)
        self.assertEqual(strategy.config.l2_long, 55)
        self.assertEqual(strategy.config.max_total_buys, 6)

    def test_advance_synthetic_bars(self) -> None:
        config = ConnecticutTurtleL1L2PyramidLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        strategy = ConnecticutTurtleL1L2PyramidLong(config)
        for i in range(70):
            strategy._advance(_bar(100.0 + i * 0.5, i), trade=False)


if __name__ == "__main__":
    unittest.main()
