import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.evwma_dual_cross_flip import EvwmaDualCrossFlip, EvwmaDualCrossFlipConfig


def _bar(close: float, volume: float, ts: int) -> Bar:
    bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-2-HOUR-LAST-EXTERNAL")
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close - 5:.2f}"),
        high=Price.from_str(f"{close + 10:.2f}"),
        low=Price.from_str(f"{close - 10:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str(f"{volume:.4f}"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = EvwmaDualCrossFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-2-HOUR-LAST-EXTERNAL"),
        )
        strategy = EvwmaDualCrossFlip(config)
        self.assertEqual(strategy.config.short_length, 5)
        self.assertEqual(strategy.config.long_length, 40)

    def test_advance_synthetic_bars(self) -> None:
        config = EvwmaDualCrossFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-2-HOUR-LAST-EXTERNAL"),
        )
        strategy = EvwmaDualCrossFlip(config)
        price = 50000.0
        for i in range(50):
            price += (i % 7 - 3) * 80.0
            strategy._advance(_bar(price, 200.0 + i * 5.0, i + 1))
