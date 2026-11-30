import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.macd_centroid_or_cross_flip import (
    MacdCentroidOrCrossFlip,
    MacdCentroidOrCrossFlipConfig,
)


def _bar(close: float, ts: int) -> Bar:
    bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{close + 90:.2f}"),
        low=Price.from_str(f"{close - 90:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_int(100),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = MacdCentroidOrCrossFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        strategy = MacdCentroidOrCrossFlip(config)
        self.assertEqual(strategy.config.macd_fast_length, 12)
        self.assertEqual(strategy.config.bull_rsi_centroid, 60.0)

    def test_advance_synthetic_bars(self) -> None:
        config = MacdCentroidOrCrossFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        strategy = MacdCentroidOrCrossFlip(config)
        day_ns = 86_400_000_000_000
        for i in range(50):
            strategy._advance(_bar(50000.0 + i * 20.0, (i + 1) * day_ns), trade=False)


if __name__ == "__main__":
    unittest.main()
