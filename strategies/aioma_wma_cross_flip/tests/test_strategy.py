import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.aioma_wma_cross_flip import AiomaWmaCrossFlip, AiomaWmaCrossFlipConfig


def _bar(close: float, ts: int) -> Bar:
    bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close - 1:.2f}"),
        high=Price.from_str(f"{close + 2:.2f}"),
        low=Price.from_str(f"{close - 2:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("1.000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = AiomaWmaCrossFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        strategy = AiomaWmaCrossFlip(config)
        self.assertEqual(strategy.config.aioma_length, 14)

    def test_advance_synthetic_bars(self) -> None:
        config = AiomaWmaCrossFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            aioma_length=5,
            wma_length=5,
        )
        strategy = AiomaWmaCrossFlip(config)
        price = 50000.0
        for i in range(30):
            price += 25.0 if i % 2 == 0 else -10.0
            long_sig, short_sig = strategy._advance(_bar(price, i + 1), trade=False)
            self.assertFalse(long_sig)
            self.assertFalse(short_sig)
        long_sig, short_sig = strategy._advance(_bar(price + 40.0, 35), trade=True)
        self.assertIsInstance(long_sig, bool)
        self.assertIsInstance(short_sig, bool)


if __name__ == "__main__":
    unittest.main()
