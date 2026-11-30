import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.altered_obv_macd_flip import AlteredObvMacdFlip, AlteredObvMacdFlipConfig


def _bar(close: float, ts: int, *, volume: float = 100.0) -> Bar:
    bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close - 5:.2f}"),
        high=Price.from_str(f"{close + 10:.2f}"),
        low=Price.from_str(f"{close - 10:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str(f"{volume:.3f}"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = AlteredObvMacdFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        strategy = AlteredObvMacdFlip(config)
        self.assertEqual(strategy.config.fast_length, 12)

    def test_advance_synthetic_bars(self):
        config = AlteredObvMacdFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        strategy = AlteredObvMacdFlip(config)
        price = 50000.0
        for i in range(80):
            price += 50.0 if i % 2 == 0 else -30.0
            strategy._advance(_bar(price, i + 1, volume=100.0 + i), trade=False)


if __name__ == "__main__":
    unittest.main()
