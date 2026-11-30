import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.fib_vol_band_pyramid import FibVolBandPyramid, FibVolBandPyramidConfig


def _bar(close: float, ts: int) -> Bar:
    bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-2-HOUR-LAST-EXTERNAL")
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{close + 50:.2f}"),
        low=Price.from_str(f"{close - 50:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_int(300),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = FibVolBandPyramidConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-2-HOUR-LAST-EXTERNAL"),
        )
        strategy = FibVolBandPyramid(config)
        self.assertEqual(strategy.config.band_scalar, 12)

    def test_advance_synthetic_bars(self) -> None:
        config = FibVolBandPyramidConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-2-HOUR-LAST-EXTERNAL"),
        )
        strategy = FibVolBandPyramid(config)
        price = 60000.0
        for i in range(20):
            price += 100.0 if i % 2 else -200.0
            result = strategy._advance(_bar(price, i), trade=False)
            if i >= 12:
                self.assertIsNotNone(result)


if __name__ == "__main__":
    unittest.main()
