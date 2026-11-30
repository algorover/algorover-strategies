import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.tr_wma_cross_pyramid_long import TrWmaCrossPyramidLong, TrWmaCrossPyramidLongConfig


def _bar(close: float, ts: int, *, high_delta: float = 100.0, low_delta: float = 100.0) -> Bar:
    bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close - 10:.2f}"),
        high=Price.from_str(f"{close + high_delta:.2f}"),
        low=Price.from_str(f"{close - low_delta:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("1000.0000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = TrWmaCrossPyramidLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        strategy = TrWmaCrossPyramidLong(config)
        self.assertEqual(strategy.config.fast_length, 10)

    def test_advance_synthetic_bars(self) -> None:
        config = TrWmaCrossPyramidLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            fast_length=3,
            slow_length=5,
            smooth_length=3,
        )
        strategy = TrWmaCrossPyramidLong(config)
        price = 50000.0
        for index in range(40):
            price += 80.0 if index % 3 != 0 else -120.0
            strategy._advance(_bar(price, index + 1), trade=False)


if __name__ == "__main__":
    unittest.main()
