import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.kdj_bcwsma_cross_long_sl import KdjBcwsmaCrossLongSl, KdjBcwsmaCrossLongSlConfig


def _bar(close: float, ts: int) -> Bar:
    bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-4-HOUR-LAST-EXTERNAL")
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close - 5:.2f}"),
        high=Price.from_str(f"{close + 20:.2f}"),
        low=Price.from_str(f"{close - 20:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_int(100),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_defaults(self) -> None:
        config = KdjBcwsmaCrossLongSlConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-4-HOUR-LAST-EXTERNAL"),
        )
        self.assertEqual(config.d_isig, 30)

    def test_advance_synthetic_bars(self) -> None:
        config = KdjBcwsmaCrossLongSlConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-4-HOUR-LAST-EXTERNAL"),
            ilong=10,
            warmup_days=20,
        )
        strategy = KdjBcwsmaCrossLongSl(config)
        close = 50000.0
        for i in range(100):
            close += 80.0 if i % 5 < 3 else -40.0
            result = strategy._advance(_bar(close, i + 1), trade=False)
            if result is not None:
                self.assertIsInstance(result[0], bool)
                self.assertIsInstance(result[1], bool)


if __name__ == "__main__":
    unittest.main()
