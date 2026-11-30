import unittest
from datetime import datetime, timezone

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.impulse_macd_cross_long import ImpulseMacdCrossLong, ImpulseMacdCrossLongConfig

BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")


def _make_bar(close: float, *, index: int) -> Bar:
    ts = int(datetime(2026, 1, 1, tzinfo=timezone.utc).timestamp() * 1_000_000_000)
    ts += index * 86_400_000_000_000
    spread = close * 0.01
    return Bar(
        bar_type=BAR_TYPE,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{close + spread:.2f}"),
        low=Price.from_str(f"{close - spread:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("100.000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = ImpulseMacdCrossLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
        )
        strategy = ImpulseMacdCrossLong(config)
        self.assertEqual(strategy.config.ma_length, 34)

    def test_advance_numeric_path(self) -> None:
        config = ImpulseMacdCrossLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
        )
        strategy = ImpulseMacdCrossLong(config)
        price = 50000.0
        for index in range(1, 50):
            long_sig, close_sig = strategy._advance(_make_bar(price, index=index), trade=False)
            self.assertFalse(long_sig)
            self.assertFalse(close_sig)
            price += 50.0
        long_sig, close_sig = strategy._advance(_make_bar(price, index=50), trade=True)
        self.assertIsInstance(long_sig, bool)
        self.assertIsInstance(close_sig, bool)


if __name__ == "__main__":
    unittest.main()
