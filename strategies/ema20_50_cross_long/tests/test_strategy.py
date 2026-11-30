import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.ema20_50_cross_long import Ema2050CrossLong, Ema2050CrossLongConfig


def _bar(bar_type: BarType, close: float, ts: int) -> Bar:
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{close + 50:.2f}"),
        low=Price.from_str(f"{close - 50:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("10.0000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
        self.config = Ema2050CrossLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=self.bar_type,
            ema_slow_length=30,
            warmup_days=60,
        )
        self.strategy = Ema2050CrossLong(self.config)

    def test_config_constructs(self) -> None:
        self.assertEqual(self.config.ema_fast_length, 20)

    def test_advance_numeric_path(self) -> None:
        close = 50000.0
        for index in range(80):
            close += 200.0 if index % 4 == 0 else -80.0
            long_sig, exit_long = self.strategy._advance(close)
            if index < 50:
                self.assertFalse(long_sig)
                self.assertFalse(exit_long)


if __name__ == "__main__":
    unittest.main()
