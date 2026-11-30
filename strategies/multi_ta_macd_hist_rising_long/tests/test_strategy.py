import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.multi_ta_macd_hist_rising_long import (
    MultiTaMacdHistRisingLong,
    MultiTaMacdHistRisingLongConfig,
)


def _bar(close: float, i: int) -> Bar:
    bt = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
    px = Price.from_str(f"{close:.2f}")
    return Bar(
        bar_type=bt,
        open=px,
        high=px,
        low=px,
        close=px,
        volume=Quantity.from_str("1"),
        ts_event=i,
        ts_init=i,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = MultiTaMacdHistRisingLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        self.assertEqual(config.macd_fast, 12)

    def test_advance_path(self):
        strategy = MultiTaMacdHistRisingLong(
            MultiTaMacdHistRisingLongConfig(
                instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
                macd_fast=5,
                macd_slow=10,
                macd_signal=3,
                warmup_days=30,
            )
        )
        for i in range(30):
            close = 50000.0 + (i % 6) * 100.0
            result = strategy._advance(_bar(close, i), trade=False)
            if i < 12:
                self.assertIsNone(result)
        for i in range(30, 45):
            close = 50000.0 + i * 80.0
            result = strategy._advance(_bar(close, i), trade=True)
            if result is not None:
                self.assertEqual(len(result), 2)


if __name__ == "__main__":
    unittest.main()
