import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.bull_market_support_band_long import (
    BullMarketSupportBandLong,
    BullMarketSupportBandLongConfig,
)


def _bar(bar_type: BarType, close: float, ts: int) -> Bar:
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{close + 100:.2f}"),
        low=Price.from_str(f"{close - 100:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("100.0000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.daily = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
        self.weekly = BarType.from_str("BTCUSDT-PERP.BINANCE-1-WEEK-LAST-EXTERNAL")
        self.config = BullMarketSupportBandLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=self.daily,
            sma_length=10,
            ema_length=8,
        )
        self.strategy = BullMarketSupportBandLong(self.config)

    def test_config_constructs(self) -> None:
        self.assertEqual(self.config.sma_length, 10)

    def test_advance_numeric_path(self) -> None:
        close = 50000.0
        for index in range(30):
            close += 500.0
            self.strategy._warmup_daily(_bar(self.daily, close, index))
            if index % 7 == 6:
                self.strategy._snapshot_weekly()
        for index in range(30, 50):
            close += 300.0
            self.strategy._warmup_daily(_bar(self.daily, close, index))
            if index % 7 == 6:
                self.strategy._snapshot_weekly()
            result = self.strategy._advance_daily(_bar(self.daily, close, index), trade=False)
            if index >= 45:
                self.assertIsNotNone(result)


if __name__ == "__main__":
    unittest.main()
