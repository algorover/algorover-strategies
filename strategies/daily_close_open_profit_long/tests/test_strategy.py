import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.daily_close_open_profit_long import (
    DailyCloseOpenProfitLong,
    DailyCloseOpenProfitLongConfig,
)


def _bar(bar_type: BarType, open_px: float, high: float, low: float, close: float, ts: int) -> Bar:
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{open_px:.2f}"),
        high=Price.from_str(f"{high:.2f}"),
        low=Price.from_str(f"{low:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("600.0000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
        self.config = DailyCloseOpenProfitLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=self.bar_type,
            market_filter_length=20,
            warmup_days=30,
        )
        self.strategy = DailyCloseOpenProfitLong(self.config)

    def test_config_constructs(self) -> None:
        self.assertEqual(self.config.stop_loss_mult, 0.95)

    def test_advance_numeric_path(self) -> None:
        close = 30000.0
        for index in range(60):
            close += 150.0
            bar = _bar(
                self.bar_type,
                open_px=close - 50.0,
                high=close + 100.0,
                low=close - 100.0,
                close=close,
                ts=index,
            )
            result = self.strategy._advance(bar, trade=False)
            if index >= 25:
                self.assertIsNotNone(result)


if __name__ == "__main__":
    unittest.main()
