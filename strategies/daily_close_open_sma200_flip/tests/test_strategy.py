import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.daily_close_open_sma200_flip import (
    DailyCloseOpenSma200Flip,
    DailyCloseOpenSma200FlipConfig,
)


class PackageTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = DailyCloseOpenSma200FlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        strategy = DailyCloseOpenSma200Flip(config)
        self.assertEqual(strategy.config.sma_length, 200)

    def test_daily_advance_numeric_path(self) -> None:
        config = DailyCloseOpenSma200FlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            sma_length=5,
            warmup_days=10,
        )
        strategy = DailyCloseOpenSma200Flip(config)
        daily_type = strategy.daily_bar_type
        close = 100.0
        for index in range(8):
            close += 1.0
            bar = Bar(
                bar_type=daily_type,
                open=Price.from_str(f"{close - 0.5:.2f}"),
                high=Price.from_str(f"{close + 0.5:.2f}"),
                low=Price.from_str(f"{close - 1.0:.2f}"),
                close=Price.from_str(f"{close:.2f}"),
                volume=Quantity.from_str("10"),
                ts_event=index + 1,
                ts_init=index + 1,
            )
            strategy._advance_daily(bar)
        self.assertIsNotNone(strategy._sma200)


if __name__ == "__main__":
    unittest.main()
