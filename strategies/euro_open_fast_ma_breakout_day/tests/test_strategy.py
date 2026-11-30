import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.euro_open_fast_ma_breakout_day import (
    EuroOpenFastMaBreakoutDay,
    EuroOpenFastMaBreakoutDayConfig,
)


class PackageTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = EuroOpenFastMaBreakoutDayConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        strategy = EuroOpenFastMaBreakoutDay(config)
        self.assertEqual(strategy.config.fast_ma_length, 2)

    def test_advance_numeric_path(self) -> None:
        config = EuroOpenFastMaBreakoutDayConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            fast_ma_length=2,
            slow_ma_length=3,
        )
        strategy = EuroOpenFastMaBreakoutDay(config)
        bar_type = config.bar_type
        close = 100.0
        for index in range(12):
            close += 0.5
            bar = Bar(
                bar_type=bar_type,
                open=Price.from_str(f"{close - 0.2:.2f}"),
                high=Price.from_str(f"{close + 0.4:.2f}"),
                low=Price.from_str(f"{close - 0.4:.2f}"),
                close=Price.from_str(f"{close:.2f}"),
                volume=Quantity.from_str("10"),
                ts_event=index + 1,
                ts_init=index + 1,
            )
            result = strategy._advance(bar, trade=False)
            if index >= 4:
                self.assertIsNotNone(result)


if __name__ == "__main__":
    unittest.main()
