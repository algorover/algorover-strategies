import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.connors_percent_b_sma200_long import (
    ConnorsPercentBSma200Long,
    ConnorsPercentBSma200LongConfig,
)


def _bar(close: float, ts: int) -> Bar:
    bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close - 10:.2f}"),
        high=Price.from_str(f"{close + 20:.2f}"),
        low=Price.from_str(f"{close - 20:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("10"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = ConnorsPercentBSma200LongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        strategy = ConnorsPercentBSma200Long(config)
        self.assertEqual(strategy.config.sma_trend_length, 200)
        self.assertEqual(strategy.config.percent_b_oversold, 0.2)
        self.assertEqual(strategy.config.oversold_bars, 3)

    def test_advance_numeric_path(self) -> None:
        config = ConnorsPercentBSma200LongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        strategy = ConnorsPercentBSma200Long(config)
        close = 50000.0
        last = None
        for index in range(210):
            close += 40.0 if index % 2 == 0 else -25.0
            last = strategy._advance(_bar(close, index + 1), trade=False)
        self.assertIsNotNone(last)
        self.assertEqual(last, (False, False))


if __name__ == "__main__":
    unittest.main()
