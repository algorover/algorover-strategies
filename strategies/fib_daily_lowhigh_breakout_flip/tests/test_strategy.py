import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.fib_daily_lowhigh_breakout_flip import (
    FibDailyLowhighBreakoutFlip,
    FibDailyLowhighBreakoutFlipConfig,
)

BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")


def _bar(i: int, close: float) -> Bar:
    return Bar(
        bar_type=BAR_TYPE,
        open=Price.from_str(f"{close - 50:.2f}"),
        high=Price.from_str(f"{close + 100:.2f}"),
        low=Price.from_str(f"{close - 100:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("100.00"),
        ts_event=i * 86_400_000_000_000,
        ts_init=i * 86_400_000_000_000,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = FibDailyLowhighBreakoutFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
        )
        self.assertEqual(FibDailyLowhighBreakoutFlip(config).config.lowest_lookback, 20)

    def test_advance_smoke(self) -> None:
        config = FibDailyLowhighBreakoutFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
        )
        strategy = FibDailyLowhighBreakoutFlip(config)
        n_bars = min(3000, config.warmup_days)
        price = 50000.0
        for i in range(n_bars):
            price += (i % 13 - 6) * 300.0
            strategy._advance(_bar(i, price), trade=False)


if __name__ == "__main__":
    unittest.main()
