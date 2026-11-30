import unittest
from datetime import datetime, timezone

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.close_sma20_sma60_cross_long import (
    CloseSma20Sma60CrossLong,
    CloseSma20Sma60CrossLongConfig,
)

BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")


def _make_bar(close: float, *, index: int) -> Bar:
    ts = int(datetime(2026, 1, 1, tzinfo=timezone.utc).timestamp() * 1_000_000_000)
    ts += index * 86_400_000_000_000
    price = Price.from_str(f"{close:.2f}")
    return Bar(
        bar_type=BAR_TYPE,
        open=price,
        high=Price.from_str(f"{close + 2:.2f}"),
        low=Price.from_str(f"{close - 2:.2f}"),
        close=price,
        volume=Quantity.from_str("1.000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = CloseSma20Sma60CrossLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
            initial_capital=100000,
            order_fraction=0.3,
        )
        strategy = CloseSma20Sma60CrossLong(config)
        self.assertEqual(strategy.config.fast_ma_length, 20)

    def test_advance_runs_without_error(self):
        config = CloseSma20Sma60CrossLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
            fast_ma_length=5,
            slow_ma_length=10,
            warmup_days=5,
            initial_capital=100000,
            order_fraction=0.3,
        )
        strategy = CloseSma20Sma60CrossLong(config)
        closes = [100.0 + i for i in range(15)]
        for index, close in enumerate(closes, start=1):
            strategy._advance(_make_bar(close, index=index), trade=False)
        result = strategy._advance(_make_bar(closes[-1] + 1.0, index=16), trade=True)
        self.assertIsNotNone(result)


if __name__ == "__main__":
    unittest.main()
