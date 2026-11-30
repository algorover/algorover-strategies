import unittest
from datetime import datetime, timezone

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.adaptive_trend_flow_macd_long import (
    AdaptiveTrendFlowMacdLong,
    AdaptiveTrendFlowMacdLongConfig,
)

BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")


def _make_bar(close: float, *, index: int) -> Bar:
    ts = int(datetime(2026, 1, 1, tzinfo=timezone.utc).timestamp() * 1_000_000_000)
    ts += index * 3_600_000_000_000
    spread = close * 0.01
    return Bar(
        bar_type=BAR_TYPE,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{close + spread:.2f}"),
        low=Price.from_str(f"{close - spread:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("10.000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = AdaptiveTrendFlowMacdLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
            initial_capital=100000,
            order_fraction=0.3,
            max_equivalent_leverage=1.0,
        )
        strategy = AdaptiveTrendFlowMacdLong(config)
        self.assertEqual(strategy.config.sma_length, 3)

    def test_advance_numeric_path(self) -> None:
        strategy = AdaptiveTrendFlowMacdLong(
            AdaptiveTrendFlowMacdLongConfig(
                instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                bar_type=BAR_TYPE,
                initial_capital=100000,
                order_fraction=0.3,
                max_equivalent_leverage=1.0,
            )
        )
        price = 50000.0
        for index in range(30):
            long_sig, close_long = strategy._advance(_make_bar(price, index=index), trade=False)
            self.assertFalse(long_sig)
            self.assertFalse(close_long)
            price += 100.0
        long_sig, close_long = strategy._advance(_make_bar(price, index=30), trade=True)
        self.assertIsInstance(long_sig, bool)
        self.assertIsInstance(close_long, bool)


if __name__ == "__main__":
    unittest.main()
