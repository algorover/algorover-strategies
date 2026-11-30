import unittest
from datetime import datetime, timezone

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.adaptive_rsi_bat_threshold_long import (
    AdaptiveRsiBatThresholdLong,
    AdaptiveRsiBatThresholdLongConfig,
)

BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")


def _bar(close: float, step: int) -> Bar:
    ts = int(datetime(2024, 1, 1, tzinfo=timezone.utc).timestamp() * 1_000_000_000)
    ts += step * 86_400_000_000_000
    return Bar(
        bar_type=BAR_TYPE,
        open=Price.from_str(f"{close - 10:.2f}"),
        high=Price.from_str(f"{close + 10:.2f}"),
        low=Price.from_str(f"{close - 10:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("100.000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = AdaptiveRsiBatThresholdLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
            initial_capital=100000.0,
            order_fraction=0.3,
        )
        strategy = AdaptiveRsiBatThresholdLong(config)
        self.assertEqual(strategy.config.rsi_length, 2)

    def test_advance_warmup_path(self):
        config = AdaptiveRsiBatThresholdLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
            initial_capital=100000.0,
            order_fraction=0.3,
            adaptive_length=4,
        )
        strategy = AdaptiveRsiBatThresholdLong(config)
        price = 50000.0
        signal = False
        for step in range(20):
            signal = strategy._advance(_bar(price + step * 5.0, step), trade=True)
        self.assertIsInstance(signal, bool)


if __name__ == "__main__":
    unittest.main()
