import unittest
from datetime import datetime, timezone

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.dual_ma_psar_uptrend_long import DualMaPsarUptrendLong, DualMaPsarUptrendLongConfig

BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")


def _bar(close: float, step: int) -> Bar:
    ts = int(datetime(2024, 1, 1, tzinfo=timezone.utc).timestamp() * 1_000_000_000)
    ts += step * 3_600_000_000_000
    return Bar(
        bar_type=BAR_TYPE,
        open=Price.from_str(f"{close - 5:.2f}"),
        high=Price.from_str(f"{close + 10:.2f}"),
        low=Price.from_str(f"{close - 10:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("1.000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = DualMaPsarUptrendLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
        )
        strategy = DualMaPsarUptrendLong(config)
        self.assertEqual(strategy.config.ema_fast, 20)

    def test_advance_warmup_path(self):
        config = DualMaPsarUptrendLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
            ema_fast=3,
            ema_slow=4,
            sma_fast=5,
            sma_slow=6,
        )
        strategy = DualMaPsarUptrendLong(config)
        price = 1000.0
        for step in range(12):
            price += 3.0
            strategy._advance(_bar(price, step), trade=False)
        result = strategy._advance(_bar(price + 3.0, 12), trade=True)
        self.assertIn("long_arm", result)


if __name__ == "__main__":
    unittest.main()
