import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.fixed_contribution_interval_dca_long import (
    FixedContributionIntervalDcaLong,
    FixedContributionIntervalDcaLongConfig,
)
from strategies.fixed_contribution_interval_dca_long.strategy import contribution_due


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = FixedContributionIntervalDcaLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        strategy = FixedContributionIntervalDcaLong(config)
        self.assertEqual(strategy.config.contribution_usdt, 100.0)

    def test_contribution_due_after_interval(self):
        day_ns = 86_400_000_000_000
        self.assertTrue(contribution_due(0, day_ns + 1, day_ns))
        self.assertFalse(contribution_due(0, day_ns // 2, day_ns))

    def test_advance_bars_without_exception(self):
        config = FixedContributionIntervalDcaLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            period_seconds=86400,
            warmup_days=1,
        )
        strategy = FixedContributionIntervalDcaLong(config)
        bar_type = config.bar_type
        base_ts = 1_692_566_400_000_000_000
        for i in range(10):
            ts = base_ts + i * 86_400_000_000_000
            bar = Bar(
                bar_type=bar_type,
                open=Price.from_str("50000.0"),
                high=Price.from_str("51000.0"),
                low=Price.from_str("49000.0"),
                close=Price.from_str("50500.0"),
                volume=Quantity.from_str("100"),
                ts_event=ts,
                ts_init=ts,
            )
            strategy._maybe_contribute(bar, trade=False)


if __name__ == "__main__":
    unittest.main()
