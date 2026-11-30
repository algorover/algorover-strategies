import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.contribution_bar_modulo_dca_long import (
    ContributionBarModuloDcaLong,
    ContributionBarModuloDcaLongConfig,
)
from strategies.contribution_bar_modulo_dca_long.strategy import dca_due


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = ContributionBarModuloDcaLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        strategy = ContributionBarModuloDcaLong(config)
        self.assertEqual(strategy.config.frequency, 12)

    def test_daily_modulus(self):
        self.assertTrue(dca_due(0, 12, 1440))
        self.assertFalse(dca_due(1, 12, 1440))
        self.assertTrue(dca_due(336, 12, 1440))

    def test_advance_bars_without_exception(self):
        config = ContributionBarModuloDcaLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            warmup_days=1,
        )
        strategy = ContributionBarModuloDcaLong(config)
        bar_type = config.bar_type
        base_ts = 1_692_566_400_000_000_000
        for i in range(12):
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
            strategy._advance(bar, trade=False)


if __name__ == "__main__":
    unittest.main()
