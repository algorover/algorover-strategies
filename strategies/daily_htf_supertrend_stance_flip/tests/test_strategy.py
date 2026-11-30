import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.daily_htf_supertrend_stance_flip import (
    DailyHtfSupertrendStanceFlip,
    DailyHtfSupertrendStanceFlipConfig,
)


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = DailyHtfSupertrendStanceFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            htf_bar_spec="3-DAY-LAST-EXTERNAL",
            atr_period=3,
        )
        DailyHtfSupertrendStanceFlip(config)

    def test_htf_advance_path(self):
        config = DailyHtfSupertrendStanceFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            htf_bar_spec="3-DAY-LAST-EXTERNAL",
            atr_period=3,
        )
        strategy = DailyHtfSupertrendStanceFlip(config)
        htf_type = strategy.htf_bar_type
        for i in range(15):
            close = 100.0 + i
            bar = Bar(
                bar_type=htf_type,
                open=Price.from_str(f"{close - 0.5:.2f}"),
                high=Price.from_str(f"{close + 1.0:.2f}"),
                low=Price.from_str(f"{close - 1.0:.2f}"),
                close=Price.from_str(f"{close:.2f}"),
                volume=Quantity.from_str("100"),
                ts_event=i + 1,
                ts_init=i + 1,
            )
            strategy._advance_htf(bar)
        self.assertIn(strategy._htf_dir, (-1, 1, None))
        ltf = Bar(
            bar_type=config.bar_type,
            open=Price.from_str("100.00"),
            high=Price.from_str("101.00"),
            low=Price.from_str("99.00"),
            close=Price.from_str("100.50"),
            volume=Quantity.from_str("100"),
            ts_event=20,
            ts_init=20,
        )
        result = strategy._advance_ltf(ltf, trade=True)
        if strategy._htf_dir is not None:
            self.assertIsNotNone(result)


if __name__ == "__main__":
    unittest.main()
