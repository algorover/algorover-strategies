import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.hybrid_zscore_bb_revert_long import (
    HybridZscoreBbRevertLong,
    HybridZscoreBbRevertLongConfig,
)


class PackageTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = HybridZscoreBbRevertLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        strategy = HybridZscoreBbRevertLong(config)
        self.assertEqual(strategy.config.threshold_low, -1.5)

    def test_advance_numeric_path(self) -> None:
        config = HybridZscoreBbRevertLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            sma_length=5,
            lookback_period=8,
        )
        strategy = HybridZscoreBbRevertLong(config)
        bar_type = config.bar_type
        close = 50000.0
        for index in range(15):
            close += (-1) ** index * 300.0
            bar = Bar(
                bar_type=bar_type,
                open=Price.from_str(f"{close - 50:.2f}"),
                high=Price.from_str(f"{close + 100:.2f}"),
                low=Price.from_str(f"{close - 100:.2f}"),
                close=Price.from_str(f"{close:.2f}"),
                volume=Quantity.from_str("100"),
                ts_event=index + 1,
                ts_init=index + 1,
            )
            strategy._advance(bar.close.as_double())
        signals = strategy._advance(close)
        self.assertIsNotNone(signals)
        self.assertEqual(len(signals), 2)


if __name__ == "__main__":
    unittest.main()
