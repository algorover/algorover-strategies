import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.vwma_fib764_rsi_mean_revert_bracket_flip import (
    VwmaFib764RsiMeanRevertBracketFlip,
    VwmaFib764RsiMeanRevertBracketFlipConfig,
)


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = VwmaFib764RsiMeanRevertBracketFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-MINUTE-LAST-EXTERNAL"),
        )
        strategy = VwmaFib764RsiMeanRevertBracketFlip(config)
        self.assertEqual(strategy.config.vwma_length, 200)

    def test_advance_synthetic_bars(self):
        config = VwmaFib764RsiMeanRevertBracketFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-MINUTE-LAST-EXTERNAL"),
            vwma_length=20,
            rsi_length=5,
            warmup_days=5,
        )
        strategy = VwmaFib764RsiMeanRevertBracketFlip(config)
        bar_type = config.bar_type
        for i in range(3000):
            price = 100.0 + (i % 50) * 0.5
            bar = Bar(
                bar_type=bar_type,
                open=Price.from_str(f"{price:.2f}"),
                high=Price.from_str(f"{price + 2:.2f}"),
                low=Price.from_str(f"{price - 2:.2f}"),
                close=Price.from_str(f"{price + 0.2:.2f}"),
                volume=Quantity.from_str(f"{1.0 + (i % 10):.1f}"),
                ts_event=i + 1,
                ts_init=i + 1,
            )
            result = strategy._advance(bar, trade=False)
            self.assertIsInstance(result, tuple)
            self.assertEqual(len(result), 4)


if __name__ == "__main__":
    unittest.main()
