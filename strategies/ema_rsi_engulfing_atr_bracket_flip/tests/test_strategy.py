import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.ema_rsi_engulfing_atr_bracket_flip import (
    EmaRsiEngulfingAtrBracketFlip,
    EmaRsiEngulfingAtrBracketFlipConfig,
)


class PackageTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = EmaRsiEngulfingAtrBracketFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        strategy = EmaRsiEngulfingAtrBracketFlip(config)
        self.assertEqual(strategy.config.fast_ema_length, 50)

    def test_advance_numeric_path(self) -> None:
        config = EmaRsiEngulfingAtrBracketFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            fast_ema_length=5,
            slow_ema_length=10,
            rsi_length=5,
            atr_length=5,
        )
        strategy = EmaRsiEngulfingAtrBracketFlip(config)
        bar_type = config.bar_type
        close = 50000.0
        for index in range(260):
            close += 10.0
            bar = Bar(
                bar_type=bar_type,
                open=Price.from_str(f"{close - 5:.2f}"),
                high=Price.from_str(f"{close + 20:.2f}"),
                low=Price.from_str(f"{close - 20:.2f}"),
                close=Price.from_str(f"{close:.2f}"),
                volume=Quantity.from_str("10"),
                ts_event=index + 1,
                ts_init=index + 1,
            )
            long_sig, short_sig = strategy._advance(bar, trade=True)
            self.assertIsInstance(long_sig, bool)
            self.assertIsInstance(short_sig, bool)
        self.assertTrue(strategy._fast.initialized)
        self.assertTrue(strategy._slow.initialized)
        self.assertTrue(strategy._rsi.initialized)
        self.assertTrue(strategy._atr.initialized)


if __name__ == "__main__":
    unittest.main()
