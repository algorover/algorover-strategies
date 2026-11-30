import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.ci_ema_rsi_regime_bracket_flip import (
    CiEmaRsiRegimeBracketFlip,
    CiEmaRsiRegimeBracketFlipConfig,
)


class PackageTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = CiEmaRsiRegimeBracketFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        strategy = CiEmaRsiRegimeBracketFlip(config)
        self.assertEqual(strategy.config.ci_length, 11)

    def test_advance_numeric_path(self) -> None:
        config = CiEmaRsiRegimeBracketFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            ci_length=5,
            rsi_length=5,
            fast_ema_length=3,
            slow_ema_length=5,
        )
        strategy = CiEmaRsiRegimeBracketFlip(config)
        close = 50000.0
        for index in range(30):
            close += 5.0
            bar = Bar(
                bar_type=config.bar_type,
                open=Price.from_str(f"{close - 2:.2f}"),
                high=Price.from_str(f"{close + 10:.2f}"),
                low=Price.from_str(f"{close - 10:.2f}"),
                close=Price.from_str(f"{close:.2f}"),
                volume=Quantity.from_str("5"),
                ts_event=index + 1,
                ts_init=index + 1,
            )
            strategy._advance(bar, trade=False)
        self.assertTrue(strategy._fast.initialized)


if __name__ == "__main__":
    unittest.main()
