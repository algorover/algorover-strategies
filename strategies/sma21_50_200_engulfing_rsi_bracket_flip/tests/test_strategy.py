import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.sma21_50_200_engulfing_rsi_bracket_flip import Sma21_50_200EngulfingRsiBracketFlip, Sma21_50_200EngulfingRsiBracketFlipConfig


class PackageTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = Sma21_50_200EngulfingRsiBracketFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-MINUTE-LAST-EXTERNAL"),
        )
        strategy = Sma21_50_200EngulfingRsiBracketFlip(config)
        self.assertEqual(strategy.config.order_fraction, 0.3)

    def test_advance_numeric_path(self) -> None:
        config = Sma21_50_200EngulfingRsiBracketFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-MINUTE-LAST-EXTERNAL"),
        )
        strategy = Sma21_50_200EngulfingRsiBracketFlip(config)
        bar_type = config.bar_type
        close = 400.0
        for index in range(3000):
            close += 0.2 if index % 2 == 0 else -0.1
            bar = Bar(
                bar_type=bar_type,
                open=Price.from_str(f"{close - 0.15:.4f}"),
                high=Price.from_str(f"{close + 0.5:.4f}"),
                low=Price.from_str(f"{close - 0.5:.4f}"),
                close=Price.from_str(f"{close:.4f}"),
                volume=Quantity.from_str("25"),
                ts_event=index + 1,
                ts_init=index + 1,
            )
            result = strategy._advance(bar, trade=False)
            self.assertIsNotNone(result)


if __name__ == "__main__":
    unittest.main()
