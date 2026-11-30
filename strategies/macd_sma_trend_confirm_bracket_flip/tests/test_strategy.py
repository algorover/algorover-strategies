import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.macd_sma_trend_confirm_bracket_flip import (
    MacdSmaTrendConfirmBracketFlip,
    MacdSmaTrendConfirmBracketFlipConfig,
)


class PackageTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = MacdSmaTrendConfirmBracketFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        MacdSmaTrendConfirmBracketFlip(config)

    def test_advance_numeric_path(self) -> None:
        config = MacdSmaTrendConfirmBracketFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            macd_fast=5,
            macd_slow=8,
            macd_signal=4,
            trend_sma_length=6,
        )
        strategy = MacdSmaTrendConfirmBracketFlip(config)
        bar_type = config.bar_type
        close = 50000.0
        for index in range(20):
            close += 15.0
            bar = Bar(
                bar_type=bar_type,
                open=Price.from_str(f"{close - 5:.2f}"),
                high=Price.from_str(f"{close + 10:.2f}"),
                low=Price.from_str(f"{close - 10:.2f}"),
                close=Price.from_str(f"{close:.2f}"),
                volume=Quantity.from_str("5"),
                ts_event=index + 1,
                ts_init=index + 1,
            )
            result = strategy._advance(bar, trade=True)
            if index >= 12:
                self.assertIsNotNone(result)


if __name__ == "__main__":
    unittest.main()
