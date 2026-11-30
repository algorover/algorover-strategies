import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.ema_rsi_drawdown_bracket_long import (
    EmaRsiDrawdownBracketLong,
    EmaRsiDrawdownBracketLongConfig,
)


class EmaRsiDrawdownBracketLongTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = EmaRsiDrawdownBracketLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-2-HOUR-LAST-EXTERNAL"),
        )
        strategy = EmaRsiDrawdownBracketLong(config)
        self.assertEqual(strategy.config.rsi_threshold, 50.0)

    def test_advance_numeric_path(self) -> None:
        config = EmaRsiDrawdownBracketLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-2-HOUR-LAST-EXTERNAL"),
            ema_length=5,
            rsi_length=5,
        )
        strategy = EmaRsiDrawdownBracketLong(config)
        close = 100.0
        for index in range(30):
            close += 0.8
            bar = Bar(
                bar_type=config.bar_type,
                open=Price.from_str(f"{close - 0.1:.2f}"),
                high=Price.from_str(f"{close + 0.5:.2f}"),
                low=Price.from_str(f"{close - 0.5:.2f}"),
                close=Price.from_str(f"{close:.2f}"),
                volume=Quantity.from_str("1"),
                ts_event=index + 1,
                ts_init=index + 1,
            )
            long_cond, exit_cond = strategy._advance(bar, trade=True)
            if long_cond is not None:
                self.assertIsInstance(exit_cond, bool)
                break
        else:
            self.fail("expected indicators to initialize")


if __name__ == "__main__":
    unittest.main()
