import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.ema_rsi_pattern_vol_breakout_bracket import (
    EmaRsiPatternVolBreakoutBracket,
    EmaRsiPatternVolBreakoutBracketConfig,
)


def _bar(
    bar_type: BarType,
    open_: float,
    high: float,
    low: float,
    close: float,
    ts: int,
) -> Bar:
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{open_:.2f}"),
        high=Price.from_str(f"{high:.2f}"),
        low=Price.from_str(f"{low:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("100.0000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
        self.config = EmaRsiPatternVolBreakoutBracketConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=self.bar_type,
            ema_length=5,
            long_ema_length=10,
            rsi_length=5,
            atr_length=5,
            warmup_days=30,
        )
        self.strategy = EmaRsiPatternVolBreakoutBracket(self.config)

    def test_config_constructs(self) -> None:
        self.assertEqual(self.config.stop_loss_atr_mult, 1.5)

    def test_advance_numeric_path(self) -> None:
        close = 1000.0
        for index in range(30):
            close += 2.0
            bar = _bar(
                self.bar_type,
                close - 1.0,
                close + 5.0,
                close - 5.0,
                close,
                index,
            )
            result = self.strategy._advance(bar, trade=False)
            if index >= 25:
                self.assertIsNotNone(result)


if __name__ == "__main__":
    unittest.main()
