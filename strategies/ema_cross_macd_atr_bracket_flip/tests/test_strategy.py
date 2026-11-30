import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.ema_cross_macd_atr_bracket_flip import (
    EmaCrossMacdAtrBracketFlip,
    EmaCrossMacdAtrBracketFlipConfig,
)


def _bar(bar_type: BarType, close: float, ts: int) -> Bar:
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close - 5:.2f}"),
        high=Price.from_str(f"{close + 200:.2f}"),
        low=Price.from_str(f"{close - 200:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("100.0000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
        self.config = EmaCrossMacdAtrBracketFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=self.bar_type,
            short_ema_length=5,
            long_ema_length=3,
            atr_length=5,
            macd_fast_length=5,
            macd_slow_length=6,
            macd_signal_length=3,
        )
        self.strategy = EmaCrossMacdAtrBracketFlip(self.config)

    def test_config_constructs(self) -> None:
        self.assertEqual(self.config.atr_multiplier, 7.0)

    def test_advance_numeric_path(self) -> None:
        close = 50000.0
        last = None
        for index in range(60):
            close += 50.0 if index % 2 else -25.0
            last = self.strategy._advance(_bar(self.bar_type, close, index), trade=False)
        self.assertIsNotNone(last)


if __name__ == "__main__":
    unittest.main()
