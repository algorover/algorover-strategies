import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.ema21_50_200_cross_pct_bracket_flip import (
    Ema2150200CrossPctBracketFlip,
    Ema2150200CrossPctBracketFlipConfig,
)


def _bar(bar_type: BarType, close: float, ts: int) -> Bar:
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{close + 10:.2f}"),
        low=Price.from_str(f"{close - 10:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("100.0000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
        self.config = Ema2150200CrossPctBracketFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=self.bar_type,
            short_ma_period=5,
            long_ma_period=8,
            trend_ma_period=12,
        )
        self.strategy = Ema2150200CrossPctBracketFlip(self.config)

    def test_config_constructs(self) -> None:
        self.assertEqual(self.config.take_profit_pct, 0.001667)

    def test_advance_numeric_path(self) -> None:
        close = 60000.0
        for index in range(30):
            close += 200.0
            bullish, bearish = self.strategy._advance(close)
            if index >= 25:
                self.assertIsNotNone(bullish)
                self.assertIsNotNone(bearish)


if __name__ == "__main__":
    unittest.main()
