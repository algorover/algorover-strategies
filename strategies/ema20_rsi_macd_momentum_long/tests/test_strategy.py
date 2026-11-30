import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.ema20_rsi_macd_momentum_long import (
    Ema20RsiMacdMomentumLong,
    Ema20RsiMacdMomentumLongConfig,
)


def _bar(bar_type: BarType, high: float, low: float, close: float, ts: int) -> Bar:
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{high:.2f}"),
        low=Price.from_str(f"{low:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("100.0000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
        self.config = Ema20RsiMacdMomentumLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=self.bar_type,
            ema_20_length=10,
            ema_50_length=15,
            rsi_length=5,
            macd_fast_length=5,
            macd_slow_length=8,
            macd_signal_length=3,
        )
        self.strategy = Ema20RsiMacdMomentumLong(self.config)

    def test_config_constructs(self) -> None:
        self.assertEqual(self.config.ema_20_length, 10)

    def test_advance_numeric_path(self) -> None:
        close = 55000.0
        for index in range(40):
            close += 400.0 if index % 2 else -150.0
            bar = _bar(self.bar_type, close + 800.0, close - 800.0, close, index)
            result = self.strategy._advance(bar, trade=False)
            if index >= 35:
                self.assertIsNotNone(result)


if __name__ == "__main__":
    unittest.main()
