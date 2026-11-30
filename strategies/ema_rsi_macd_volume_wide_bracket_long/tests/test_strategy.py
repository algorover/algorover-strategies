import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.ema_rsi_macd_volume_wide_bracket_long import (
    EmaRsiMacdVolumeWideBracketLong,
    EmaRsiMacdVolumeWideBracketLongConfig,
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
        self.bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
        self.config = EmaRsiMacdVolumeWideBracketLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=self.bar_type,
            ema_10_length=5,
            ema_20_length=8,
            trend_lookback=15,
            volume_ma_length=10,
            rsi_length=5,
        )
        self.strategy = EmaRsiMacdVolumeWideBracketLong(self.config)

    def test_config_constructs(self) -> None:
        self.assertEqual(self.config.take_profit_close_mult, 2.0)

    def test_advance_numeric_path(self) -> None:
        close = 48000.0
        for index in range(50):
            close += 80.0 if index % 2 else -40.0
            bar = _bar(self.bar_type, close + 150.0, close - 150.0, close, index)
            result = self.strategy._advance(bar, trade=False)
            if index >= 45:
                self.assertIsNotNone(result)


if __name__ == "__main__":
    unittest.main()
