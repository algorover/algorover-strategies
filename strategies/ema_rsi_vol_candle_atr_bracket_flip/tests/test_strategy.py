import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.ema_rsi_vol_candle_atr_bracket_flip import (
    EmaRsiVolCandleAtrBracketFlip,
    EmaRsiVolCandleAtrBracketFlipConfig,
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
        self.config = EmaRsiVolCandleAtrBracketFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=self.bar_type,
            ema_fast_length=3,
            ema_slow_length=6,
            rsi_length=5,
            volume_ma_length=5,
            atr_length=5,
        )
        self.strategy = EmaRsiVolCandleAtrBracketFlip(self.config)

    def test_config_constructs(self) -> None:
        self.assertEqual(self.config.atr_tp_mult, 3.0)

    def test_advance_numeric_path(self) -> None:
        close = 50000.0
        for index in range(40):
            close += 400.0 if index % 2 else -300.0
            bar = _bar(self.bar_type, close + 600.0, close - 600.0, close, index)
            result = self.strategy._advance(bar, trade=False)
            if index >= 35:
                self.assertIsNotNone(result)


if __name__ == "__main__":
    unittest.main()
