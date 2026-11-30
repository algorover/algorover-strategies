import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.cpr_breakout_momentum_bracket import (
    CprBreakoutMomentumBracket,
    CprBreakoutMomentumBracketConfig,
)


def _bar(bar_type: BarType, high: float, low: float, close: float, ts: int, volume: float = 100.0) -> Bar:
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{high:.2f}"),
        low=Price.from_str(f"{low:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str(f"{volume:.4f}"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
        self.config = CprBreakoutMomentumBracketConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=self.bar_type,
            ema_length=5,
            rsi_length=5,
            volume_ma_length=5,
        )
        self.strategy = CprBreakoutMomentumBracket(self.config)
        self.strategy._cpr.update(52000.0, 48000.0, 50000.0)

    def test_config_constructs(self) -> None:
        self.assertTrue(self.config.enable_divergence)

    def test_advance_numeric_path(self) -> None:
        close = 50000.0
        for index in range(30):
            close += 80.0 if index % 2 else -40.0
            bar = _bar(self.bar_type, close + 120.0, close - 120.0, close, index, volume=150.0 + index)
            self.strategy._advance(bar, trade=False)


if __name__ == "__main__":
    unittest.main()
