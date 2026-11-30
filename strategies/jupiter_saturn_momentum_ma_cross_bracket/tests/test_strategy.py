import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.jupiter_saturn_momentum_ma_cross_bracket import (
    JupiterSaturnMomentumMaCrossBracket,
    JupiterSaturnMomentumMaCrossBracketConfig,
)


def _bar(bar_type: BarType, close: float, ts: int) -> Bar:
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{close + 5:.2f}"),
        low=Price.from_str(f"{close - 5:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("100.0000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-MINUTE-LAST-EXTERNAL")
        self.config = JupiterSaturnMomentumMaCrossBracketConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=self.bar_type,
            fast_ma_length=5,
            slow_ma_length=12,
            momentum_lookback=20,
            momentum_ema_length=5,
        )
        self.strategy = JupiterSaturnMomentumMaCrossBracket(self.config)

    def test_config_constructs(self) -> None:
        self.assertEqual(self.config.order_fraction, 0.30)

    def test_advance_numeric_path(self) -> None:
        close = 60000.0
        for index in range(25):
            close += 10.0 + (index % 3)
            bar = _bar(self.bar_type, close, index + 1)
            signals = self.strategy._advance(bar, trade=True)
            if index >= 20:
                self.assertIsNotNone(signals)


if __name__ == "__main__":
    unittest.main()
