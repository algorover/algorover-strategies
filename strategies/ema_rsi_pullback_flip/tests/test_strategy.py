import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.ema_rsi_pullback_flip import EmaRsiPullbackFlip, EmaRsiPullbackFlipConfig


def _bar(bar_type: BarType, o: float, h: float, l: float, c: float, i: int) -> Bar:
    ts = i * 1_800_000_000_000
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{o:.2f}"),
        high=Price.from_str(f"{h:.2f}"),
        low=Price.from_str(f"{l:.2f}"),
        close=Price.from_str(f"{c:.2f}"),
        volume=Quantity.from_str("1"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-30-MINUTE-LAST-EXTERNAL")
        self.config = EmaRsiPullbackFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=self.bar_type,
            slow_ema_length=20,
            warmup_days=30,
        )
        self.strategy = EmaRsiPullbackFlip(self.config)

    def test_config_constructs(self) -> None:
        self.assertEqual(self.config.rsi_oversold, 5)

    def test_advance_numeric_path(self) -> None:
        price = 100.0
        for i in range(30):
            c = price + (i % 5) - 2
            signals = self.strategy._advance(
                _bar(self.bar_type, c - 0.5, c + 1, c - 1, c, i),
                trade=False,
            )
            self.assertIsNone(signals)
        for i in range(30, 45):
            c = price + i * 0.2
            signals = self.strategy._advance(
                _bar(self.bar_type, c - 0.5, c + 1, c - 1, c, i),
                trade=i >= 40,
            )
            if signals is not None:
                self.assertIn("enter_long", signals)


if __name__ == "__main__":
    unittest.main()
