import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.ema_rsi_scalp_flip import EmaRsiScalpFlip, EmaRsiScalpFlipConfig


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
        self.config = EmaRsiScalpFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=self.bar_type,
            fast_length=3,
            slow_length=5,
            rsi_length=5,
        )
        self.strategy = EmaRsiScalpFlip(self.config)

    def test_config_constructs(self) -> None:
        self.assertEqual(self.config.fast_length, 3)

    def test_advance_numeric_path(self) -> None:
        close = 42000.0
        for index in range(30):
            close += 100.0 if index % 2 else -80.0
            bar = _bar(
                self.bar_type,
                high=close + 50.0,
                low=close - 50.0,
                close=close,
                ts=index,
            )
            buy, sell = self.strategy._advance(bar, trade=True)
            if index >= 20:
                self.assertIsInstance(buy, bool)
                self.assertIsInstance(sell, bool)


if __name__ == "__main__":
    unittest.main()
