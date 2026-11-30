import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.ehlers_smoothed_rsi_band_flip import EhlersSmoothedRsiBandFlip, EhlersSmoothedRsiBandFlipConfig


def _bar(bar_type: BarType, close: float, ts: int) -> Bar:
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{close + 500:.2f}"),
        low=Price.from_str(f"{close - 500:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("100.0000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-30-MINUTE-LAST-EXTERNAL")
        self.config = EhlersSmoothedRsiBandFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=self.bar_type,
            length=5,
        )
        self.strategy = EhlersSmoothedRsiBandFlip(self.config)

    def test_config_constructs(self) -> None:
        self.assertEqual(self.config.top_band, 0.8)

    def test_advance_numeric_path(self) -> None:
        close = 50000.0
        for index in range(20):
            close += 500.0 if index % 2 == 0 else -300.0
            result = self.strategy._advance(_bar(self.bar_type, close, index), trade=False)
            self.assertIsNone(result)
        result = self.strategy._advance(_bar(self.bar_type, close, 20), trade=True)
        self.assertIn(result, (-1, 0, 1))


if __name__ == "__main__":
    unittest.main()
