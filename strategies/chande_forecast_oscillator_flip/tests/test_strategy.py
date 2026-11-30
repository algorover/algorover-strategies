import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.chande_forecast_oscillator_flip import (
    ChandeForecastOscillatorFlip,
    ChandeForecastOscillatorFlipConfig,
)


def _bar(bar_type: BarType, close: float, ts: int) -> Bar:
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{close + 1:.2f}"),
        low=Price.from_str(f"{close - 1:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("100.0000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
        self.config = ChandeForecastOscillatorFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=self.bar_type,
            length=5,
            warmup_days=30,
        )
        self.strategy = ChandeForecastOscillatorFlip(self.config)

    def test_config_constructs(self) -> None:
        self.assertEqual(self.config.length, 5)

    def test_advance_numeric_path(self) -> None:
        close = 100.0
        for index in range(25):
            close += 0.5 if index % 2 else -0.3
            result = self.strategy._advance(_bar(self.bar_type, close, index), trade=False)
            if index >= 20:
                self.assertIsNotNone(result)


if __name__ == "__main__":
    unittest.main()
