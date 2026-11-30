import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.wami_momentum_stance_flip import WamiMomentumStanceFlip, WamiMomentumStanceFlipConfig


def _bar(bar_type: BarType, o: float, h: float, l: float, c: float, i: int) -> Bar:
    ts = i * 86_400_000_000_000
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
        self.bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
        self.config = WamiMomentumStanceFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=self.bar_type,
            ema_length=5,
            wma_length=3,
            warmup_days=30,
        )
        self.strategy = WamiMomentumStanceFlip(self.config)

    def test_config_constructs(self) -> None:
        self.assertEqual(self.config.trigger, 0.0)

    def test_advance_numeric_path(self) -> None:
        price = 100.0
        for i in range(25):
            c = price + (i % 7) - 3
            result = self.strategy._advance(_bar(self.bar_type, c, c + 1, c - 1, c, i), trade=False)
            self.assertIsNone(result)
        for i in range(25, 40):
            c = price + i * 0.5
            result = self.strategy._advance(_bar(self.bar_type, c, c + 1, c - 1, c, i), trade=True)
            if result is not None:
                self.assertIn(result, (-1, 0, 1))


if __name__ == "__main__":
    unittest.main()
