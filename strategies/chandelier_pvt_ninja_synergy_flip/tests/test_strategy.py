import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.chandelier_pvt_ninja_synergy_flip import (
    ChandelierPvtNinjaSynergyFlip,
    ChandelierPvtNinjaSynergyFlipConfig,
)


def _bar(bar_type: BarType, o: float, h: float, l: float, c: float, ts: int) -> Bar:
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{o:.2f}"),
        high=Price.from_str(f"{h:.2f}"),
        low=Price.from_str(f"{l:.2f}"),
        close=Price.from_str(f"{c:.2f}"),
        volume=Quantity.from_str("100.0000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-2-HOUR-LAST-EXTERNAL")
        self.config = ChandelierPvtNinjaSynergyFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=self.bar_type,
            ema_length=20,
            atr_length=10,
            pvt_signal_length=5,
            ninja_signal_length=5,
        )
        self.strategy = ChandelierPvtNinjaSynergyFlip(self.config)

    def test_config_constructs(self) -> None:
        self.assertEqual(self.config.atr_multiplier, 3.0)

    def test_advance_numeric_path(self) -> None:
        close = 50000.0
        for index in range(50):
            drift = 200.0 if index % 3 == 0 else -100.0
            close += drift
            bar = _bar(
                self.bar_type,
                close - 50.0,
                close + 100.0,
                close - 100.0,
                close,
                index,
            )
            result = self.strategy._advance(bar, trade=False)
            if index >= 45:
                self.assertIsNotNone(result)


if __name__ == "__main__":
    unittest.main()
