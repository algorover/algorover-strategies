import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.ema_rsi_stoch_combo_flip import (
    EmaRsiStochComboFlip,
    EmaRsiStochComboFlipConfig,
)


def _bar(bar_type: BarType, open_: float, high: float, low: float, close: float, ts: int) -> Bar:
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{open_:.2f}"),
        high=Price.from_str(f"{high:.2f}"),
        low=Price.from_str(f"{low:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("200.0000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-3-DAY-LAST-EXTERNAL")
        self.config = EmaRsiStochComboFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=self.bar_type,
            ema_5_length=3,
            ema_9_length=4,
            ema_13_length=5,
            ema_21_length=6,
            ema_34_length=7,
            rsi_length=5,
            stoch_length=5,
        )
        self.strategy = EmaRsiStochComboFlip(self.config)

    def test_config_constructs(self) -> None:
        self.assertEqual(self.config.stoch_smooth, 3)

    def test_advance_numeric_path(self) -> None:
        close = 60000.0
        last = None
        for index in range(50):
            close += 500.0 if index % 2 else -300.0
            bar = _bar(
                self.bar_type,
                open_=close - 200.0,
                high=close + 800.0,
                low=close - 800.0,
                close=close,
                ts=index,
            )
            last = self.strategy._advance(bar, trade=False)
        self.assertIsNotNone(last)


if __name__ == "__main__":
    unittest.main()
