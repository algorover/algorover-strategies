import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.ema_vwap_sma_filter_cross_exit_flip import (
    EmaVwapSmaFilterCrossExitFlip,
    EmaVwapSmaFilterCrossExitFlipConfig,
)


def _bar(bar_type: BarType, close: float, ts: int, *, low: float | None = None, high: float | None = None) -> Bar:
    lo = low if low is not None else close - 5.0
    hi = high if high is not None else close + 5.0
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{hi:.2f}"),
        low=Price.from_str(f"{lo:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("100.0000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.bar_type = BarType.from_str("ETHUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
        self.config = EmaVwapSmaFilterCrossExitFlipConfig(
            instrument_id=InstrumentId.from_str("ETHUSDT-PERP.BINANCE"),
            bar_type=self.bar_type,
            entry_ema_short=3,
            entry_ema_long=5,
            exit_ema_short=3,
            exit_ema_long=4,
            filter_sma_length=8,
        )
        self.strategy = EmaVwapSmaFilterCrossExitFlip(self.config)

    def test_config_constructs(self) -> None:
        self.assertEqual(self.config.order_fraction, 0.3)

    def test_advance_numeric_path(self) -> None:
        close = 3000.0
        for index in range(8 + 10):
            close += 20.0
            bar = _bar(self.bar_type, close, index + 1)
            state = self.strategy._advance(bar, trade=True)
            if index >= 8 + 2:
                self.assertIsNotNone(state)


if __name__ == "__main__":
    unittest.main()
