import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.fast_rsi_color_reversal_flip import (
    FastRsiColorReversalFlip,
    FastRsiColorReversalFlipConfig,
)


def _bar(bar_type: BarType, o: float, c: float, ts: int) -> Bar:
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{o:.2f}"),
        high=Price.from_str(f"{max(o, c) + 0.5:.2f}"),
        low=Price.from_str(f"{min(o, c) - 0.5:.2f}"),
        close=Price.from_str(f"{c:.2f}"),
        volume=Quantity.from_str("100.0000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
        self.strategy = FastRsiColorReversalFlip(
            FastRsiColorReversalFlipConfig(
                instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                bar_type=self.bar_type,
                fast_rsi_period=7,
                color_bars=4,
            ),
        )

    def test_config_constructs(self) -> None:
        self.assertEqual(self.strategy.config.rsi_limit, 30)

    def test_advance_numeric_path(self) -> None:
        close = 100.0
        for index in range(30):
            close -= 0.5
            bar = _bar(self.bar_type, close + 0.2, close, index)
            self.strategy._advance(bar, trade=False)
        self.assertTrue(self.strategy._rsi.initialized)
        self.assertGreaterEqual(len(self.strategy._bar_dirs), 4)


if __name__ == "__main__":
    unittest.main()
