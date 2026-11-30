import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.fast_rsi_breakout_body_flip import (
    FastRsiBreakoutBodyFlip,
    FastRsiBreakoutBodyFlipConfig,
)


def _bar(bar_type: BarType, close: float, ts: int) -> Bar:
    open_px = close + 0.5 if ts % 2 else close - 0.5
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{open_px:.2f}"),
        high=Price.from_str(f"{max(open_px, close) + 0.8:.2f}"),
        low=Price.from_str(f"{min(open_px, close) - 0.8:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("100.0000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
        self.strategy = FastRsiBreakoutBodyFlip(
            FastRsiBreakoutBodyFlipConfig(
                instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                bar_type=self.bar_type,
            ),
        )

    def test_config_constructs(self) -> None:
        self.assertEqual(self.strategy.config.rsi_period, 14)
        self.assertEqual(self.strategy.config.rsi_bars, 2)
        self.assertEqual(self.strategy.config.body_ema_period, 60)
        self.assertFalse(self.strategy.config.use_minmax)

    def test_advance_numeric_path(self) -> None:
        close = 100.0
        for index in range(70):
            close -= 0.2
            self.strategy._advance(_bar(self.bar_type, close, index), trade=False)
        self.assertTrue(self.strategy._rsi.initialized)
        self.assertTrue(self.strategy._body_ema.initialized)


if __name__ == "__main__":
    unittest.main()
