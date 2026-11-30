import unittest
from unittest.mock import MagicMock

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.vwma_fib_bb_rsi_tp_flip import VwmaFibBbRsiTpFlip, VwmaFibBbRsiTpFlipConfig


def _bar(bar_type: BarType, close: float, ts: int) -> Bar:
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{close + 50:.2f}"),
        low=Price.from_str(f"{close - 50:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("1000.0000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
        self.config = VwmaFibBbRsiTpFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=self.bar_type,
            vwma_length=5,
            rsi_length=3,
        )
        self.strategy = VwmaFibBbRsiTpFlip(self.config)

    def test_config_constructs(self) -> None:
        self.assertEqual(self.config.profit_target_pct, 2.0)

    def test_advance_numeric_path(self) -> None:
        close = 50000.0
        for index in range(12):
            close += 100.0
            result = self.strategy._advance(_bar(self.bar_type, close, index), trade=False)
            if index < 4:
                self.assertIsNone(result)

    def test_rsi_exit_uses_nautilus_zero_to_one_scale(self) -> None:
        strategy = VwmaFibBbRsiTpFlip(self.config)
        strategy._entry_price = 50000.0
        strategy._rsi = MagicMock()
        strategy._rsi.initialized = True
        strategy._rsi.value = 0.25
        self.assertTrue(strategy._should_exit_long(50000.0))
        strategy._rsi.value = 0.35
        self.assertFalse(strategy._should_exit_long(50000.0))
        strategy._rsi.value = 0.75
        self.assertTrue(strategy._should_exit_short(50000.0))
        strategy._rsi.value = 0.65
        self.assertFalse(strategy._should_exit_short(50000.0))
        self.assertLess(float(self.config.rsi_exit_long), 0.5)
        self.assertGreater(float(self.config.rsi_exit_short), 0.5)


if __name__ == "__main__":
    unittest.main()
