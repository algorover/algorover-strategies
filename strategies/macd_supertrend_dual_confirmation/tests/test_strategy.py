import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.macd_supertrend_dual_confirmation import (
    MacdSupertrendDualConfirmation,
    MacdSupertrendDualConfirmationConfig,
)
from strategies.macd_supertrend_dual_confirmation.strategy import _Supertrend, crossover


class PackageTests(unittest.TestCase):
    def test_fmz_source_defaults_construct(self) -> None:
        config = MacdSupertrendDualConfirmationConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            supertrend_factor=2.0,
            supertrend_atr_length=20,
            macd_fast_length=12,
            macd_slow_length=26,
            macd_signal_smoothing=9,
            stop_loss_pct=0.5,
            take_profit_pct=99.99,
        )
        strategy = MacdSupertrendDualConfirmation(config)
        self.assertEqual(strategy.config.supertrend_atr_length, 20)
        self.assertEqual(strategy.config.take_profit_pct, 99.99)

    def test_default_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        values = payload["strategy"]
        config = MacdSupertrendDualConfirmationConfig(
            instrument_id=InstrumentId.from_str(values.pop("instrument_id")),
            bar_type=BarType.from_str(values.pop("bar_type")),
            **values,
        )
        self.assertLess(config.macd_fast_length, config.macd_slow_length)
        self.assertGreater(config.warmup_days * 24, config.macd_slow_length)
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])

    def test_crossover_matches_pine_semantics(self) -> None:
        self.assertTrue(crossover(-1.0, 0.0, 1.0, 0.0))
        self.assertTrue(crossover(0.0, 0.0, 0.1, 0.0))
        self.assertFalse(crossover(1.0, 0.0, 2.0, 0.0))

    def test_custom_supertrend_uses_sma_true_range_and_direction(self) -> None:
        indicator = _Supertrend(period=2, multiplier=2.0)
        indicator.update_raw(high=11.0, low=9.0, close=10.0)
        indicator.update_raw(high=12.0, low=10.0, close=11.5)
        self.assertTrue(indicator.initialized)
        self.assertEqual(indicator.value, 10.0)
        self.assertEqual(indicator.direction, 1)

    def test_invalid_macd_period_order_is_rejected(self) -> None:
        config = MacdSupertrendDualConfirmationConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            macd_fast_length=26,
            macd_slow_length=12,
        )
        with self.assertRaisesRegex(ValueError, "macd_fast_length"):
            MacdSupertrendDualConfirmation(config)


if __name__ == "__main__":
    unittest.main()
