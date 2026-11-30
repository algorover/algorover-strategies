import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.leveraged_rsi_strategy import (
    LeveragedRsiStrategy,
    LeveragedRsiStrategyConfig,
)


class LeveragedRsiStrategyTests(unittest.TestCase):
    def _config(self, **overrides) -> LeveragedRsiStrategyConfig:
        values = {
            "instrument_id": InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            "bar_type": BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            "rsi_length": 14,
            "oversold": 30.0,
            "overbought": 70.0,
            "precision": 1,
            "warmup_days": 15,
            "initial_capital": 1000000.0,
            "leverage": 1.0,
            "order_fraction": 1.0,
            "max_equivalent_leverage": 1.0,
            "max_total_exposure_fraction": 1.0,
        }
        values.update(overrides)
        return LeveragedRsiStrategyConfig(**values)

    def test_fmz_defaults_construct_explicitly(self):
        strategy = LeveragedRsiStrategy(self._config())
        self.assertEqual(strategy.config.rsi_length, 14)
        self.assertEqual(strategy.config.oversold, 30.0)
        self.assertEqual(strategy.config.overbought, 70.0)
        self.assertEqual(strategy.config.precision, 1)
        self.assertEqual(strategy.config.leverage, 1)

    def test_rsi_crosses_preserve_source_direction(self):
        strategy = LeveragedRsiStrategy(
            self._config(rsi_length=2, oversold=30.0, overbought=70.0)
        )
        signals = [strategy._advance_close(close) for close in (100.0, 90.0, 80.0, 90.0)]
        self.assertEqual(signals[-1], (True, False))

        strategy = LeveragedRsiStrategy(
            self._config(rsi_length=2, oversold=30.0, overbought=70.0)
        )
        signals = [strategy._advance_close(close) for close in (80.0, 90.0, 100.0, 90.0)]
        self.assertEqual(signals[-1], (False, True))

    def test_contract_rounding_uses_source_precision_rounded_down(self):
        # V3: round down (source used half-up) so a rounded order never exceeds the cap.
        self.assertEqual(LeveragedRsiStrategy._round_contracts(12.34, 1), 12.3)
        self.assertEqual(LeveragedRsiStrategy._round_contracts(12.39, 1), 12.3)
        self.assertEqual(LeveragedRsiStrategy._round_contracts(149.0, -2), 100.0)
        self.assertEqual(LeveragedRsiStrategy._round_contracts(-2.0, 1), 0.0)

    def test_default_preset_is_loadable_and_internally_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(path.read_text(encoding="utf-8"))
        strategy_values = preset["strategy"]
        config = LeveragedRsiStrategyConfig(**strategy_values)
        market = preset["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertTrue(str(config.bar_type).startswith(f"{config.instrument_id}-"))
        self.assertGreaterEqual(config.warmup_days, config.rsi_length + 1)


if __name__ == "__main__":
    unittest.main()
