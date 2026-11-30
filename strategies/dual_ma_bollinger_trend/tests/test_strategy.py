import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.dual_ma_bollinger_trend import DualMaBollingerTrend
from strategies.dual_ma_bollinger_trend import DualMaBollingerTrendConfig


class StrategyTests(unittest.TestCase):
    def make_strategy(self, **overrides):
        values = {
            "instrument_id": InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            "bar_type": BarType.from_str(
                "BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL",
            ),
        }
        values.update(overrides)
        return DualMaBollingerTrend(DualMaBollingerTrendConfig(**values))

    def test_fmz_defaults_construct_explicitly(self):
        strategy = self.make_strategy(
            bb_length=20,
            bb_mult=2.0,
            rsi_length=14,
            rsi_oversold=30.0,
            rsi_overbought=70.0,
            order_fraction=0.639246,
            warmup_days=3,
        )
        self.assertEqual(strategy.config.bb_length, 20)
        self.assertEqual(strategy.config.bb_mult, 2.0)
        self.assertEqual(strategy.config.rsi_length, 14)
        self.assertEqual(strategy.config.rsi_oversold, 30.0)
        self.assertEqual(strategy.config.rsi_overbought, 70.0)

    def test_signal_direction_matches_cross_helpers(self):
        strategy = self.make_strategy(bb_length=3, bb_mult=0.5, rsi_length=2)
        strategy._next_rsi = lambda close: 31.0 if close == 0.0 else 69.0
        strategy._previous_rsi = 20.0
        strategy._closes.extend([100.0, 100.0])
        self.assertEqual(strategy._advance(0.0), {"buy": True, "sell": False})

        strategy._previous_rsi = 80.0
        strategy._closes.clear()
        strategy._closes.extend([100.0, 100.0])
        self.assertEqual(strategy._advance(200.0), {"buy": False, "sell": True})

    def test_rsi_uses_wilder_smoothing(self):
        strategy = self.make_strategy(rsi_length=2)
        self.assertIsNone(strategy._next_rsi(10.0))
        self.assertIsNone(strategy._next_rsi(9.0))
        self.assertEqual(strategy._next_rsi(10.0), 50.0)
        self.assertAlmostEqual(strategy._next_rsi(11.0), 75.0)

    def test_default_preset_is_loadable_and_consistent(self):
        package = Path(__file__).resolve().parents[1]
        preset = json.loads((package / "configs" / "default.json").read_text())
        strategy_values = dict(preset["strategy"])
        strategy_values["instrument_id"] = InstrumentId.from_str(
            strategy_values["instrument_id"],
        )
        strategy_values["bar_type"] = BarType.from_str(strategy_values["bar_type"])
        config = DualMaBollingerTrendConfig(**strategy_values)
        self.assertEqual(config.instrument_id, config.bar_type.instrument_id)
        market = preset["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])

    def test_invalid_rsi_threshold_order_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "rsi_oversold"):
            self.make_strategy(rsi_oversold=70.0, rsi_overbought=30.0)


if __name__ == "__main__":
    unittest.main()
