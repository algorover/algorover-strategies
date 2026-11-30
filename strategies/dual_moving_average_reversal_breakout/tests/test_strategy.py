import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.dual_moving_average_reversal_breakout import (
    DualMovingAverageReversalBreakout,
    DualMovingAverageReversalBreakoutConfig,
)
from strategies.dual_moving_average_reversal_breakout.strategy import (
    _divergence_state,
    _reversal_state,
)


class StrategyTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self):
        config = DualMovingAverageReversalBreakoutConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-3-MINUTE-LAST-EXTERNAL"),
            reversal_length=14,
            k_smoothing=1,
            d_length=3,
            level=50.0,
            divergence_length=14,
            sell_zone=0.54,
            buy_zone=0.03,
            trade_reverse=False,
        )
        strategy = DualMovingAverageReversalBreakout(config)
        self.assertEqual(strategy.config.reversal_length, 14)
        self.assertEqual(strategy.config.k_smoothing, 1)
        self.assertEqual(strategy.config.d_length, 3)
        self.assertEqual(strategy.config.level, 50.0)
        self.assertEqual(strategy.config.divergence_length, 14)
        self.assertEqual(strategy.config.sell_zone, 0.54)
        self.assertEqual(strategy.config.buy_zone, 0.03)
        self.assertFalse(strategy.config.trade_reverse)

    def test_persistent_component_signal_direction(self):
        self.assertEqual(_reversal_state(90.0, 95.0, 100.0, 60.0, 65.0, 50.0, 0), 1)
        self.assertEqual(_reversal_state(100.0, 95.0, 90.0, 40.0, 35.0, 50.0, 0), -1)
        self.assertEqual(_reversal_state(90.0, 91.0, 92.0, 50.0, 50.0, 50.0, -1), -1)
        self.assertEqual(_divergence_state(100.0, 100.02, 0.54, 0.03, 0), 1)
        self.assertEqual(_divergence_state(100.0, 101.0, 0.54, 0.03, 0), -1)
        self.assertEqual(_divergence_state(100.0, 100.2, 0.54, 0.03, -1), -1)

    def test_recommended_preset_is_loadable_and_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_values = payload["strategy"]
        config = DualMovingAverageReversalBreakoutConfig(
            **{
                **strategy_values,
                "instrument_id": InstrumentId.from_str(strategy_values["instrument_id"]),
                "bar_type": BarType.from_str(strategy_values["bar_type"]),
            },
        )
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertEqual(config.bar_type.instrument_id, config.instrument_id)
        self.assertGreater(config.warmup_days, 0)


if __name__ == "__main__":
    unittest.main()
