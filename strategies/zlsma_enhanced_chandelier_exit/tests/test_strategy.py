import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.zlsma_enhanced_chandelier_exit import ZlsmaEnhancedChandelierExit
from strategies.zlsma_enhanced_chandelier_exit import ZlsmaEnhancedChandelierExitConfig
from strategies.zlsma_enhanced_chandelier_exit.strategy import _evaluate_signals
from strategies.zlsma_enhanced_chandelier_exit.strategy import _linear_regression


class StrategyTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self):
        config = ZlsmaEnhancedChandelierExitConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            atr_period=1,
            atr_multiplier=2.0,
            use_close_extremums=True,
            zlsma_length=50,
            zlsma_offset=0,
            rvol_length=20,
            rvol_threshold=1.5,
        )
        strategy = ZlsmaEnhancedChandelierExit(config)
        self.assertEqual(strategy.config.atr_period, 1)
        self.assertEqual(strategy.config.zlsma_length, 50)
        self.assertEqual(strategy.config.rvol_threshold, 1.5)

    def test_linear_regression_matches_endpoint_and_offset(self):
        from collections import deque

        values = deque([1.0, 2.0, 3.0, 4.0])
        self.assertAlmostEqual(_linear_regression(values, 0), 4.0)
        self.assertAlmostEqual(_linear_regression(values, 1), 3.0)

    def test_signal_direction_volume_filter_and_exits(self):
        self.assertEqual(
            _evaluate_signals(1, -1, 105.0, 100.0, 1.6, 1.5),
            (True, False, False, True),
        )
        self.assertEqual(
            _evaluate_signals(-1, 1, 95.0, 100.0, 1.6, 1.5),
            (False, True, True, False),
        )
        self.assertEqual(
            _evaluate_signals(1, -1, 105.0, 100.0, 1.5, 1.5),
            (False, False, False, True),
        )

    def test_recommended_preset_is_loadable_and_consistent(self):
        preset_path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(preset_path.read_text(encoding="utf-8"))
        strategy_data = preset["strategy"]
        config = ZlsmaEnhancedChandelierExitConfig(
            instrument_id=InstrumentId.from_str(strategy_data["instrument_id"]),
            bar_type=BarType.from_str(strategy_data["bar_type"]),
            **{
                key: value
                for key, value in strategy_data.items()
                if key not in {"instrument_id", "bar_type"}
            },
        )
        self.assertEqual(config.bar_type.instrument_id, config.instrument_id)
        self.assertEqual(preset["backtest"]["markets"][0]["instrument_id"], str(config.instrument_id))
        self.assertEqual(preset["backtest"]["markets"][0]["bar_type"], str(config.bar_type))
        self.assertFalse(preset["backtest"]["download"])


if __name__ == "__main__":
    unittest.main()
