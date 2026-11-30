import json
import unittest
from pathlib import Path

from algorover_backtest_core.managed_config import ManagedStrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

from strategies.dual_indicator_oscillation import DualIndicatorOscillation
from strategies.dual_indicator_oscillation import DualIndicatorOscillationConfig
from strategies.dual_indicator_oscillation.strategy import _DualIndicatorCalculator
from strategies.dual_indicator_oscillation.strategy import exit_was_touched
from strategies.dual_indicator_oscillation.strategy import select_entry_signal


class DualIndicatorOscillationTest(unittest.TestCase):
    def test_package_exports_exactly_one_strategy_pair(self) -> None:
        self.assertTrue(issubclass(DualIndicatorOscillationConfig, ManagedStrategyConfig))
        self.assertTrue(issubclass(DualIndicatorOscillation, Strategy))

    def test_source_defaults_are_available_through_explicit_config(self) -> None:
        config = DualIndicatorOscillationConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-1-MINUTE-LAST-EXTERNAL"
            ),
        )
        self.assertEqual(config.fast_k, 14)
        self.assertEqual(config.slow_k, 3)
        self.assertEqual(config.slow_d, 3)
        self.assertEqual(config.oversold, 20.0)
        self.assertEqual(config.overbought, 80.0)
        self.assertEqual(config.rsi_period, 14)
        self.assertEqual(config.stop_loss, 100.0)
        self.assertEqual(config.take_profit, 100.0)

    def test_default_preset_is_loadable_and_internally_consistent(self) -> None:
        config_path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(config_path.read_text(encoding="utf-8"))
        strategy = preset["strategy"]
        market = preset["backtest"]["markets"][0]
        self.assertEqual(strategy["instrument_id"], market["instrument_id"])
        self.assertEqual(strategy["bar_type"], market["bar_type"])
        self.assertLess(strategy["oversold"], strategy["overbought"])
        DualIndicatorOscillationConfig(
            instrument_id=InstrumentId.from_str(strategy["instrument_id"]),
            bar_type=BarType.from_str(strategy["bar_type"]),
            fast_k=strategy["fast_k"],
            slow_k=strategy["slow_k"],
            slow_d=strategy["slow_d"],
            oversold=strategy["oversold"],
            overbought=strategy["overbought"],
            rsi_period=strategy["rsi_period"],
            stop_loss=strategy["stop_loss"],
            take_profit=strategy["take_profit"],
            warmup_days=strategy["warmup_days"],
            initial_capital=strategy["initial_capital"],
            leverage=strategy["leverage"],
            order_fraction=strategy["order_fraction"],
            max_equivalent_leverage=strategy["max_equivalent_leverage"],
            max_total_exposure_fraction=strategy["max_total_exposure_fraction"],
        )

    def test_signal_preserves_strict_source_direction(self) -> None:
        self.assertEqual(select_entry_signal(19.9, 19.9, 20.0, 80.0), 1)
        self.assertEqual(select_entry_signal(80.1, 80.1, 20.0, 80.0), -1)
        self.assertEqual(select_entry_signal(20.0, 19.9, 20.0, 80.0), 0)
        self.assertEqual(select_entry_signal(19.9, 20.0, 20.0, 80.0), 0)
        self.assertEqual(select_entry_signal(80.1, 79.9, 20.0, 80.0), 0)

    def test_close_relative_exit_thresholds_apply_to_each_side(self) -> None:
        self.assertTrue(exit_was_touched(1, 1201.0, 1000.0, 1100.0, 100.0, 100.0))
        self.assertTrue(exit_was_touched(-1, 1200.0, 999.0, 1100.0, 100.0, 100.0))
        self.assertFalse(exit_was_touched(1, 1199.0, 1001.0, 1100.0, 100.0, 100.0))
        self.assertFalse(exit_was_touched(0, 1300.0, 900.0, 1100.0, 100.0, 100.0))

    def test_indicator_warms_stochastic_and_rsi_stages(self) -> None:
        calculator = _DualIndicatorCalculator(3, 2, 2, 3)
        outputs = [
            calculator.update(high, low, close)
            for high, low, close in (
                (2.0, 0.0, 1.0),
                (3.0, 1.0, 2.0),
                (4.0, 1.0, 3.0),
                (5.0, 2.0, 4.0),
                (6.0, 3.0, 5.0),
            )
        ]
        self.assertIsNone(outputs[2][0])
        self.assertIsNotNone(outputs[3][0])
        self.assertIsNone(outputs[3][1])
        self.assertIsNotNone(outputs[4][1])
        self.assertIsNotNone(outputs[3][2])


if __name__ == "__main__":
    unittest.main()
