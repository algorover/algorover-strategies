import importlib
import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.dual_trend_lines_intelligent_tracking import DualTrendLinesIntelligentTracking
from strategies.dual_trend_lines_intelligent_tracking import DualTrendLinesIntelligentTrackingConfig
from strategies.dual_trend_lines_intelligent_tracking.strategy import _SignalState
from strategies.dual_trend_lines_intelligent_tracking.strategy import _linreg_endpoint
from strategies.dual_trend_lines_intelligent_tracking.strategy import _long_exit_reason


class StrategyTests(unittest.TestCase):
    def test_source_defaults_construct_explicitly(self):
        config = DualTrendLinesIntelligentTrackingConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-4-HOUR-LAST-EXTERNAL"),
            fast_length=25,
            slow_length=100,
            take_profit_1_pct=15.0,
            take_profit_1_qty_pct=20.0,
            take_profit_2_pct=30.0,
            take_profit_2_qty_pct=20.0,
            stop_loss_pct=5.0,
            atr_multiplier=3.5,
            atr_period=8,
            order_fraction=1.0,
            warmup_days=30,
        )
        strategy = DualTrendLinesIntelligentTracking(config)
        self.assertEqual(strategy.config.fast_length, 25)
        self.assertEqual(strategy.config.slow_length, 100)
        self.assertEqual(strategy.config.atr_period, 8)

    def test_linreg_endpoint_tracks_linear_series(self):
        self.assertAlmostEqual(_linreg_endpoint([10.0, 12.0, 14.0, 16.0]), 16.0)

    def test_signal_state_reproduces_bullish_cross_and_trail_filter(self):
        state = _SignalState(fast_length=2, slow_length=4, atr_period=2, atr_multiplier=10.0)
        signals = []
        for close in [10.0, 10.0, 10.0, 10.0, 9.0, 8.0, 7.0, 6.0, 5.0, 5.2]:
            signals.append(state.update(close + 0.25, close - 0.25, close))
        self.assertTrue(any(entry for entry, _, _ in signals))

    def test_exit_reasons_preserve_source_priority(self):
        self.assertEqual(_long_exit_reason(94.0, 100.0, 95.0, True, 5.0), "atr_trail")
        self.assertEqual(_long_exit_reason(100.0, 100.0, 95.0, True, 5.0), "trend_cross")
        self.assertEqual(_long_exit_reason(94.9, 100.0, 90.0, False, 5.0), "fixed_stop")
        self.assertIsNone(_long_exit_reason(100.0, 100.0, 95.0, False, 5.0))

    def test_default_preset_is_loadable_and_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_data = payload["strategy"]
        config = DualTrendLinesIntelligentTrackingConfig(
            instrument_id=InstrumentId.from_str(strategy_data.pop("instrument_id")),
            bar_type=BarType.from_str(strategy_data.pop("bar_type")),
            **strategy_data,
        )
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertLessEqual(config.take_profit_1_qty_pct + config.take_profit_2_qty_pct, 100.0)

    def test_package_exports_exactly_one_config_and_strategy(self):
        module = importlib.import_module("strategies.dual_trend_lines_intelligent_tracking")
        config_types = [
            value for value in vars(module).values()
            if isinstance(value, type) and issubclass(value, DualTrendLinesIntelligentTrackingConfig)
        ]
        strategy_types = [
            value for value in vars(module).values()
            if isinstance(value, type) and issubclass(value, DualTrendLinesIntelligentTracking)
        ]
        self.assertEqual(config_types, [DualTrendLinesIntelligentTrackingConfig])
        self.assertEqual(strategy_types, [DualTrendLinesIntelligentTracking])

    def test_discovery_resolves_package(self):
        descriptor = resolve_strategy(
            "dual_trend_lines_intelligent_tracking",
            strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(descriptor.strategy_cls, DualTrendLinesIntelligentTracking)
        self.assertIs(descriptor.config_cls, DualTrendLinesIntelligentTrackingConfig)


if __name__ == "__main__":
    unittest.main()
