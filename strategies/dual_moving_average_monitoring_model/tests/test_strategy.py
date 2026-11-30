import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.dual_moving_average_monitoring_model import (
    DualMovingAverageMonitoringModel,
    DualMovingAverageMonitoringModelConfig,
)


class StrategyTests(unittest.TestCase):
    def test_source_defaults_are_constructible(self) -> None:
        config = DualMovingAverageMonitoringModelConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL",
            ),
            trend_fast_period=8,
            trend_slow_period=26,
            macd_fast_period=12,
            macd_slow_period=26,
            macd_signal_period=9,
            long_trail_percent=3.0,
            short_trail_percent=1.0,
            order_fraction=0.30,
            warmup_days=2,
        )
        strategy = DualMovingAverageMonitoringModel(config)
        self.assertEqual(int(strategy.config.trend_fast_period), 8)
        self.assertEqual(float(strategy.config.long_trail_percent), 3.0)

    def test_macd_crossover_requires_transition(self) -> None:
        crossed = DualMovingAverageMonitoringModel.crossed_above(
            previous_left=-0.2,
            previous_right=-0.1,
            current_left=0.1,
            current_right=0.0,
        )
        stayed_above = DualMovingAverageMonitoringModel.crossed_above(
            previous_left=0.2,
            previous_right=0.1,
            current_left=0.3,
            current_right=0.2,
        )
        self.assertTrue(crossed)
        self.assertFalse(stayed_above)

    def test_long_trailing_stop_only_moves_up(self) -> None:
        stop_hit, promoted = DualMovingAverageMonitoringModel.evaluate_long_trailing_stop(
            active_stop=97.0,
            bar_low=98.0,
            bar_close=102.0,
            trail_percent=3.0,
        )
        self.assertFalse(stop_hit)
        self.assertAlmostEqual(promoted, 98.94)

        stop_hit, unchanged = DualMovingAverageMonitoringModel.evaluate_long_trailing_stop(
            active_stop=promoted,
            bar_low=99.0,
            bar_close=100.0,
            trail_percent=3.0,
        )
        self.assertFalse(stop_hit)
        self.assertEqual(unchanged, promoted)

        stop_hit, active = DualMovingAverageMonitoringModel.evaluate_long_trailing_stop(
            active_stop=promoted,
            bar_low=98.5,
            bar_close=101.0,
            trail_percent=3.0,
        )
        self.assertTrue(stop_hit)
        self.assertEqual(active, promoted)

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(path.read_text(encoding="utf-8"))
        values = preset["strategy"]
        config = DualMovingAverageMonitoringModelConfig(
            instrument_id=InstrumentId.from_str(values["instrument_id"]),
            bar_type=BarType.from_str(values["bar_type"]),
            **{
                key: value
                for key, value in values.items()
                if key not in {"instrument_id", "bar_type"}
            },
        )
        strategy = DualMovingAverageMonitoringModel(config)
        self.assertEqual(config.instrument_id, config.bar_type.instrument_id)
        self.assertGreater(int(strategy.config.warmup_days), 0)

    def test_marketplace_version_is_assigned_version(self) -> None:
        path = Path(__file__).parents[1] / "marketplace.json"
        manifest = json.loads(path.read_text(encoding="utf-8"))
        self.assertRegex(manifest["version"], r"^\d+\.\d+\.\d+$")
        self.assertEqual(manifest["slug"], "dual-moving-average-monitoring-model")

    def test_local_discovery(self) -> None:
        resolved = resolve_strategy(
            "dual_moving_average_monitoring_model",
            strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(resolved.strategy_cls, DualMovingAverageMonitoringModel)
        self.assertIs(resolved.config_cls, DualMovingAverageMonitoringModelConfig)


if __name__ == "__main__":
    unittest.main()
