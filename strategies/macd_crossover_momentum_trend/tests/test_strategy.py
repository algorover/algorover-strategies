import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies import macd_crossover_momentum_trend as strategy_package
from strategies.macd_crossover_momentum_trend import MacdCrossoverMomentumTrend
from strategies.macd_crossover_momentum_trend import MacdCrossoverMomentumTrendConfig
from strategies.macd_crossover_momentum_trend.strategy import macd_crossover_signal


class PackageTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self):
        config = MacdCrossoverMomentumTrendConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-2-HOUR-LAST-EXTERNAL"),
            fast_period=12,
            slow_period=26,
            signal_period=9,
        )
        strategy = MacdCrossoverMomentumTrend(config)
        self.assertEqual(strategy.config.fast_period, 12)
        self.assertEqual(strategy.config.slow_period, 26)
        self.assertEqual(strategy.config.signal_period, 9)

    def test_crossover_direction_matches_source(self):
        self.assertEqual(macd_crossover_signal(-0.1, 0.0, 0.1, 0.0), 1)
        self.assertEqual(macd_crossover_signal(0.1, 0.0, -0.1, 0.0), -1)
        self.assertEqual(macd_crossover_signal(0.2, 0.1, 0.3, 0.1), 0)

    def test_equal_previous_values_can_cross(self):
        self.assertEqual(macd_crossover_signal(0.0, 0.0, 0.1, 0.0), 1)
        self.assertEqual(macd_crossover_signal(0.0, 0.0, -0.1, 0.0), -1)

    def test_default_preset_is_loadable_and_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_payload = payload["strategy"]
        config = MacdCrossoverMomentumTrendConfig(
            instrument_id=InstrumentId.from_str(strategy_payload["instrument_id"]),
            bar_type=BarType.from_str(strategy_payload["bar_type"]),
            fast_period=strategy_payload["fast_period"],
            slow_period=strategy_payload["slow_period"],
            signal_period=strategy_payload["signal_period"],
            stop_loss_pct=strategy_payload["stop_loss_pct"],
            warmup_days=strategy_payload["warmup_days"],
            initial_capital=strategy_payload["initial_capital"],
            leverage=strategy_payload["leverage"],
            order_fraction=strategy_payload["order_fraction"],
            max_equivalent_leverage=strategy_payload["max_equivalent_leverage"],
            max_total_exposure_fraction=strategy_payload["max_total_exposure_fraction"],
        )
        self.assertLess(config.fast_period, config.slow_period)
        self.assertTrue(str(config.bar_type).startswith(f"{config.instrument_id}-"))
        self.assertEqual(payload["backtest"]["markets"][0]["bar_type"], str(config.bar_type))

    def test_local_discovery(self):
        descriptor = resolve_strategy(
            "macd_crossover_momentum_trend",
            strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(descriptor.strategy_cls, MacdCrossoverMomentumTrend)
        self.assertIs(descriptor.config_cls, MacdCrossoverMomentumTrendConfig)
        self.assertEqual(
            strategy_package.__all__,
            ["MacdCrossoverMomentumTrend", "MacdCrossoverMomentumTrendConfig"],
        )

    def test_marketplace_version_is_assigned_version(self):
        path = Path(__file__).parents[1] / "marketplace.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(payload["slug"], "macd-crossover-momentum-trend")
        self.assertTrue(payload["version"])

    def test_invalid_period_order_is_rejected(self):
        config = MacdCrossoverMomentumTrendConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-2-HOUR-LAST-EXTERNAL"),
            fast_period=26,
            slow_period=12,
        )
        with self.assertRaisesRegex(ValueError, "fast_period must be less than slow_period"):
            MacdCrossoverMomentumTrend(config)


if __name__ == "__main__":
    unittest.main()
