import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.dual_exponential_smoothing_trend_following import (
    DualExponentialSmoothingTrendFollowing,
    DualExponentialSmoothingTrendFollowingConfig,
)
from strategies.dual_exponential_smoothing_trend_following.strategy import (
    FiniteExponentialSmoother,
    crossover_direction,
    exit_levels,
    exit_was_touched,
)


class SignalHelperTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self):
        config = DualExponentialSmoothingTrendFollowingConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            primary_window=9,
            secondary_window=30,
            enable_risk_parameters=True,
            profit_target_points=30.0,
            stop_loss_points=30.0,
            warmup_days=31,
            initial_capital=1_000_000.0,
            leverage=2.0,
            order_fraction=1.0,
            max_equivalent_leverage=2.0,
            max_total_exposure_fraction=1.0,
        )
        strategy = DualExponentialSmoothingTrendFollowing(config)
        self.assertEqual(strategy.config.primary_window, 9)
        self.assertEqual(strategy.config.secondary_window, 30)
        self.assertTrue(strategy.config.enable_risk_parameters)
        self.assertEqual(strategy.config.profit_target_points, 30.0)
        self.assertEqual(strategy.config.stop_loss_points, 30.0)
        # The source's 200 percent of equity maps to leverage 2 x order_fraction 1.0.
        self.assertEqual(strategy.config.leverage * strategy.config.order_fraction, 2.0)

    def test_smoother_matches_normalized_finite_source_formula(self):
        smoother = FiniteExponentialSmoother(3)
        self.assertIsNone(smoother.update(1.0))
        self.assertIsNone(smoother.update(2.0))
        expected = (3.0 + 2.0 * 0.5 + 1.0 * 0.25) / 1.75
        self.assertAlmostEqual(smoother.update(3.0), expected)

    def test_crossovers_preserve_source_direction(self):
        self.assertEqual(crossover_direction(11.0, 10.0, 9.0, 10.0), 1)
        self.assertEqual(crossover_direction(9.0, 10.0, 11.0, 10.0), -1)
        self.assertEqual(crossover_direction(11.0, 10.0, 10.5, 10.0), 0)
        self.assertEqual(crossover_direction(11.0, 10.0, None, None), 0)

    def test_fixed_point_exit_levels_and_touches(self):
        self.assertEqual(exit_levels(100.0, 1, 30.0, 20.0), (130.0, 80.0))
        self.assertEqual(exit_levels(100.0, -1, 30.0, 20.0), (70.0, 120.0))
        self.assertTrue(exit_was_touched(79.0, 110.0, 1, 130.0, 80.0))
        self.assertTrue(exit_was_touched(90.0, 131.0, 1, 130.0, 80.0))
        self.assertTrue(exit_was_touched(69.0, 110.0, -1, 70.0, 120.0))
        self.assertFalse(exit_was_touched(90.0, 110.0, -1, 70.0, 120.0))


class PackageContractTests(unittest.TestCase):
    def test_recommended_preset_is_loadable_and_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_data = dict(payload["strategy"])
        config = DualExponentialSmoothingTrendFollowingConfig(
            instrument_id=InstrumentId.from_str(strategy_data.pop("instrument_id")),
            bar_type=BarType.from_str(strategy_data.pop("bar_type")),
            **strategy_data,
        )
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertEqual(config.bar_type.instrument_id, config.instrument_id)
        self.assertGreaterEqual(config.warmup_days, config.secondary_window + 1)
        self.assertFalse(payload["backtest"]["download"])

    def test_local_discovery_resolves_package(self):
        descriptor = resolve_strategy("dual_exponential_smoothing_trend_following", strategies_root=Path(__file__).resolve().parents[2])
        self.assertIs(descriptor.strategy_cls, DualExponentialSmoothingTrendFollowing)
        self.assertIs(descriptor.config_cls, DualExponentialSmoothingTrendFollowingConfig)

    def test_package_exports_exactly_one_strategy_and_config(self):
        import strategies.dual_exponential_smoothing_trend_following as package

        self.assertEqual(
            package.__all__,
            [
                "DualExponentialSmoothingTrendFollowing",
                "DualExponentialSmoothingTrendFollowingConfig",
            ],
        )


if __name__ == "__main__":
    unittest.main()
