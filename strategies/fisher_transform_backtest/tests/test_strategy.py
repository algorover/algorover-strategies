import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.fisher_transform_backtest import FisherTransformBacktest
from strategies.fisher_transform_backtest import FisherTransformBacktestConfig
from strategies.fisher_transform_backtest.strategy import _FisherTransform


class FisherTransformTests(unittest.TestCase):
    def test_recursive_values_match_source_formula(self):
        indicator = _FisherTransform(length=3)

        self.assertIsNone(indicator.update(1.0))
        self.assertIsNone(indicator.update(2.0))
        self.assertAlmostEqual(indicator.update(3.0), 0.3428282544)
        self.assertAlmostEqual(indicator.update(2.0), 0.0620805485)

    def test_clamps_recursive_normalization(self):
        indicator = _FisherTransform(length=2)
        indicator.update(1.0)

        for value in range(2, 20):
            result = indicator.update(float(value))

        self.assertIsNotNone(result)
        self.assertEqual(indicator.normalized, 0.999)

    def test_flat_window_matches_pine_undefined_value(self):
        indicator = _FisherTransform(length=2)
        indicator.update(5.0)

        self.assertIsNone(indicator.update(5.0))
        self.assertEqual(indicator.normalized, 0.0)
        self.assertEqual(indicator.value, 0.0)

    def test_defaults_preserve_fmz_inputs(self):
        config = FisherTransformBacktestConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL",
            ),
        )

        self.assertEqual(config.length, 10)
        self.assertFalse(config.reverse)
        self.assertEqual(config.stop_loss_pct, 5.0)
        strategy = FisherTransformBacktest(config)
        self.assertIsInstance(strategy, FisherTransformBacktest)
        self.assertEqual(strategy._target_direction(0.1), 1)
        self.assertEqual(strategy._target_direction(-0.1), -1)

    def test_reverse_swaps_both_signal_directions(self):
        config = FisherTransformBacktestConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL",
            ),
            reverse=True,
        )
        strategy = FisherTransformBacktest(config)

        self.assertEqual(strategy._target_direction(0.1), -1)
        self.assertEqual(strategy._target_direction(-0.1), 1)

    def test_package_exports_exactly_one_config_and_strategy(self):
        import strategies.fisher_transform_backtest as package

        self.assertEqual(
            package.__all__,
            ["FisherTransformBacktest", "FisherTransformBacktestConfig"],
        )

    def test_recommended_config_and_marketplace_version(self):
        package_dir = Path(__file__).resolve().parents[1]
        config = json.loads((package_dir / "configs" / "default.json").read_text())
        marketplace = json.loads((package_dir / "marketplace.json").read_text())

        self.assertEqual(
            config["strategy"]["instrument_id"],
            config["backtest"]["markets"][0]["instrument_id"],
        )
        self.assertEqual(
            config["strategy"]["bar_type"],
            config["backtest"]["markets"][0]["bar_type"],
        )
        self.assertEqual(config["backtest"]["days"], 90)
        self.assertRegex(marketplace["version"], r"^\d+\.\d+\.\d+$")

    def test_local_discovery(self):
        descriptor = resolve_strategy(
            "fisher_transform_backtest",
            strategies_root=Path(__file__).resolve().parents[2],
        )

        self.assertIs(descriptor.strategy_cls, FisherTransformBacktest)
        self.assertIs(descriptor.config_cls, FisherTransformBacktestConfig)


if __name__ == "__main__":
    unittest.main()
