import importlib
import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.faytterro_estimator.strategy import (
    FaytterroEstimatorConfig,
    faytterro_cr,
    faytterro_raw_signal,
)


class FaytterroEstimatorTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self) -> None:
        config = FaytterroEstimatorConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            estimator_length=10,
            different_direction_gap=500.0,
            same_direction_gap=500.0,
            strong_entry_size=10,
            warmup_days=120,
        )
        self.assertEqual(config.estimator_length, 10)
        self.assertEqual(config.different_direction_gap, 500.0)
        self.assertEqual(config.same_direction_gap, 500.0)
        self.assertEqual(config.strong_entry_size, 10)

    def test_triangular_cr_matches_source_weighting(self) -> None:
        values = [1.0, 2.0, 3.0, 4.0, 5.0]
        self.assertEqual(faytterro_cr(values, 3), 3.0)
        self.assertIsNone(faytterro_cr(values[:4], 3))

    def test_raw_curve_signal_preserves_direction(self) -> None:
        self.assertEqual(faytterro_raw_signal([40.0, 0.0, 0.0, 1.0], 3), (True, False))
        self.assertEqual(faytterro_raw_signal([-40.0, 0.0, 0.0, -1.0], 3), (False, True))

    def test_default_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy = payload["strategy"]
        config = FaytterroEstimatorConfig(
            instrument_id=InstrumentId.from_str(strategy["instrument_id"]),
            bar_type=BarType.from_str(strategy["bar_type"]),
            estimator_length=strategy["estimator_length"],
            different_direction_gap=strategy["different_direction_gap"],
            same_direction_gap=strategy["same_direction_gap"],
            strong_entry_size=strategy["strong_entry_size"],
            warmup_days=strategy["warmup_days"],
        )
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreaterEqual(config.warmup_days, 100)

    def test_discovery_and_package_exports(self) -> None:
        resolved = resolve_strategy("faytterro_estimator", strategies_root=Path(__file__).resolve().parents[2])
        package = importlib.import_module("strategies.faytterro_estimator")
        self.assertEqual(resolved.strategy_cls.__name__, "FaytterroEstimator")
        self.assertEqual(resolved.config_cls.__name__, "FaytterroEstimatorConfig")
        self.assertEqual(
            package.__all__,
            ["FaytterroEstimator", "FaytterroEstimatorConfig"],
        )


if __name__ == "__main__":
    unittest.main()
