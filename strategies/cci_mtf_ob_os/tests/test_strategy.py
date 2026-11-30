from __future__ import annotations

import json
import unittest
from pathlib import Path

from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.config import StrategyConfig
from nautilus_trader.trading.strategy import Strategy

import strategies.cci_mtf_ob_os as strategy_package
from strategies.cci_mtf_ob_os.strategy import CciMtfObOs
from strategies.cci_mtf_ob_os.strategy import CciMtfObOsConfig
from strategies.cci_mtf_ob_os.strategy import TimeframeCci
from strategies.cci_mtf_ob_os.strategy import cci


class CciMtfObOsTests(unittest.TestCase):
    def test_cci_matches_pine_mean_deviation_formula(self) -> None:
        self.assertAlmostEqual(cci((1.0, 2.0, 3.0)), 100.0)
        self.assertEqual(cci((2.0, 2.0, 2.0)), 0.0)

    def test_timeframe_aggregation_uses_hlc3_and_confirmed_buckets(self) -> None:
        indicator = TimeframeCci(timeframe_minutes=30, length=2)
        minute = 60_000_000_000
        indicator.update(15 * minute, 3.0, 1.0, 2.0)
        indicator.update(30 * minute, 5.0, 0.0, 4.0)
        indicator.update(45 * minute, 8.0, 6.0, 7.0)
        self.assertIsNone(indicator.value)
        indicator.update(60 * minute, 10.0, 8.0, 9.0)
        indicator.update(75 * minute, 12.0, 10.0, 11.0)
        self.assertAlmostEqual(float(indicator.value), 66.66666666666667)

    def test_package_exports_exactly_one_config_and_strategy(self) -> None:
        exported = [getattr(strategy_package, name) for name in strategy_package.__all__]
        configs = [value for value in exported if issubclass(value, StrategyConfig)]
        strategies = [value for value in exported if issubclass(value, Strategy)]
        self.assertEqual(configs, [CciMtfObOsConfig])
        self.assertEqual(strategies, [CciMtfObOs])

    def test_discovery_and_recommended_preset_contract(self) -> None:
        resolved = resolve_strategy("cci_mtf_ob_os", strategies_root=Path(__file__).resolve().parents[2])
        self.assertIs(resolved.strategy_cls, CciMtfObOs)
        self.assertIs(resolved.config_cls, CciMtfObOsConfig)
        package_dir = Path(__file__).resolve().parents[1]
        default = json.loads((package_dir / "configs/default.json").read_text())
        self.assertEqual(
            default["strategy"]["instrument_id"],
            default["backtest"]["markets"][0]["instrument_id"],
        )
        self.assertEqual(
            default["strategy"]["bar_type"],
            default["backtest"]["markets"][0]["bar_type"],
        )
        self.assertEqual(default["backtest"]["days"], 90)


if __name__ == "__main__":
    unittest.main()
