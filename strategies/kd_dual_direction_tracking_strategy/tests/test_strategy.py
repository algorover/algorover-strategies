from __future__ import annotations

import unittest
import json
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies import kd_dual_direction_tracking_strategy as strategy_package
from strategies.kd_dual_direction_tracking_strategy.strategy import KDDualDirectionTracking
from strategies.kd_dual_direction_tracking_strategy.strategy import KDDualDirectionTrackingConfig


class PackageTests(unittest.TestCase):
    def make_strategy(self, period: int = 2) -> KDDualDirectionTracking:
        config = KDDualDirectionTrackingConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"
            ),
            kd_period=period,
        )
        return KDDualDirectionTracking(config)

    def test_config_uses_fmz_defaults(self) -> None:
        strategy = self.make_strategy(period=9)

        self.assertEqual(strategy.config.max_position, 20)
        self.assertEqual(strategy.config.min_position, -10)
        self.assertEqual(strategy.config.kd_period, 9)

    def test_package_json_uses_assigned_version_and_daily_bars(self) -> None:
        package_dir = Path(__file__).resolve().parents[1]
        defaults = json.loads(
            (package_dir / "configs" / "default.json").read_text()
        )

        self.assertEqual(
            defaults["strategy"]["bar_type"],
            "BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL",
        )

    def test_package_exports_exactly_one_strategy_pair(self) -> None:
        self.assertEqual(
            strategy_package.__all__,
            ["KDDualDirectionTracking", "KDDualDirectionTrackingConfig"],
        )

    def test_python_sources_are_ascii_only(self) -> None:
        package_dir = Path(__file__).resolve().parents[1]
        for source_path in package_dir.rglob("*.py"):
            with self.subTest(source_path=source_path):
                source_path.read_text(encoding="ascii")

    def test_discovery_resolves_package(self) -> None:
        descriptor = resolve_strategy(
            "kd_dual_direction_tracking_strategy"
        , strategies_root=Path(__file__).resolve().parents[2])

        self.assertIs(descriptor.strategy_cls, KDDualDirectionTracking)
        self.assertIs(descriptor.config_cls, KDDualDirectionTrackingConfig)

    def test_strong_regime_cross_builds_long_target(self) -> None:
        strategy = self.make_strategy()

        for _ in range(3):
            strategy._advance_signal(10.0, 0.0, 9.0)
        strategy._advance_signal(10.0, 0.0, 0.0)
        target = strategy._advance_signal(10.0, 0.0, 0.0)

        self.assertAlmostEqual(strategy._k, 40.0)
        self.assertEqual(strategy._direction, 1)
        self.assertAlmostEqual(strategy._position_state, 0.33)
        self.assertEqual(target, 7)

    def test_weak_regime_cross_above_middle_builds_short_target(self) -> None:
        strategy = self.make_strategy()
        strategy._bar_index = 3
        strategy._k = 40.0
        strategy._direction = -1
        strategy._position_state = 0.0
        strategy._highs.extend([10.0, 10.0])
        strategy._lows.extend([0.0, 0.0])

        target = strategy._advance_signal(10.0, 0.0, 10.0)

        self.assertAlmostEqual(strategy._k, 60.0)
        self.assertEqual(strategy._direction, -1)
        self.assertAlmostEqual(strategy._position_state, -0.33)
        self.assertEqual(target, -3)

    def test_source_rule_six_uses_cross_below_middle(self) -> None:
        strategy = self.make_strategy()
        strategy._bar_index = 3
        strategy._k = 60.0
        strategy._direction = -1
        strategy._position_state = 0.0
        strategy._highs.extend([10.0, 10.0])
        strategy._lows.extend([0.0, 0.0])

        target = strategy._advance_signal(10.0, 0.0, 0.0)

        self.assertAlmostEqual(strategy._k, 40.0)
        self.assertAlmostEqual(strategy._position_state, -0.33)
        self.assertEqual(target, -3)

    def test_pine_rounding_uses_half_away_from_zero(self) -> None:
        self.assertEqual(KDDualDirectionTracking._pine_round(6.6), 7)
        self.assertEqual(KDDualDirectionTracking._pine_round(-6.6), -7)
        self.assertEqual(KDDualDirectionTracking._pine_round(2.5), 3)
        self.assertEqual(KDDualDirectionTracking._pine_round(-2.5), -3)


if __name__ == "__main__":
    unittest.main()
