from __future__ import annotations

import json
import unittest
from pathlib import Path

from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from strategies import macd_trend_following as strategy_package
from strategies.macd_trend_following.strategy import MacdTrendFollowingConfig
from strategies.macd_trend_following.strategy import fmz_signal


class SignalRulesTest(unittest.TestCase):
    def test_flat_entries_require_signal_and_zero_line_agreement(self) -> None:
        self.assertEqual(fmz_signal(0.5, 0.2, "FLAT"), "ENTER_LONG")
        self.assertEqual(fmz_signal(-0.5, -0.2, "FLAT"), "ENTER_SHORT")
        self.assertIsNone(fmz_signal(0.1, 0.2, "FLAT"))
        self.assertIsNone(fmz_signal(-0.1, -0.2, "FLAT"))

    def test_open_positions_exit_on_opposite_signal_line_state(self) -> None:
        self.assertEqual(fmz_signal(0.2, 0.3, "LONG"), "EXIT_LONG")
        self.assertEqual(fmz_signal(-0.2, -0.3, "SHORT"), "EXIT_SHORT")
        self.assertIsNone(fmz_signal(0.3, 0.2, "LONG"))
        self.assertIsNone(fmz_signal(-0.3, -0.2, "SHORT"))

    def test_zero_filtered_opposite_state_reverses_position(self) -> None:
        self.assertEqual(fmz_signal(-0.3, -0.2, "LONG"), "REVERSE_SHORT")
        self.assertEqual(fmz_signal(0.3, 0.2, "SHORT"), "REVERSE_LONG")


class PackageContractTest(unittest.TestCase):
    def test_fmz_defaults_are_representable_by_explicit_config(self) -> None:
        config = MacdTrendFollowingConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            fast_length=3,
            slow_length=9,
            signal_length=5,
            length=1,
            warmup_days=14,
        )
        self.assertEqual(
            (config.fast_length, config.slow_length, config.signal_length, config.length),
            (3, 9, 5, 1),
        )

    def test_recommended_preset_is_loadable_and_internally_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy = dict(payload["strategy"])
        strategy["instrument_id"] = InstrumentId.from_str(strategy["instrument_id"])
        strategy["bar_type"] = BarType.from_str(strategy["bar_type"])
        config = MacdTrendFollowingConfig(**strategy)
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertLess(config.fast_length, config.slow_length)
        self.assertGreaterEqual(config.warmup_days, config.slow_length + config.signal_length)

    def test_discovery_resolves_package(self) -> None:
        descriptor = resolve_strategy(
            "macd_trend_following",
            strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertEqual(descriptor.strategy_cls.__name__, "MacdTrendFollowing")
        self.assertEqual(descriptor.config_cls.__name__, "MacdTrendFollowingConfig")

    def test_package_exports_exactly_one_strategy_and_config(self) -> None:
        self.assertEqual(
            strategy_package.__all__,
            ["MacdTrendFollowing", "MacdTrendFollowingConfig"],
        )

    def test_marketplace_keeps_assigned_identity(self) -> None:
        path = Path(__file__).parents[1] / "marketplace.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(payload["slug"], "macd-trend-following")
        self.assertTrue(payload["version"])


if __name__ == "__main__":
    unittest.main()
