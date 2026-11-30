from __future__ import annotations

import json
import unittest
from pathlib import Path

from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from strategies import macd_trend_trader as strategy_package
from strategies.macd_trend_trader.strategy import MacdTrendTraderConfig
from strategies.macd_trend_trader.strategy import fmz_signal
from strategies.macd_trend_trader.strategy import trend_step
from strategies.macd_trend_trader.strategy import weighted_average


class SignalRulesTest(unittest.TestCase):
    def test_long_entries_require_positive_histogram_when_enabled(self) -> None:
        self.assertEqual(fmz_signal(1, 0.1, True, "FLAT"), "ENTER_LONG")
        self.assertIsNone(fmz_signal(1, 0.0, True, "FLAT"))
        self.assertEqual(fmz_signal(1, -0.1, False, "FLAT"), "ENTER_LONG")

    def test_short_entries_ignore_macd_histogram(self) -> None:
        self.assertEqual(fmz_signal(-1, 1.0, True, "FLAT"), "ENTER_SHORT")
        self.assertEqual(fmz_signal(-1, -1.0, True, "LONG"), "REVERSE_SHORT")

    def test_opposite_entry_reverses_without_standalone_exit(self) -> None:
        self.assertEqual(fmz_signal(1, 0.1, True, "SHORT"), "REVERSE_LONG")
        self.assertIsNone(fmz_signal(1, -0.1, True, "SHORT"))
        self.assertIsNone(fmz_signal(-1, 0.1, True, "SHORT"))

    def test_channel_uses_prior_metrics_and_preserves_recursive_line(self) -> None:
        trailing, trend = trend_step(94.0, 110.0, 90.0, 5.0, 100.0, 1, 3.0)
        self.assertEqual((trailing, trend), (105.0, -1))
        trailing, trend = trend_step(100.0, 110.0, 90.0, 5.0, trailing, trend, 3.0)
        self.assertEqual((trailing, trend), (105.0, -1))

    def test_weighted_average_weights_newest_true_range_most(self) -> None:
        self.assertAlmostEqual(weighted_average([1.0, 2.0, 3.0]), 14.0 / 6.0)


class PackageContractTest(unittest.TestCase):
    def test_fmz_defaults_are_representable_by_explicit_config(self) -> None:
        config = MacdTrendTraderConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            length=21,
            multiplier=3.0,
            macd_control=True,
            order_quantity=1.0,
            warmup_days=40,
        )
        self.assertEqual((config.length, config.multiplier, config.macd_control), (21, 3.0, True))

    def test_recommended_preset_is_loadable_and_internally_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy = dict(payload["strategy"])
        strategy["instrument_id"] = InstrumentId.from_str(strategy["instrument_id"])
        strategy["bar_type"] = BarType.from_str(strategy["bar_type"])
        config = MacdTrendTraderConfig(**strategy)
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreater(config.length, 0)
        self.assertGreater(config.multiplier, 0.0)
        self.assertGreaterEqual(config.warmup_days, 35)

    def test_discovery_resolves_package(self) -> None:
        descriptor = resolve_strategy("macd_trend_trader", strategies_root=Path(__file__).resolve().parents[2])
        self.assertEqual(descriptor.strategy_cls.__name__, "MacdTrendTrader")
        self.assertEqual(descriptor.config_cls.__name__, "MacdTrendTraderConfig")

    def test_package_exports_exactly_one_strategy_and_config(self) -> None:
        self.assertEqual(
            strategy_package.__all__,
            ["MacdTrendTrader", "MacdTrendTraderConfig"],
        )

    def test_marketplace_keeps_assigned_identity(self) -> None:
        path = Path(__file__).parents[1] / "marketplace.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(payload["slug"], "macd-trend-trader")


if __name__ == "__main__":
    unittest.main()
