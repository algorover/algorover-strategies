from __future__ import annotations

import json
import unittest
from pathlib import Path

from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from strategies import macd_trend_prediction_strategy as strategy_package
from strategies.macd_trend_prediction_strategy.strategy import MacdTrendPredictionStrategyConfig
from strategies.macd_trend_prediction_strategy.strategy import fmz_signal


class SignalRulesTest(unittest.TestCase):
    def test_flat_position_enters_only_when_macd_is_above_signal(self) -> None:
        self.assertEqual(fmz_signal(0.2, 0.1, False), "ENTER_LONG")
        self.assertIsNone(fmz_signal(0.1, 0.2, False))
        self.assertIsNone(fmz_signal(0.1, 0.1, False))

    def test_long_position_exits_only_when_macd_is_below_signal(self) -> None:
        self.assertEqual(fmz_signal(0.1, 0.2, True), "EXIT_LONG")
        self.assertIsNone(fmz_signal(0.2, 0.1, True))
        self.assertIsNone(fmz_signal(0.1, 0.1, True))


class PackageContractTest(unittest.TestCase):
    def test_fmz_defaults_are_representable_by_explicit_config(self) -> None:
        config = MacdTrendPredictionStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            fast_length=12,
            slow_length=26,
            signal_length=9,
            order_quantity=1.0,
            warmup_days=70,
        )
        self.assertEqual(
            (config.fast_length, config.slow_length, config.signal_length),
            (12, 26, 9),
        )

    def test_recommended_preset_is_loadable_and_internally_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy = dict(payload["strategy"])
        strategy["instrument_id"] = InstrumentId.from_str(strategy["instrument_id"])
        strategy["bar_type"] = BarType.from_str(strategy["bar_type"])
        config = MacdTrendPredictionStrategyConfig(**strategy)
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertLess(config.fast_length, config.slow_length)
        self.assertGreaterEqual(config.warmup_days, (2 * config.slow_length) + (2 * config.signal_length))

    def test_discovery_resolves_package(self) -> None:
        descriptor = resolve_strategy("macd_trend_prediction_strategy", strategies_root=Path(__file__).resolve().parents[2])
        self.assertEqual(descriptor.strategy_cls.__name__, "MacdTrendPredictionStrategy")
        self.assertEqual(descriptor.config_cls.__name__, "MacdTrendPredictionStrategyConfig")

    def test_package_exports_exactly_one_strategy_and_config(self) -> None:
        self.assertEqual(
            strategy_package.__all__,
            ["MacdTrendPredictionStrategy", "MacdTrendPredictionStrategyConfig"],
        )

    def test_marketplace_keeps_assigned_identity(self) -> None:
        path = Path(__file__).parents[1] / "marketplace.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(payload["slug"], "macd-trend-prediction-strategy")


if __name__ == "__main__":
    unittest.main()
