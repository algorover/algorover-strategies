from __future__ import annotations

import json
import unittest
from pathlib import Path

from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from strategies import macd_crossover_with_signal_strategy as strategy_package
from strategies.macd_crossover_with_signal_strategy.strategy import MacdCrossoverWithSignalStrategyConfig
from strategies.macd_crossover_with_signal_strategy.strategy import _PineEma
from strategies.macd_crossover_with_signal_strategy.strategy import _RollingSma
from strategies.macd_crossover_with_signal_strategy.strategy import fmz_signal


class SignalRulesTest(unittest.TestCase):
    def test_bullish_cross_enters_long(self) -> None:
        self.assertEqual(fmz_signal(-0.2, -0.1, 0.1, 0.05), "ENTER_LONG")
        self.assertEqual(fmz_signal(-0.1, -0.1, 0.1, 0.05), "ENTER_LONG")

    def test_bearish_cross_enters_short(self) -> None:
        self.assertEqual(fmz_signal(0.2, 0.1, -0.1, -0.05), "ENTER_SHORT")
        self.assertEqual(fmz_signal(0.1, 0.1, -0.1, -0.05), "ENTER_SHORT")

    def test_non_crossing_values_do_not_trade(self) -> None:
        self.assertIsNone(fmz_signal(0.2, 0.1, 0.3, 0.1))
        self.assertIsNone(fmz_signal(-0.2, -0.1, -0.3, -0.1))

    def test_exact_zero_is_missing_in_the_source_ternaries(self) -> None:
        self.assertIsNone(fmz_signal(-0.2, -0.1, 0.1, 0.0))

    def test_pine_ema_uses_first_value_seed(self) -> None:
        average = _PineEma(3)
        average.update_raw(10.0)
        self.assertTrue(average.initialized)
        self.assertEqual(average.value, 10.0)
        average.update_raw(14.0)
        self.assertEqual(average.value, 12.0)

    def test_signal_sma_waits_for_full_window(self) -> None:
        average = _RollingSma(3)
        average.update_raw(1.0)
        average.update_raw(2.0)
        self.assertFalse(average.initialized)
        average.update_raw(3.0)
        self.assertTrue(average.initialized)
        self.assertEqual(average.value, 2.0)


class PackageContractTest(unittest.TestCase):
    def test_fmz_defaults_are_representable_by_explicit_config(self) -> None:
        config = MacdCrossoverWithSignalStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            fast_length=12,
            slow_length=26,
            signal_length=9,
            warmup_days=47,
        )
        self.assertEqual((config.fast_length, config.slow_length, config.signal_length), (12, 26, 9))

    def test_recommended_preset_is_loadable_and_internally_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy = dict(payload["strategy"])
        strategy["instrument_id"] = InstrumentId.from_str(strategy["instrument_id"])
        strategy["bar_type"] = BarType.from_str(strategy["bar_type"])
        config = MacdCrossoverWithSignalStrategyConfig(**strategy)
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertLess(config.fast_length, config.slow_length)
        self.assertGreaterEqual(config.warmup_days, config.slow_length + config.signal_length)

    def test_discovery_resolves_package(self) -> None:
        descriptor = resolve_strategy(
            "macd_crossover_with_signal_strategy",
            strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertEqual(descriptor.strategy_cls.__name__, "MacdCrossoverWithSignalStrategy")
        self.assertEqual(descriptor.config_cls.__name__, "MacdCrossoverWithSignalStrategyConfig")

    def test_package_exports_exactly_one_strategy_and_config(self) -> None:
        self.assertEqual(
            strategy_package.__all__,
            ["MacdCrossoverWithSignalStrategy", "MacdCrossoverWithSignalStrategyConfig"],
        )

    def test_marketplace_keeps_assigned_identity(self) -> None:
        path = Path(__file__).parents[1] / "marketplace.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(payload["slug"], "macd-crossover-with-signal-strategy")
        self.assertTrue(payload["version"])


if __name__ == "__main__":
    unittest.main()
