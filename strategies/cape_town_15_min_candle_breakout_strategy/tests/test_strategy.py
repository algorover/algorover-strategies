from __future__ import annotations

import json
import unittest
from datetime import UTC
from datetime import datetime
from pathlib import Path

from nautilus_trader.config import StrategyConfig
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.discovery import resolve_strategy
from strategies.cape_town_15_min_candle_breakout_strategy import __all__
from strategies.cape_town_15_min_candle_breakout_strategy.strategy import CapeTown15MinCandleBreakoutStrategy
from strategies.cape_town_15_min_candle_breakout_strategy.strategy import CapeTown15MinCandleBreakoutStrategyConfig
from strategies.cape_town_15_min_candle_breakout_strategy.strategy import candle_signal
from strategies.cape_town_15_min_candle_breakout_strategy.strategy import is_entry_window


def close_timestamp(hour: int, minute: int) -> int:
    return int(datetime(2026, 8, 20, hour, minute, tzinfo=UTC).timestamp() * 1_000_000_000)


class SignalTest(unittest.TestCase):
    def test_bullish_candle_enters_long_only_in_window(self) -> None:
        self.assertEqual(candle_signal(100.0, 101.0, True), "enter_long")
        self.assertIsNone(candle_signal(100.0, 101.0, False))

    def test_bearish_candle_closes_long_only_in_window(self) -> None:
        self.assertEqual(candle_signal(101.0, 100.0, True), "close_long")
        self.assertIsNone(candle_signal(101.0, 100.0, False))

    def test_flat_candle_has_no_action(self) -> None:
        self.assertIsNone(candle_signal(100.0, 100.0, True))

    def test_window_uses_completed_bar_opening_time(self) -> None:
        self.assertTrue(is_entry_window(close_timestamp(14, 15)))
        self.assertFalse(is_entry_window(close_timestamp(14, 0)))
        self.assertFalse(is_entry_window(close_timestamp(14, 30)))


class ConfigTest(unittest.TestCase):
    def test_explicit_config_uses_fmz_source_defaults(self) -> None:
        config = CapeTown15MinCandleBreakoutStrategyConfig(
            instrument_id="BTCUSDT-PERP.BINANCE",
            bar_type="BTCUSDT-PERP.BINANCE-15-MINUTE-LAST-EXTERNAL",
        )
        self.assertEqual(config.quantity, 1.0)

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy = payload["strategy"]
        config = CapeTown15MinCandleBreakoutStrategyConfig(**strategy)
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreater(config.quantity, 0.0)
        self.assertIn("-15-MINUTE-", str(config.bar_type))


class PackageContractTest(unittest.TestCase):
    def test_exports_exactly_one_config_and_strategy(self) -> None:
        self.assertEqual(
            __all__,
            [
                "CapeTown15MinCandleBreakoutStrategy",
                "CapeTown15MinCandleBreakoutStrategyConfig",
            ],
        )
        self.assertTrue(issubclass(CapeTown15MinCandleBreakoutStrategyConfig, StrategyConfig))
        self.assertTrue(issubclass(CapeTown15MinCandleBreakoutStrategy, Strategy))

    def test_local_discovery_resolves_package(self) -> None:
        descriptor = resolve_strategy("cape_town_15_min_candle_breakout_strategy", strategies_root=Path(__file__).resolve().parents[2])
        self.assertIs(descriptor.config_cls, CapeTown15MinCandleBreakoutStrategyConfig)
        self.assertIs(descriptor.strategy_cls, CapeTown15MinCandleBreakoutStrategy)


if __name__ == "__main__":
    unittest.main()
