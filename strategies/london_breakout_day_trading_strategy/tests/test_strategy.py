from __future__ import annotations

import json
import unittest
from datetime import datetime
from datetime import timedelta
from datetime import timezone
from pathlib import Path

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.discovery import resolve_strategy
from strategies.london_breakout_day_trading_strategy import __all__
from strategies.london_breakout_day_trading_strategy.strategy import LondonBreakoutDayTradingConfig
from strategies.london_breakout_day_trading_strategy.strategy import LondonBreakoutSignal
from strategies.london_breakout_day_trading_strategy.strategy import dynamic_bracket_exit_reason
from strategies.london_breakout_day_trading_strategy.strategy import session_contains


class LondonBreakoutSignalTest(unittest.TestCase):
    def test_source_long_and_short_patterns_in_entry_session(self) -> None:
        monday = datetime(2026, 5, 25, 2, 30, tzinfo=timezone.utc)
        long_signal = LondonBreakoutSignal()
        long_closes = [102.0, 100.0, 101.0, 103.0]
        result = None
        for index, close in enumerate(long_closes):
            result = long_signal.update(
                monday + timedelta(minutes=30 * index),
                close,
                close + 1.0,
                close - 1.0,
                close,
            )
        self.assertEqual(result, "LONG")

        short_signal = LondonBreakoutSignal()
        short_closes = [100.0, 102.0, 101.0, 99.0]
        result = None
        for index, close in enumerate(short_closes):
            result = short_signal.update(
                monday + timedelta(minutes=30 * index),
                close,
                close + 1.0,
                close - 1.0,
                close,
            )
        self.assertEqual(result, "SHORT")

    def test_session_and_weekday_filters_match_source(self) -> None:
        self.assertTrue(session_contains(240, 240, 300))
        self.assertFalse(session_contains(300, 240, 300))
        self.assertTrue(session_contains(1_400, 1_380, 60))
        disabled = LondonBreakoutSignal(monday_enabled=False)
        monday = datetime(2026, 5, 25, 2, 30, tzinfo=timezone.utc)
        result = None
        for index, close in enumerate([102.0, 100.0, 101.0, 103.0]):
            result = disabled.update(
                monday + timedelta(minutes=30 * index),
                close,
                close + 1.0,
                close - 1.0,
                close,
            )
        self.assertIsNone(result)

    def test_heikin_ashi_uses_source_ohlc_average_close(self) -> None:
        signal = LondonBreakoutSignal(use_heikin_ashi=True)
        monday = datetime(2026, 5, 25, 2, 30, tzinfo=timezone.utc)
        bars = [
            (102.0, 104.0, 100.0, 102.0),
            (100.0, 102.0, 98.0, 100.0),
            (101.0, 103.0, 99.0, 101.0),
            (103.0, 105.0, 101.0, 103.0),
        ]
        result = None
        for index, prices in enumerate(bars):
            result = signal.update(monday + timedelta(minutes=30 * index), *prices)
        self.assertEqual(result, "LONG")


class DynamicBracketExitTest(unittest.TestCase):
    def test_levels_are_entry_anchored_with_prior_close_distance(self) -> None:
        self.assertEqual(
            dynamic_bracket_exit_reason("LONG", 100.0, 100.6, 99.8, 100.0, 100.0, 0.005, 0.005),
            "TAKE_PROFIT",
        )
        self.assertEqual(
            dynamic_bracket_exit_reason("SHORT", 100.0, 100.6, 99.8, 100.0, 100.0, 0.005, 0.005),
            "STOP_LOSS",
        )

    def test_changing_reference_close_changes_exit_distance(self) -> None:
        self.assertIsNone(
            dynamic_bracket_exit_reason("LONG", 100.0, 100.6, 99.8, 100.0, 200.0, 0.005, 0.005),
        )


class PackageContractTest(unittest.TestCase):
    def test_package_exposes_exactly_one_config_and_strategy(self) -> None:
        import strategies.london_breakout_day_trading_strategy as package

        exported = [getattr(package, name) for name in __all__]
        configs = [item for item in exported if isinstance(item, type) and issubclass(item, StrategyConfig)]
        strategies = [item for item in exported if isinstance(item, type) and issubclass(item, Strategy)]
        self.assertEqual(len(configs), 1)
        self.assertEqual(len(strategies), 1)

    def test_source_defaults_via_explicit_config(self) -> None:
        config = LondonBreakoutDayTradingConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-30-MINUTE-LAST-EXTERNAL"),
        )
        self.assertEqual(config.entry_start_minute, 240)
        self.assertEqual(config.entry_end_minute, 300)
        self.assertEqual(config.exit_window_start_minute, 180)
        self.assertEqual(config.exit_window_end_minute, 540)
        self.assertFalse(config.use_heikin_ashi)
        self.assertTrue(config.allow_long)
        self.assertTrue(config.allow_short)
        self.assertEqual(config.stop_loss, 0.005)
        self.assertEqual(config.take_profit, 0.005)
        self.assertEqual(config.quantity, 1.0)

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        package_dir = Path(__file__).resolve().parents[1]
        defaults = json.loads((package_dir / "configs" / "default.json").read_text())
        strategy_config = LondonBreakoutDayTradingConfig(
            instrument_id=InstrumentId.from_str(defaults["strategy"]["instrument_id"]),
            bar_type=BarType.from_str(defaults["strategy"]["bar_type"]),
            **{
                key: value
                for key, value in defaults["strategy"].items()
                if key not in {"instrument_id", "bar_type"}
            },
        )
        self.assertEqual(str(strategy_config.instrument_id), defaults["backtest"]["markets"][0]["instrument_id"])
        self.assertEqual(str(strategy_config.bar_type), defaults["backtest"]["markets"][0]["bar_type"])
        self.assertEqual(defaults["backtest"]["days"], 90)

    def test_local_discovery_resolves_package(self) -> None:
        resolved = resolve_strategy("london_breakout_day_trading_strategy", strategies_root=Path(__file__).resolve().parents[2])
        self.assertEqual(resolved.strategy_cls.__name__, "LondonBreakoutDayTradingStrategy")
        self.assertEqual(resolved.config_cls.__name__, "LondonBreakoutDayTradingConfig")


if __name__ == "__main__":
    unittest.main()
