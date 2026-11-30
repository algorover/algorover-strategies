from __future__ import annotations

import json
import unittest
from datetime import datetime
from datetime import timezone
from pathlib import Path

from nautilus_trader.config import StrategyConfig
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.discovery import resolve_strategy
from strategies.trade_hour_v3 import __all__
from strategies.trade_hour_v3.strategy import TradeHourV3Signal
from strategies.trade_hour_v3.strategy import TradeHourV3StrategyConfig


class TradeHourV3SignalTest(unittest.TestCase):
    def test_source_defaults_generate_the_weighted_long_hour(self) -> None:
        signal = TradeHourV3Signal(
            timezone_name="Europe/London",
            source="close",
            roc_period=1,
        )
        self.assertEqual(
            signal.update(datetime(2026, 5, 19, 8, tzinfo=timezone.utc), 99.0, 101.0, 98.0, 100.0),
            (False, False),
        )
        self.assertEqual(
            signal.update(datetime(2026, 5, 19, 9, tzinfo=timezone.utc), 100.0, 102.0, 99.0, 101.0),
            (True, True),
        )

    def test_roc_period_uses_the_matching_historical_value(self) -> None:
        signal = TradeHourV3Signal(roc_period=2)
        signal.update(datetime(2026, 1, 1, 8, tzinfo=timezone.utc), 100.0, 100.0, 100.0, 100.0)
        signal.update(datetime(2026, 1, 1, 9, tzinfo=timezone.utc), 110.0, 110.0, 110.0, 110.0)
        self.assertEqual(
            signal.update(datetime(2026, 1, 1, 10, tzinfo=timezone.utc), 120.0, 120.0, 120.0, 120.0),
            (True, True),
        )

    def test_config_construction_preserves_fmz_defaults(self) -> None:
        config = TradeHourV3StrategyConfig(
            instrument_id="BTCUSDT-PERP.BINANCE",
            bar_type="BTCUSDT-PERP.BINANCE-4-HOUR-LAST-EXTERNAL",
            timezone_name="Europe/London",
            source="close",
            roc_period=1,
        )
        self.assertEqual(config.timezone_name, "Europe/London")
        self.assertEqual(config.source, "close")
        self.assertEqual(config.roc_period, 1)


class PackageContractTest(unittest.TestCase):
    def test_package_exposes_exactly_one_config_and_strategy(self) -> None:
        import strategies.trade_hour_v3 as package

        exported = [getattr(package, name) for name in __all__]
        configs = [item for item in exported if isinstance(item, type) and issubclass(item, StrategyConfig)]
        strategies = [item for item in exported if isinstance(item, type) and issubclass(item, Strategy)]
        self.assertEqual(len(configs), 1)
        self.assertEqual(len(strategies), 1)

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        package_dir = Path(__file__).resolve().parents[1]
        defaults = json.loads((package_dir / "configs" / "default.json").read_text())
        TradeHourV3StrategyConfig(**defaults["strategy"])
        self.assertEqual(
            defaults["strategy"]["instrument_id"],
            defaults["backtest"]["markets"][0]["instrument_id"],
        )
        self.assertEqual(
            defaults["strategy"]["bar_type"],
            defaults["backtest"]["markets"][0]["bar_type"],
        )
        self.assertEqual(defaults["backtest"]["days"], 90)

    def test_local_discovery_resolves_package(self) -> None:
        resolved = resolve_strategy("trade_hour_v3", strategies_root=Path(__file__).resolve().parents[2])
        self.assertEqual(resolved.strategy_cls.__name__, "TradeHourV3Strategy")
        self.assertEqual(resolved.config_cls.__name__, "TradeHourV3StrategyConfig")


if __name__ == "__main__":
    unittest.main()
