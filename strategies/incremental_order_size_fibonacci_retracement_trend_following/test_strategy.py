from __future__ import annotations

import importlib
import json
import unittest
from pathlib import Path

from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

from strategies.incremental_order_size_fibonacci_retracement_trend_following.strategy import (
    IncrementalOrderSizeFibonacciRetracementTrendFollowingConfig,
)
from strategies.incremental_order_size_fibonacci_retracement_trend_following.strategy import (
    _PineSignalEngine,
)


class PineSignalEngineTest(unittest.TestCase):
    def test_fmz_defaults_are_explicitly_constructible(self) -> None:
        config = IncrementalOrderSizeFibonacciRetracementTrendFollowingConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )

        self.assertFalse(config.use_heikin_ashi)
        self.assertEqual(config.stdev_multiplier, 3.0)
        self.assertEqual(config.pivot_length, 14)
        self.assertEqual(config.z_index, 100)
        self.assertEqual(config.fibonacci_percent, 0.0)
        self.assertEqual(config.resolution_minutes, 5)
        self.assertFalse(config.reverse_orders)
        self.assertEqual(config.trailing_stop, 99999.0)
        self.assertEqual(config.take_profit, 30.0)
        self.assertEqual(config.stop_loss, 10.0)

    def test_cross_matches_bidirectional_pine_cross(self) -> None:
        self.assertTrue(_PineSignalEngine._cross(9.0, 11.0, 10.0, 10.0))
        self.assertTrue(_PineSignalEngine._cross(11.0, 9.0, 10.0, 10.0))
        self.assertFalse(_PineSignalEngine._cross(9.0, 9.5, 10.0, 10.0))

    def test_short_lots_close_at_source_take_profit_and_stop_loss(self) -> None:
        engine = _PineSignalEngine(take_profit=30.0, stop_loss=10.0)
        engine.active_side = -1
        engine.short_lot_opens = {"Short": 100.0}

        _, close_keys = engine.update(100.0, 111.0, 69.0, 90.0)

        self.assertEqual(close_keys, ["Short"])
        self.assertEqual(engine.short_lot_opens, {})


class StrategyPackageTest(unittest.TestCase):
    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parent / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy = dict(payload["strategy"])
        strategy["instrument_id"] = InstrumentId.from_str(strategy["instrument_id"])
        strategy["bar_type"] = BarType.from_str(strategy["bar_type"])
        config = IncrementalOrderSizeFibonacciRetracementTrendFollowingConfig(
            **strategy,
        )

        self.assertEqual(config.bar_type.instrument_id, config.instrument_id)
        self.assertEqual(
            payload["backtest"]["markets"][0]["instrument_id"],
            str(config.instrument_id),
        )
        self.assertEqual(
            payload["backtest"]["markets"][0]["bar_type"],
            str(config.bar_type),
        )

    def test_package_exports_exactly_one_config_and_strategy(self) -> None:
        package = importlib.import_module(
            "strategies.incremental_order_size_fibonacci_retracement_trend_following",
        )
        exported = [getattr(package, name) for name in package.__all__]

        configs = [item for item in exported if issubclass(item, StrategyConfig)]
        strategies = [item for item in exported if issubclass(item, Strategy)]
        self.assertEqual(len(configs), 1)
        self.assertEqual(len(strategies), 1)

    def test_local_discovery_resolves_package(self) -> None:
        resolved = resolve_strategy(
            "incremental_order_size_fibonacci_retracement_trend_following",
         strategies_root=Path(__file__).resolve().parents[1])

        self.assertEqual(
            resolved.strategy_cls.__name__,
            "IncrementalOrderSizeFibonacciRetracementTrendFollowing",
        )
        self.assertEqual(
            resolved.config_cls.__name__,
            "IncrementalOrderSizeFibonacciRetracementTrendFollowingConfig",
        )


if __name__ == "__main__":
    unittest.main()
