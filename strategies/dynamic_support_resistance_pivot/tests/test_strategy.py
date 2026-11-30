import importlib
import json
import unittest
from pathlib import Path

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.discovery import resolve_strategy as _resolve_strategy
from strategies.dynamic_support_resistance_pivot import (
    DynamicSupportResistancePivot,
    DynamicSupportResistancePivotConfig,
)
from strategies.dynamic_support_resistance_pivot.strategy import (
    _PivotSignalTracker,
    _protection_prices,
)


def resolve_strategy(name: str):
    return _resolve_strategy(name, strategies_root=Path(__file__).resolve().parents[2])


class DynamicSupportResistancePivotTests(unittest.TestCase):
    def test_source_defaults_construct_explicitly(self):
        config = DynamicSupportResistancePivotConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            pivot_length=2,
            support_resistance_distance_pct=0.4,
            stop_loss_pct=10.0,
            take_profit_pct=26.0,
            warmup_days=5,
        )
        strategy = DynamicSupportResistancePivot(config)
        self.assertEqual(strategy.config.pivot_length, 2)
        self.assertEqual(strategy.config.take_profit_pct, 26.0)

    def test_confirmed_pivots_generate_directional_crosses(self):
        tracker = _PivotSignalTracker(length=1, distance_pct=2.0)
        tracker.update(high=10.0, low=8.0, close=9.0)
        tracker.update(high=12.0, low=7.0, close=8.0)
        tracker.update(high=11.0, low=8.0, close=6.9)
        long_snapshot = tracker.update(high=10.0, low=8.0, close=7.1)
        self.assertTrue(long_snapshot.long_signal)
        self.assertEqual(long_snapshot.support, 7.0)
        self.assertEqual(long_snapshot.resistance, 12.0)

        tracker.update(high=13.0, low=9.0, close=13.1)
        short_snapshot = tracker.update(high=11.0, low=8.0, close=12.9)
        self.assertTrue(short_snapshot.short_signal)
        self.assertEqual(short_snapshot.resistance, 13.0)

    def test_protection_prices_preserve_long_and_short_direction(self):
        self.assertEqual(
            _protection_prices(
                100.0,
                is_long=True,
                stop_loss_pct=10.0,
                take_profit_pct=26.0,
            ),
            (90.0, 126.0),
        )
        short_stop, short_profit = _protection_prices(
            100.0,
            is_long=False,
            stop_loss_pct=10.0,
            take_profit_pct=26.0,
        )
        self.assertAlmostEqual(short_stop, 110.0)
        self.assertAlmostEqual(short_profit, 74.0)

    def test_default_preset_is_loadable_and_consistent(self):
        preset_path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(preset_path.read_text(encoding="utf-8"))
        strategy_values = payload["strategy"]
        config = DynamicSupportResistancePivotConfig(
            instrument_id=InstrumentId.from_str(strategy_values["instrument_id"]),
            bar_type=BarType.from_str(strategy_values["bar_type"]),
            pivot_length=strategy_values["pivot_length"],
            support_resistance_distance_pct=strategy_values[
                "support_resistance_distance_pct"
            ],
            stop_loss_pct=strategy_values["stop_loss_pct"],
            take_profit_pct=strategy_values["take_profit_pct"],
            order_fraction=strategy_values["order_fraction"],
            max_total_exposure_fraction=strategy_values["max_total_exposure_fraction"],
            warmup_days=strategy_values["warmup_days"],
        )
        self.assertEqual(config.instrument_id, config.bar_type.instrument_id)
        self.assertGreaterEqual(config.warmup_days, 2 * config.pivot_length + 1)
        self.assertEqual(payload["backtest"]["markets"][0]["bar_type"], str(config.bar_type))

    def test_package_exports_exactly_one_concrete_pair(self):
        package = importlib.import_module("strategies.dynamic_support_resistance_pivot")
        exported = [getattr(package, name) for name in package.__all__]
        config_types = [
            value
            for value in exported
            if isinstance(value, type) and issubclass(value, StrategyConfig)
        ]
        strategy_types = [
            value
            for value in exported
            if isinstance(value, type) and issubclass(value, Strategy)
        ]
        self.assertEqual(config_types, [DynamicSupportResistancePivotConfig])
        self.assertEqual(strategy_types, [DynamicSupportResistancePivot])

    def test_discovery_resolves_package(self):
        descriptor = resolve_strategy("dynamic_support_resistance_pivot")
        self.assertIs(descriptor.strategy_cls, DynamicSupportResistancePivot)
        self.assertIs(descriptor.config_cls, DynamicSupportResistancePivotConfig)


if __name__ == "__main__":
    unittest.main()
