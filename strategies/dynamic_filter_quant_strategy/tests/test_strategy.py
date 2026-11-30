import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.dynamic_filter_quant_strategy import (
    DynamicFilterQuantStrategy,
    DynamicFilterQuantStrategyConfig,
)
from strategies.dynamic_filter_quant_strategy.strategy import _DynamicRangeFilter


class PackageTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self) -> None:
        config = DynamicFilterQuantStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            sampling_period=100,
            range_multiplier=3.0,
            order_fraction=0.0186,
            warmup_days=300,
        )
        strategy = DynamicFilterQuantStrategy(config)
        self.assertEqual(strategy.signal_bar_type, config.bar_type)
        self.assertEqual(strategy._filter.sampling_period, 100)
        self.assertEqual(strategy._filter.range_multiplier, 3.0)

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        preset_path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(preset_path.read_text(encoding="utf-8"))
        strategy_data = dict(preset["strategy"])
        config = DynamicFilterQuantStrategyConfig(
            instrument_id=InstrumentId.from_str(strategy_data.pop("instrument_id")),
            bar_type=BarType.from_str(strategy_data.pop("bar_type")),
            **strategy_data,
        )
        market = preset["backtest"]["markets"][0]
        self.assertEqual(config.instrument_id, config.bar_type.instrument_id)
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreaterEqual(config.warmup_days, config.sampling_period * 2 - 1)

    def test_filter_only_signals_when_direction_changes(self) -> None:
        state = _DynamicRangeFilter(sampling_period=2, range_multiplier=1.0)
        signals = [
            result
            for close in (100.0, 90.0, 80.0, 120.0, 130.0, 70.0, 60.0, 140.0)
            if (result := state.update(close)) is not None and any(result)
        ]
        self.assertGreaterEqual(len(signals), 2)
        self.assertTrue(all(long_signal != short_signal for long_signal, short_signal in signals))
        self.assertNotEqual(signals[0], signals[1])

    def test_equal_close_does_not_create_signal(self) -> None:
        state = _DynamicRangeFilter(sampling_period=2, range_multiplier=1.0)
        state.update(100.0)
        self.assertEqual(state.update(100.0), (False, False))

    def test_discovery_resolves_exact_package_classes(self) -> None:
        descriptor = resolve_strategy(
            "dynamic_filter_quant_strategy",
            strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(descriptor.strategy_cls, DynamicFilterQuantStrategy)
        self.assertIs(descriptor.config_cls, DynamicFilterQuantStrategyConfig)


if __name__ == "__main__":
    unittest.main()
