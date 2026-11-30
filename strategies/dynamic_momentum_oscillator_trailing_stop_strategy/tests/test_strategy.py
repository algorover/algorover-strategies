import importlib
import json
import unittest
from pathlib import Path

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.discovery import resolve_strategy
from strategies.dynamic_momentum_oscillator_trailing_stop_strategy import (
    DynamicMomentumOscillatorTrailingStopStrategy,
)
from strategies.dynamic_momentum_oscillator_trailing_stop_strategy import (
    DynamicMomentumOscillatorTrailingStopStrategyConfig,
)


class PackageTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self):
        config = DynamicMomentumOscillatorTrailingStopStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            bb_length=20,
            bb_std_dev=2.0,
            stoch_k_length=14,
            stoch_d_length=3,
            stoch_smooth=3,
            atr_length=14,
            atr_multiplier=1.5,
        )
        strategy = DynamicMomentumOscillatorTrailingStopStrategy(config)
        self.assertEqual(int(strategy.config.bb_length), 20)
        self.assertEqual(float(strategy.config.atr_multiplier), 1.5)

    def test_source_signal_direction_and_strict_boundaries(self):
        signal = DynamicMomentumOscillatorTrailingStopStrategy._signals
        self.assertEqual(signal(89.0, 90.0, 110.0, 19.0), (True, False))
        self.assertEqual(signal(111.0, 90.0, 110.0, 81.0), (False, True))
        self.assertEqual(signal(90.0, 90.0, 110.0, 19.0), (False, False))
        self.assertEqual(signal(89.0, 90.0, 110.0, 20.0), (False, False))

    def test_bollinger_bounds_use_population_deviation(self):
        lower, upper = DynamicMomentumOscillatorTrailingStopStrategy._bollinger_bounds(
            (1.0, 2.0, 3.0),
            2.0,
        )
        self.assertAlmostEqual(lower, 0.3670068381)
        self.assertAlmostEqual(upper, 3.6329931619)

    def test_long_trailing_stop_activates_ratchets_and_triggers(self):
        advance = DynamicMomentumOscillatorTrailingStopStrategy._next_trailing_stop
        state = advance(
            is_long=True,
            entry=100.0,
            high=104.0,
            low=99.0,
            distance=5.0,
            active=False,
            previous_extreme=None,
            previous_stop=None,
        )
        self.assertEqual(state, (False, None, None, False))
        state = advance(
            is_long=True,
            entry=100.0,
            high=108.0,
            low=104.0,
            distance=5.0,
            active=state[0],
            previous_extreme=state[1],
            previous_stop=state[2],
        )
        self.assertEqual(state, (True, 108.0, 103.0, False))
        state = advance(
            is_long=True,
            entry=100.0,
            high=107.0,
            low=102.0,
            distance=8.0,
            active=state[0],
            previous_extreme=state[1],
            previous_stop=state[2],
        )
        self.assertEqual(state, (True, 108.0, 103.0, True))

    def test_default_preset_is_loadable_and_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(path.read_text(encoding="utf-8"))
        strategy_values = preset["strategy"]
        config = DynamicMomentumOscillatorTrailingStopStrategyConfig(
            instrument_id=InstrumentId.from_str(strategy_values["instrument_id"]),
            bar_type=BarType.from_str(strategy_values["bar_type"]),
            **{
                key: value
                for key, value in strategy_values.items()
                if key not in {"instrument_id", "bar_type"}
            },
        )
        self.assertEqual(config.instrument_id, config.bar_type.instrument_id)
        market = preset["backtest"]["markets"][0]
        self.assertEqual(market["instrument_id"], strategy_values["instrument_id"])
        self.assertEqual(market["bar_type"], strategy_values["bar_type"])

    def test_package_exports_exactly_one_config_and_strategy(self):
        package = importlib.import_module(
            "strategies.dynamic_momentum_oscillator_trailing_stop_strategy"
        )
        concrete_configs = []
        concrete_strategies = []
        for name in package.__all__:
            value = getattr(package, name)
            if isinstance(value, type) and issubclass(value, StrategyConfig) and value is not StrategyConfig:
                concrete_configs.append(value)
            if isinstance(value, type) and issubclass(value, Strategy) and value is not Strategy:
                concrete_strategies.append(value)
        self.assertEqual(concrete_configs, [DynamicMomentumOscillatorTrailingStopStrategyConfig])
        self.assertEqual(concrete_strategies, [DynamicMomentumOscillatorTrailingStopStrategy])

    def test_local_discovery(self):
        descriptor = resolve_strategy(
            "dynamic_momentum_oscillator_trailing_stop_strategy",
            strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(descriptor.strategy_cls, DynamicMomentumOscillatorTrailingStopStrategy)
        self.assertIs(descriptor.config_cls, DynamicMomentumOscillatorTrailingStopStrategyConfig)


if __name__ == "__main__":
    unittest.main()
