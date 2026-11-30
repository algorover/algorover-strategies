import json
import unittest
from pathlib import Path

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

from strategies.dynamic_support_resistance_breakout_trend_strategy import __all__
from strategies.dynamic_support_resistance_breakout_trend_strategy.strategy import DynamicSupportResistanceBreakoutTrend
from strategies.dynamic_support_resistance_breakout_trend_strategy.strategy import DynamicSupportResistanceBreakoutTrendConfig
from strategies.dynamic_support_resistance_breakout_trend_strategy.strategy import DynamicSupportResistanceSignalState


class DynamicSupportResistanceSignalStateTest(unittest.TestCase):
    def test_explicit_fmz_default_is_accepted(self) -> None:
        config = DynamicSupportResistanceBreakoutTrendConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL",
            ),
            length=21,
        )

        self.assertEqual(config.length, 21)

    def test_confirmed_pivots_set_long_then_short_actions(self) -> None:
        state = DynamicSupportResistanceSignalState(length=7)
        bars = [
            (10.0, 5.0, 7.0),
            (11.0, 4.0, 7.0),
            (12.0, 3.0, 7.0),
            (11.0, 4.0, 7.0),
            (10.0, 5.0, 7.0),
            (9.0, 6.0, 7.0),
            (8.0, 7.0, 7.0),
            (9.0, 6.0, 7.0),
            (10.0, 5.0, 7.0),
            (11.0, 4.0, 7.0),
            (10.0, 5.0, 7.0),
            (9.0, 6.0, 7.0),
        ]
        initial_signals = [state.update(high, low, close) for high, low, close in bars]

        long_signal = state.update(8.0, 7.0, 13.0)
        short_signal = state.update(9.0, 6.0, 2.0)

        self.assertTrue(any(signal.trend == 0 for signal in initial_signals))
        self.assertEqual(long_signal.trend, 1)
        self.assertTrue(long_signal.enter_long)
        self.assertTrue(long_signal.close_short)
        self.assertEqual(short_signal.trend, -1)
        self.assertTrue(short_signal.enter_short)
        self.assertTrue(short_signal.close_long)

    def test_trend_persists_inside_dynamic_levels(self) -> None:
        state = DynamicSupportResistanceSignalState(length=7)
        bars = [
            (10.0, 5.0, 7.0),
            (11.0, 4.0, 7.0),
            (12.0, 3.0, 7.0),
            (11.0, 4.0, 7.0),
            (10.0, 5.0, 7.0),
            (9.0, 6.0, 7.0),
            (8.0, 7.0, 7.0),
            (9.0, 6.0, 7.0),
            (10.0, 5.0, 7.0),
            (11.0, 4.0, 7.0),
            (10.0, 5.0, 7.0),
            (9.0, 6.0, 7.0),
        ]
        for high, low, close in bars:
            state.update(high, low, close)

        state.update(8.0, 7.0, 13.0)
        neutral_bar = state.update(9.0, 6.0, 7.0)

        self.assertEqual(neutral_bar.trend, 1)
        self.assertFalse(neutral_bar.enter_long)
        self.assertTrue(neutral_bar.close_short)


class PackageContractTest(unittest.TestCase):
    def test_package_exports_one_concrete_config_and_strategy(self) -> None:
        exported = {
            name: getattr(
                __import__(
                    "strategies.dynamic_support_resistance_breakout_trend_strategy",
                    fromlist=[name],
                ),
                name,
            )
            for name in __all__
        }
        config_classes = [
            value
            for value in exported.values()
            if isinstance(value, type)
            and issubclass(value, StrategyConfig)
            and value is not StrategyConfig
        ]
        strategy_classes = [
            value
            for value in exported.values()
            if isinstance(value, type)
            and issubclass(value, Strategy)
            and value is not Strategy
        ]

        self.assertEqual(config_classes, [DynamicSupportResistanceBreakoutTrendConfig])
        self.assertEqual(strategy_classes, [DynamicSupportResistanceBreakoutTrend])

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(path.read_text(encoding="utf-8"))
        strategy = preset["strategy"]
        market = preset["backtest"]["markets"][0]

        instrument_id = InstrumentId.from_str(strategy["instrument_id"])
        bar_type = BarType.from_str(strategy["bar_type"])
        config = DynamicSupportResistanceBreakoutTrendConfig.parse(json.dumps(strategy))

        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreater(config.length, 0)
        self.assertEqual(config.instrument_id, instrument_id)
        self.assertEqual(config.bar_type, bar_type)
        self.assertGreater(config.order_fraction, 0.0)
        self.assertGreater(config.warmup_days, 0)


if __name__ == "__main__":
    unittest.main()
