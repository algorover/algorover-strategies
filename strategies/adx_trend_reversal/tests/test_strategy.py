import json
import unittest
from pathlib import Path

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.discovery import resolve_strategy
from strategies.adx_trend_reversal import AdxTrendReversal, AdxTrendReversalConfig
from strategies.adx_trend_reversal.strategy import _entry_signal, _exit_signal


class AdxTrendReversalTests(unittest.TestCase):
    def test_source_defaults_construct_explicitly(self):
        config = AdxTrendReversalConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-2-HOUR-LAST-EXTERNAL"),
            di_length=14,
            adx_smoothing=14,
            adx_threshold=45.0,
        )
        strategy = AdxTrendReversal(config)
        self.assertEqual(strategy.config.di_length, 14)
        self.assertEqual(strategy.config.adx_smoothing, 14)
        self.assertEqual(strategy.config.adx_threshold, 45.0)

    def test_signal_direction_and_strict_threshold(self):
        self.assertTrue(_entry_signal(46.0, 20.0, 30.0, 45.0))
        self.assertFalse(_entry_signal(45.0, 20.0, 30.0, 45.0))
        self.assertFalse(_entry_signal(46.0, 30.0, 20.0, 45.0))
        self.assertTrue(_exit_signal(46.0, 30.0, 20.0, 45.0))
        self.assertFalse(_exit_signal(46.0, 20.0, 30.0, 45.0))

    def test_recommended_preset_is_loadable_and_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_values = payload["strategy"]
        config = AdxTrendReversalConfig(
            instrument_id=InstrumentId.from_str(strategy_values["instrument_id"]),
            bar_type=BarType.from_str(strategy_values["bar_type"]),
            di_length=strategy_values["di_length"],
            adx_smoothing=strategy_values["adx_smoothing"],
            adx_threshold=strategy_values["adx_threshold"],
            order_fraction=strategy_values["order_fraction"],
            warmup_days=strategy_values["warmup_days"],
        )
        self.assertEqual(config.instrument_id, config.bar_type.instrument_id)
        self.assertGreater(config.warmup_days, 0)
        self.assertLessEqual(config.order_fraction, 1.0)

    def test_package_exports_and_discovery(self):
        descriptor = resolve_strategy("adx_trend_reversal", strategies_root=Path(__file__).parents[2])
        self.assertIs(descriptor.config_cls, AdxTrendReversalConfig)
        self.assertIs(descriptor.strategy_cls, AdxTrendReversal)
        concrete_configs = [
            value
            for value in vars(__import__("strategies.adx_trend_reversal", fromlist=["*"])).values()
            if isinstance(value, type)
            and issubclass(value, StrategyConfig)
            and value is not StrategyConfig
        ]
        concrete_strategies = [
            value
            for value in vars(__import__("strategies.adx_trend_reversal", fromlist=["*"])).values()
            if isinstance(value, type) and issubclass(value, Strategy) and value is not Strategy
        ]
        self.assertEqual(concrete_configs, [AdxTrendReversalConfig])
        self.assertEqual(concrete_strategies, [AdxTrendReversal])


if __name__ == "__main__":
    unittest.main()
