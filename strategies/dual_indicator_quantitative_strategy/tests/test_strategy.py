import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.dual_indicator_quantitative_strategy import (
    DualIndicatorQuantitativeStrategy,
    DualIndicatorQuantitativeStrategyConfig,
)
from strategies.dual_indicator_quantitative_strategy.strategy import (
    ravi_state,
    reversal123_state,
)


class DualIndicatorQuantitativeStrategyTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self):
        config = DualIndicatorQuantitativeStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            stochastic_period=14,
            stochastic_k_smoothing=1,
            stochastic_d_period=3,
            stochastic_level=50.0,
            ravi_fast_period=7,
            ravi_slow_period=65,
            ravi_trade_line=0.14,
            trade_reverse=False,
        )
        strategy = DualIndicatorQuantitativeStrategy(config)
        self.assertEqual(strategy.config.ravi_slow_period, 65)
        self.assertFalse(strategy.config.trade_reverse)

    def test_source_signal_directions_and_sticky_states(self):
        self.assertEqual(
            reversal123_state(
                (98.0, 99.0, 100.0),
                fast=55.0,
                slow=60.0,
                level=50.0,
                previous=-1,
            ),
            1,
        )
        self.assertEqual(
            reversal123_state(
                (100.0, 99.0, 98.0),
                fast=45.0,
                slow=40.0,
                level=50.0,
                previous=1,
            ),
            -1,
        )
        self.assertEqual(ravi_state(101.0, 100.0, trade_line=0.14, previous=0), 1)
        self.assertEqual(ravi_state(100.0, 100.0, trade_line=0.14, previous=1), -1)
        self.assertEqual(ravi_state(100.14, 100.0, trade_line=0.14, previous=1), 1)

    def test_recommended_preset_is_loadable_and_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_data = payload["strategy"]
        config = DualIndicatorQuantitativeStrategyConfig(
            instrument_id=InstrumentId.from_str(strategy_data.pop("instrument_id")),
            bar_type=BarType.from_str(strategy_data.pop("bar_type")),
            **strategy_data,
        )
        self.assertEqual(config.instrument_id, config.bar_type.instrument_id)
        self.assertGreaterEqual(config.warmup_days * 24, config.ravi_slow_period)
        self.assertLessEqual(config.ravi_fast_period, config.ravi_slow_period)

    def test_local_discovery(self):
        descriptor = resolve_strategy(
            "dual_indicator_quantitative_strategy",
            strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(descriptor.strategy_cls, DualIndicatorQuantitativeStrategy)
        self.assertIs(descriptor.config_cls, DualIndicatorQuantitativeStrategyConfig)


if __name__ == "__main__":
    unittest.main()
