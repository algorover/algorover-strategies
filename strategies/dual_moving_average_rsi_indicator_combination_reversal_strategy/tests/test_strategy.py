import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.dual_moving_average_rsi_indicator_combination_reversal_strategy import (
    DualMovingAverageRsiIndicatorCombinationReversalStrategy,
    DualMovingAverageRsiIndicatorCombinationReversalStrategyConfig,
)
from strategies.dual_moving_average_rsi_indicator_combination_reversal_strategy.strategy import _SignalSchedule


class StrategyTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self):
        config = DualMovingAverageRsiIndicatorCombinationReversalStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            psar_start=0.02,
            psar_increment=0.02,
            psar_maximum=0.2,
            adx_smoothing=30,
            di_length=30,
            bb_length=50,
            bb_multiplier=0.5,
            alert_level=0.1,
            impulse_level=0.75,
            rsi_length=14,
            adx_ceiling=18.5,
            quantity=10.0,
            warmup_days=7,
        )
        strategy = DualMovingAverageRsiIndicatorCombinationReversalStrategy(config)
        self.assertEqual(strategy.signal_bar_type.spec.step, 1)
        self.assertEqual(str(strategy.signal_bar_type), "BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")

    def test_entry_edge_closes_exactly_three_bars_later(self):
        schedule = _SignalSchedule()
        first = schedule.update(True, False)
        second = schedule.update(True, False)
        third = schedule.update(False, False)
        fourth = schedule.update(False, False)
        self.assertTrue(first[0])
        self.assertFalse(second[0])
        self.assertFalse(third[2])
        self.assertTrue(fourth[2])

    def test_default_preset_is_loadable_and_internally_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_data = dict(payload["strategy"])
        config = DualMovingAverageRsiIndicatorCombinationReversalStrategyConfig(
            instrument_id=InstrumentId.from_str(strategy_data.pop("instrument_id")),
            bar_type=BarType.from_str(strategy_data.pop("bar_type")),
            **strategy_data,
        )
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertEqual(config.instrument_id.venue.value, market["venue"])
        self.assertGreaterEqual(config.warmup_days * 24, config.di_length + config.adx_smoothing)

    def test_local_discovery(self):
        descriptor = resolve_strategy("dual_moving_average_rsi_indicator_combination_reversal_strategy", strategies_root=Path(__file__).resolve().parents[2])
        self.assertIs(descriptor.strategy_cls, DualMovingAverageRsiIndicatorCombinationReversalStrategy)
        self.assertIs(descriptor.config_cls, DualMovingAverageRsiIndicatorCombinationReversalStrategyConfig)


if __name__ == "__main__":
    unittest.main()
