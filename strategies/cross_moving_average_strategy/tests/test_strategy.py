from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.cross_moving_average_strategy.strategy import CrossMovingAverageStrategy
from strategies.cross_moving_average_strategy.strategy import CrossMovingAverageStrategyConfig
from strategies.cross_moving_average_strategy.strategy import MovingAverageCrossState
from strategies.cross_moving_average_strategy.strategy import RollingSma
from strategies.cross_moving_average_strategy.strategy import RollingVwma
from strategies.cross_moving_average_strategy.strategy import exit_levels
from strategies.cross_moving_average_strategy.strategy import exit_triggered


INSTRUMENT = InstrumentId.from_str("BTCUSDT-PERP.BINANCE")
BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-MINUTE-LAST-EXTERNAL")


def make_config(**overrides) -> CrossMovingAverageStrategyConfig:
    """Build an explicit source-default configuration for focused tests."""
    values = {
        "instrument_id": INSTRUMENT,
        "bar_type": BAR_TYPE,
        "fast_length": 3,
        "slow_length": 266,
        "entry_delay": 3,
        "take_profit_ticks": 10000.0,
        "stop_loss_ticks": 2000.0,
        "order_fraction": 0.1,
        "warmup_days": 1,
    }
    values.update(overrides)
    return CrossMovingAverageStrategyConfig(**values)


class MovingAverageTests(unittest.TestCase):
    def test_sma_uses_the_full_rolling_window(self) -> None:
        state = RollingSma(3)
        self.assertIsNone(state.update(1.0))
        self.assertIsNone(state.update(2.0))
        self.assertEqual(state.update(3.0), 2.0)
        self.assertEqual(state.update(6.0), 11.0 / 3.0)

    def test_vwma_weights_close_by_volume(self) -> None:
        state = RollingVwma(2)
        self.assertIsNone(state.update(10.0, 1.0))
        self.assertEqual(state.update(20.0, 3.0), 17.5)
        self.assertEqual(state.update(30.0, 1.0), 22.5)

    def test_cross_signal_is_delayed_by_exactly_three_bars(self) -> None:
        state = MovingAverageCrossState(fast_length=1, slow_length=2, entry_delay=3)
        bars = [(2.0, 1.0), (1.0, 1.0), (3.0, 1.0), (4.0, 1.0), (5.0, 1.0), (6.0, 1.0)]
        signals = [state.update(close, volume) for close, volume in bars]
        self.assertEqual(signals, [None, None, None, None, None, "LONG"])


class ExitTests(unittest.TestCase):
    def test_source_tick_offsets_are_applied_in_both_directions(self) -> None:
        long_levels = exit_levels(
            direction="LONG",
            entry_price=100.0,
            price_increment=0.1,
            take_profit_ticks=10000.0,
            stop_loss_ticks=2000.0,
        )
        short_levels = exit_levels(
            direction="SHORT",
            entry_price=100.0,
            price_increment=0.1,
            take_profit_ticks=10000.0,
            stop_loss_ticks=2000.0,
        )
        self.assertEqual((long_levels.take_profit, long_levels.stop_loss), (1100.0, -100.0))
        self.assertEqual((short_levels.take_profit, short_levels.stop_loss), (-900.0, 300.0))
        self.assertTrue(exit_triggered("LONG", long_levels, high=1100.0, low=99.0))
        self.assertTrue(exit_triggered("SHORT", short_levels, high=300.0, low=99.0))


class StrategyContractTests(unittest.TestCase):
    def test_source_defaults_construct_strategy(self) -> None:
        strategy = CrossMovingAverageStrategy(make_config())
        self.assertEqual(strategy.config.fast_length, 3)
        self.assertEqual(strategy.config.slow_length, 266)
        self.assertEqual(strategy.config.entry_delay, 3)
        self.assertEqual(strategy.config.take_profit_ticks, 10000.0)
        self.assertEqual(strategy.config.stop_loss_ticks, 2000.0)

    def test_recommended_preset_is_loadable_and_internally_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_values = dict(payload["strategy"])
        strategy_values["instrument_id"] = InstrumentId.from_str(strategy_values["instrument_id"])
        strategy_values["bar_type"] = BarType.from_str(strategy_values["bar_type"])
        config = CrossMovingAverageStrategyConfig(**strategy_values)
        CrossMovingAverageStrategy(config)
        self.assertEqual(config.instrument_id, config.bar_type.instrument_id)
        market = payload["backtest"]["markets"][0]
        self.assertEqual(market["instrument_id"], str(config.instrument_id))
        self.assertEqual(market["bar_type"], str(config.bar_type))
        self.assertFalse(payload["backtest"]["download"])

    def test_invalid_delay_and_insufficient_warmup_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            CrossMovingAverageStrategy(make_config(entry_delay=-1))
        with self.assertRaises(ValueError):
            CrossMovingAverageStrategy(make_config(warmup_days=0))


if __name__ == "__main__":
    unittest.main()
