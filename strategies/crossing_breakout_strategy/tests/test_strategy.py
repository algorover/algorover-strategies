from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.crossing_breakout_strategy.strategy import CrossingBreakoutStrategy
from strategies.crossing_breakout_strategy.strategy import CrossingBreakoutStrategyConfig
from strategies.crossing_breakout_strategy.strategy import PercentChangeState
from strategies.crossing_breakout_strategy.strategy import percent_change_signal


INSTRUMENT = InstrumentId.from_str("BTCUSDT-PERP.BINANCE")
BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")


def make_config(**overrides) -> CrossingBreakoutStrategyConfig:
    """Build explicit FMZ defaults without coupling the preset to them."""
    values = {
        "instrument_id": INSTRUMENT,
        "bar_type": BAR_TYPE,
        "long_or_short": True,
        "up_or_down": True,
        "percent_input": 4.5,
        "close_position_days": 4,
        "order_fraction": 1.0,
        "warmup_days": 1,
    }
    values.update(overrides)
    return CrossingBreakoutStrategyConfig(**values)


class CrossingBreakoutStrategyTests(unittest.TestCase):
    def test_explicit_fmz_defaults_construct(self) -> None:
        config = make_config()
        strategy = CrossingBreakoutStrategy(config)

        self.assertTrue(config.long_or_short)
        self.assertTrue(config.up_or_down)
        self.assertEqual(config.percent_input, 4.5)
        self.assertEqual(config.close_position_days, 4)
        self.assertEqual(config.order_fraction, 1.0)
        self.assertIsNotNone(strategy)

    def test_signal_helper_preserves_up_and_down_direction(self) -> None:
        self.assertTrue(
            percent_change_signal(
                previous_close=100.0,
                current_close=104.6,
                up_or_down=True,
                percent_input=4.5,
            )
        )
        self.assertTrue(
            percent_change_signal(
                previous_close=100.0,
                current_close=95.4,
                up_or_down=False,
                percent_input=4.5,
            )
        )
        self.assertFalse(
            percent_change_signal(
                previous_close=100.0,
                current_close=104.49,
                up_or_down=True,
                percent_input=4.5,
            )
        )

    def test_exit_occurs_four_bars_after_latest_signal(self) -> None:
        state = PercentChangeState(
            up_or_down=True,
            percent_input=4.5,
            close_position_days=4,
        )
        closes = [100.0, 105.0, 106.0, 107.0, 108.0, 109.0]
        updates = [state.update(close) for close in closes]

        self.assertTrue(updates[1].signal)
        self.assertEqual(updates[1].bars_since_signal, 0)
        self.assertFalse(updates[4].exit_due)
        self.assertTrue(updates[5].exit_due)

    def test_repeated_signal_resets_exit_countdown(self) -> None:
        state = PercentChangeState(
            up_or_down=True,
            percent_input=4.5,
            close_position_days=4,
        )
        updates = [state.update(close) for close in [100.0, 105.0, 106.0, 112.0, 113.0]]

        self.assertEqual(updates[2].bars_since_signal, 1)
        self.assertTrue(updates[3].signal)
        self.assertEqual(updates[3].bars_since_signal, 0)
        self.assertEqual(updates[4].bars_since_signal, 1)

    def test_invalid_allocation_and_non_daily_bar_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            CrossingBreakoutStrategy(make_config(order_fraction=1.01))
        hourly = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
        with self.assertRaises(ValueError):
            CrossingBreakoutStrategy(make_config(bar_type=hourly))

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        preset_path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(preset_path.read_text(encoding="utf-8"))
        values = dict(preset["strategy"])
        values["instrument_id"] = InstrumentId.from_str(values["instrument_id"])
        values["bar_type"] = BarType.from_str(values["bar_type"])
        config = CrossingBreakoutStrategyConfig(**values)

        self.assertEqual(config.bar_type.instrument_id, config.instrument_id)
        self.assertGreater(config.percent_input, 0)
        self.assertGreater(config.close_position_days, 0)
        self.assertGreater(config.warmup_days, 0)
        self.assertLessEqual(config.order_fraction, 1)
        self.assertIsInstance(CrossingBreakoutStrategy(config), CrossingBreakoutStrategy)


if __name__ == "__main__":
    unittest.main()
