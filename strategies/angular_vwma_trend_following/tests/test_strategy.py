from __future__ import annotations

import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.angular_vwma_trend_following.strategy import AngularVwmaTrendFollowing
from strategies.angular_vwma_trend_following.strategy import AngularVwmaTrendFollowingConfig
from strategies.angular_vwma_trend_following.strategy import CloseBasedStopState
from strategies.angular_vwma_trend_following.strategy import EmaState
from strategies.angular_vwma_trend_following.strategy import SignalSnapshot
from strategies.angular_vwma_trend_following.strategy import VwmaState
from strategies.angular_vwma_trend_following.strategy import position_action


INSTRUMENT = InstrumentId.from_str("BTCUSDT-PERP.BINANCE")
BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-2-HOUR-LAST-EXTERNAL")


def make_config(**overrides) -> AngularVwmaTrendFollowingConfig:
    """Build a source-default configuration for focused tests."""
    values = {
        "instrument_id": INSTRUMENT,
        "bar_type": BAR_TYPE,
        "ma_length": 25,
        "use_bias": False,
        "use_trailing": True,
        "trailing_percent": 1.0,
        "angle_period": 14,
        "order_fraction": 1.0,
        "warmup_days": 17,
    }
    values.update(overrides)
    return AngularVwmaTrendFollowingConfig(**values)


class IndicatorTests(unittest.TestCase):
    def test_vwma_uses_price_volume_weights_over_full_window(self) -> None:
        state = VwmaState(2)
        self.assertIsNone(state.update(10.0, 1.0))
        self.assertAlmostEqual(state.update(20.0, 3.0), 17.5)
        self.assertAlmostEqual(state.update(30.0, 1.0), 22.5)

    def test_ema_is_seeded_with_first_source_value(self) -> None:
        state = EmaState(3)
        self.assertEqual(state.update(1.0), 1.0)
        self.assertEqual(state.update(2.0), 1.5)
        self.assertEqual(state.update(3.0), 2.25)


class SourceLifecycleTests(unittest.TestCase):
    def test_existing_position_exits_on_opposite_cross_instead_of_reversing(self) -> None:
        long_signal = SignalSnapshot("LONG", True, False, 50.0)
        short_signal = SignalSnapshot("SHORT", False, True, -10.0)
        self.assertEqual(position_action(long_signal, is_long=False, is_short=False), "ENTER_LONG")
        self.assertEqual(position_action(short_signal, is_long=True, is_short=False), "EXIT")
        self.assertEqual(position_action(long_signal, is_long=False, is_short=True), "EXIT")

    def test_short_angle_condition_preserves_source_less_than_or_equal_direction(self) -> None:
        snapshot = SignalSnapshot("SHORT", False, True, 20.0)
        self.assertEqual(position_action(snapshot, is_long=False, is_short=False), "ENTER_SHORT")

    def test_stop_is_replaced_from_each_close_and_can_move_away(self) -> None:
        state = CloseBasedStopState(1.0)
        self.assertEqual(state.replace("LONG", 100.0), 99.0)
        self.assertEqual(state.replace("LONG", 90.0), 89.1)
        self.assertTrue(state.triggered(high=91.0, low=89.0))
        self.assertAlmostEqual(state.replace("SHORT", 100.0), 101.0)
        self.assertAlmostEqual(state.replace("SHORT", 110.0), 111.1)


class StrategyContractTests(unittest.TestCase):
    def test_source_defaults_construct_strategy(self) -> None:
        strategy = AngularVwmaTrendFollowing(make_config())
        self.assertEqual(strategy.config.ma_length, 25)
        self.assertEqual(strategy.config.angle_period, 14)
        self.assertEqual(strategy.config.trailing_percent, 1.0)
        self.assertFalse(strategy.config.use_bias)

    def test_invalid_source_and_risk_values_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            AngularVwmaTrendFollowing(make_config(ma_length=1))
        with self.assertRaises(ValueError):
            AngularVwmaTrendFollowing(make_config(trailing_percent=0.05))
        with self.assertRaises(ValueError):
            AngularVwmaTrendFollowing(make_config(order_fraction=1.1))
        with self.assertRaises(ValueError):
            AngularVwmaTrendFollowing(make_config(warmup_days=16))


if __name__ == "__main__":
    unittest.main()
