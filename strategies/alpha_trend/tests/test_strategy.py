from __future__ import annotations

import unittest
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.alpha_trend.strategy import AlphaTrend
from strategies.alpha_trend.strategy import AlphaTrendConfig
from strategies.alpha_trend.strategy import AlphaTrendState
from strategies.alpha_trend.strategy import position_action


INSTRUMENT = InstrumentId.from_str("BTCUSDT-PERP.BINANCE")
BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")


def make_config(**overrides) -> AlphaTrendConfig:
    """Build a compact valid configuration for focused unit tests."""
    values = {
        "instrument_id": INSTRUMENT,
        "bar_type": BAR_TYPE,
        "multiplier": 1.0,
        "common_period": 2,
        "show_signals": True,
        "use_rsi": False,
        "order_fraction": 1.0,
        "warmup_days": 5,
    }
    values.update(overrides)
    return AlphaTrendConfig(**values)


class AlphaTrendStateTests(unittest.TestCase):
    def test_mfi_uptrend_uses_atr_trailing_floor(self) -> None:
        state = AlphaTrendState(common_period=2, multiplier=1.0, use_rsi=False)
        self.assertIsNone(state.update(high=11.0, low=9.0, close=10.0, volume=10.0))
        self.assertIsNone(state.update(high=12.0, low=10.0, close=11.0, volume=10.0))
        self.assertEqual(state.value, 8.0)
        state.update(high=13.0, low=11.0, close=12.0, volume=10.0)
        self.assertEqual(state.value, 9.0)

    def test_downtrend_never_raises_trailing_ceiling(self) -> None:
        state = AlphaTrendState(common_period=2, multiplier=1.0, use_rsi=False)
        state.update(high=13.0, low=11.0, close=12.0, volume=10.0)
        state.update(high=12.0, low=10.0, close=11.0, volume=10.0)
        first = state.value
        state.update(high=11.0, low=9.0, close=10.0, volume=10.0)
        self.assertIsNotNone(first)
        self.assertLessEqual(state.value, first)  # type: ignore[arg-type]

    def test_rsi_fallback_initializes_after_period_changes(self) -> None:
        state = AlphaTrendState(common_period=2, multiplier=1.0, use_rsi=True)
        state.update(high=11.0, low=9.0, close=10.0, volume=0.0)
        self.assertFalse(state.initialized)
        state.update(high=12.0, low=10.0, close=11.0, volume=0.0)
        self.assertFalse(state.initialized)
        state.update(high=13.0, low=11.0, close=12.0, volume=0.0)
        self.assertTrue(state.initialized)
        self.assertEqual(state.value, 9.0)

    def test_barssince_confirmation_suppresses_unpaired_first_crosses(self) -> None:
        state = AlphaTrendState(common_period=1, multiplier=1.0, use_rsi=False)
        state._bar_index = 10
        self.assertIsNone(state._confirmed_signal(buy_cross=True, sell_cross=False))
        state._bar_index = 12
        self.assertIsNone(state._confirmed_signal(buy_cross=False, sell_cross=True))
        state._bar_index = 14
        self.assertEqual(state._confirmed_signal(buy_cross=True, sell_cross=False), "BUY")
        state._bar_index = 16
        self.assertEqual(state._confirmed_signal(buy_cross=False, sell_cross=True), "SELL")

    def test_invalid_bar_is_rejected(self) -> None:
        state = AlphaTrendState(common_period=2, multiplier=1.0, use_rsi=False)
        with self.assertRaises(ValueError):
            state.update(high=9.0, low=10.0, close=9.5, volume=1.0)


class AlphaTrendStrategyTests(unittest.TestCase):
    def test_default_source_parameters_construct_strategy(self) -> None:
        strategy = AlphaTrend(make_config(common_period=8, warmup_days=21))
        self.assertEqual(strategy.config.multiplier, 1.0)
        self.assertEqual(strategy.config.common_period, 8)
        self.assertFalse(strategy.config.use_rsi)

    def test_warmup_and_position_fraction_are_validated(self) -> None:
        with self.assertRaises(ValueError):
            AlphaTrend(make_config(warmup_days=4))
        with self.assertRaises(ValueError):
            AlphaTrend(make_config(order_fraction=1.1))

    def test_position_action_preserves_entry_and_reversal_lifecycle(self) -> None:
        self.assertEqual(position_action("BUY", is_long=False, is_short=False), "ENTER_LONG")
        self.assertEqual(position_action("SELL", is_long=True, is_short=False), "REVERSE_SHORT")
        self.assertEqual(position_action("BUY", is_long=False, is_short=True), "REVERSE_LONG")
        self.assertIsNone(position_action("SELL", is_long=False, is_short=True))


if __name__ == "__main__":
    unittest.main()
