from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.alpha_trend_cross_period.strategy import AlphaTrendCrossPeriod
from strategies.alpha_trend_cross_period.strategy import AlphaTrendCrossPeriodConfig
from strategies.alpha_trend_cross_period.strategy import AlphaTrendCrossState
from strategies.alpha_trend_cross_period.strategy import position_action


INSTRUMENT = InstrumentId.from_str("BTCUSDT-PERP.BINANCE")
BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-30-MINUTE-LAST-EXTERNAL")


def make_config(**overrides) -> AlphaTrendCrossPeriodConfig:
    """Build an explicit source-default configuration for focused tests."""
    values = {
        "instrument_id": INSTRUMENT,
        "bar_type": BAR_TYPE,
        "multiplier": 1.5,
        "common_period": 15,
        "use_rsi": False,
        "order_fraction": 1.0,
        "warmup_days": 1,
    }
    values.update(overrides)
    return AlphaTrendCrossPeriodConfig(**values)


class AlphaTrendCrossStateTests(unittest.TestCase):
    def test_mfi_uptrend_uses_source_atr_floor(self) -> None:
        state = AlphaTrendCrossState(common_period=2, multiplier=1.5, use_rsi=False)
        self.assertIsNone(state.update(high=11.0, low=9.0, close=10.0, volume=10.0))
        self.assertIsNone(state.update(high=12.0, low=10.0, close=11.0, volume=10.0))
        self.assertEqual(state.value, 7.0)
        state.update(high=13.0, low=11.0, close=12.0, volume=10.0)
        self.assertEqual(state.value, 8.0)

    def test_mfi_downtrend_uses_source_atr_ceiling(self) -> None:
        state = AlphaTrendCrossState(common_period=2, multiplier=1.0, use_rsi=False)
        state.update(high=13.0, low=11.0, close=12.0, volume=10.0)
        state.update(high=12.0, low=10.0, close=11.0, volume=10.0)
        first = state.value
        state.update(high=11.0, low=9.0, close=10.0, volume=10.0)
        self.assertIsNotNone(first)
        self.assertLessEqual(state.value, first)  # type: ignore[arg-type]

    def test_rsi_fallback_initializes_after_source_period_changes(self) -> None:
        state = AlphaTrendCrossState(common_period=2, multiplier=1.0, use_rsi=True)
        state.update(high=11.0, low=9.0, close=10.0, volume=0.0)
        state.update(high=12.0, low=10.0, close=11.0, volume=0.0)
        self.assertFalse(state.initialized)
        state.update(high=13.0, low=11.0, close=12.0, volume=0.0)
        self.assertTrue(state.initialized)
        self.assertEqual(state.value, 9.0)

    def test_two_bar_crosses_emit_without_extra_confirmation_filter(self) -> None:
        state = AlphaTrendCrossState(common_period=1, multiplier=1.0, use_rsi=False)
        state._alpha_values.extend([3.0, 2.0, 1.0])
        signal = state.update(high=5.0, low=4.0, close=4.5, volume=10.0)
        self.assertEqual(signal, "BUY")

    def test_invalid_bar_is_rejected(self) -> None:
        state = AlphaTrendCrossState(common_period=2, multiplier=1.0, use_rsi=False)
        with self.assertRaises(ValueError):
            state.update(high=9.0, low=10.0, close=9.5, volume=1.0)


class AlphaTrendCrossPeriodTests(unittest.TestCase):
    def test_fmz_source_defaults_construct_strategy(self) -> None:
        strategy = AlphaTrendCrossPeriod(make_config())
        self.assertEqual(strategy.config.multiplier, 1.5)
        self.assertEqual(strategy.config.common_period, 15)
        self.assertFalse(strategy.config.use_rsi)
        self.assertEqual(strategy.config.order_fraction, 1.0)

    def test_recommended_preset_is_loadable_and_internally_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        document = json.loads(path.read_text(encoding="utf-8"))
        strategy_values = dict(document["strategy"])
        strategy_values["instrument_id"] = InstrumentId.from_str(strategy_values["instrument_id"])
        strategy_values["bar_type"] = BarType.from_str(strategy_values["bar_type"])
        config = AlphaTrendCrossPeriodConfig(**strategy_values)
        strategy = AlphaTrendCrossPeriod(config)
        market = document["backtest"]["markets"][0]
        self.assertEqual(str(strategy.config.instrument_id), market["instrument_id"])
        self.assertEqual(str(strategy.config.bar_type), market["bar_type"])
        self.assertEqual(strategy.config.instrument_id.venue.value, market["venue"])
        self.assertFalse(document["backtest"]["download"])

    def test_warmup_and_position_fraction_are_validated(self) -> None:
        with self.assertRaises(ValueError):
            AlphaTrendCrossPeriod(make_config(common_period=48, warmup_days=1))
        with self.assertRaises(ValueError):
            AlphaTrendCrossPeriod(make_config(order_fraction=1.1))

    def test_position_lifecycle_preserves_entry_and_reversal_direction(self) -> None:
        self.assertEqual(position_action("BUY", is_long=False, is_short=False), "ENTER_LONG")
        self.assertEqual(position_action("SELL", is_long=True, is_short=False), "REVERSE_SHORT")
        self.assertEqual(position_action("BUY", is_long=False, is_short=True), "REVERSE_LONG")
        self.assertIsNone(position_action("SELL", is_long=False, is_short=True))


if __name__ == "__main__":
    unittest.main()
