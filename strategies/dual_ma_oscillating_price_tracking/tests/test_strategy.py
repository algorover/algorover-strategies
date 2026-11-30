from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.dual_ma_oscillating_price_tracking.strategy import DualMaOscillatingPriceTrackingConfig
from strategies.dual_ma_oscillating_price_tracking.strategy import EntryDirection
from strategies.dual_ma_oscillating_price_tracking.strategy import SourceSignalState


class DualMaOscillatingPriceTrackingTest(unittest.TestCase):
    def test_source_defaults_construct_config(self) -> None:
        config = DualMaOscillatingPriceTrackingConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-2-HOUR-LAST-EXTERNAL"),
            coloured_period=18,
            medium_period=55,
            supertrend_factor=3.618,
            supertrend_period=5,
            chaikin_length=10,
            chaikin_roc_length=12,
            chaikin_threshold=3.5,
            rsi_period=11,
            overbought=70.0,
            oversold=30.0,
            long_take_profit_rsi=63.8,
            short_take_profit_rsi=36.2,
            stop_fraction=0.7,
            warmup_days=8,
            initial_capital=100000.0,
            order_fraction=0.0639246,
        )

        self.assertEqual(config.coloured_period, 18)
        self.assertEqual(config.medium_period, 55)
        self.assertEqual(config.supertrend_factor, 3.618)
        self.assertEqual(config.chaikin_threshold, 3.5)
        self.assertEqual(config.stop_fraction, 0.7)

    def test_buffered_long_requires_trigger_volatility_and_green_bar(self) -> None:
        state = self._state()
        state.long_buffer = True
        state.trigger_long = True
        state.medium_ema.value = 90.0
        state.range_ema.value = 10.0
        state.range_history.extend([10.0] * 12)

        decision = state.update(100.0, 112.0, 99.0, 110.0)

        self.assertIs(decision.entry, EntryDirection.LONG)
        self.assertEqual(state.entry_value_up, 110.0)
        self.assertAlmostEqual(state.stop_up, 100.9)
        self.assertFalse(state.long_buffer)

    def test_source_long_stop_does_not_create_a_short_stop(self) -> None:
        state = self._state()
        state.entry_value_down = 100.0
        state.stop_down = 107.0
        state.down = True

        decision = state.update(100.0, 110.0, 108.0, 109.0)

        self.assertFalse(decision.close_short)

    def test_previous_opposite_signal_closes_position_on_next_bar(self) -> None:
        state = self._state()
        state.shorte = True

        decision = state.update(100.0, 101.0, 99.0, 100.0)

        self.assertTrue(decision.close_long)

    def test_warmup_does_not_create_trading_state(self) -> None:
        state = self._state()
        for value in range(1, 100):
            close = float(value)
            state.warmup(high=close + 2.0, low=close - 1.0, close=close)

        self.assertFalse(state.long_buffer)
        self.assertFalse(state.short_buffer)
        self.assertFalse(state.up)
        self.assertFalse(state.down)

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        config_path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(config_path.read_text(encoding="utf-8"))
        strategy = payload["strategy"]
        markets = payload["backtest"]["markets"]
        config = DualMaOscillatingPriceTrackingConfig(
            instrument_id=InstrumentId.from_str(strategy["instrument_id"]),
            bar_type=BarType.from_str(strategy["bar_type"]),
            **{key: value for key, value in strategy.items() if key not in {"instrument_id", "bar_type"}},
        )

        self.assertEqual(len(markets), 1)
        self.assertEqual(markets[0]["instrument_id"], strategy["instrument_id"])
        self.assertEqual(markets[0]["bar_type"], strategy["bar_type"])
        self.assertGreater(config.overbought, config.long_take_profit_rsi)
        self.assertGreater(config.long_take_profit_rsi, config.short_take_profit_rsi)
        self.assertGreater(config.short_take_profit_rsi, config.oversold)
        self.assertGreaterEqual(config.warmup_days * 12, config.medium_period)

    @staticmethod
    def _state() -> SourceSignalState:
        return SourceSignalState(
            coloured_period=18,
            medium_period=55,
            supertrend_factor=3.618,
            supertrend_period=5,
            chaikin_length=10,
            chaikin_roc_length=12,
            chaikin_threshold=3.5,
            rsi_period=11,
            overbought=70.0,
            oversold=30.0,
            long_take_profit_rsi=63.8,
            short_take_profit_rsi=36.2,
            stop_fraction=0.7,
        )


if __name__ == "__main__":
    unittest.main()
