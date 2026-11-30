from __future__ import annotations

import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId

from strategies.alpha_trend_kama_risk.strategy import AlphaTrendKamaRisk
from strategies.alpha_trend_kama_risk.strategy import AlphaTrendKamaRiskConfig
from strategies.alpha_trend_kama_risk.strategy import AlphaTrendKamaState
from strategies.alpha_trend_kama_risk.strategy import PositionLifecycle


INSTRUMENT = InstrumentId.from_str("BTCUSDT-PERP.BINANCE")
BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-2-HOUR-LAST-EXTERNAL")


def make_config(**overrides) -> AlphaTrendKamaRiskConfig:
    """Build a valid source-style configuration for focused tests."""
    values = {
        "instrument_id": INSTRUMENT,
        "bar_type": BAR_TYPE,
        "multiplier": 1.0,
        "common_period": 14,
        "kama_length": 21,
        "profit_target_pct": 10.0,
        "use_rsi": False,
        "order_fraction": 1.0,
        "warmup_days": 3,
    }
    values.update(overrides)
    return AlphaTrendKamaRiskConfig(**values)


class IndicatorTests(unittest.TestCase):
    def test_manual_kama_uses_source_constants_and_zero_seed(self) -> None:
        state = AlphaTrendKamaState(common_period=1, multiplier=1.0, kama_length=2, use_rsi=False)
        state.update(high=10.0, low=10.0, close=10.0, volume=1.0)
        state.update(high=11.0, low=11.0, close=11.0, volume=1.0)
        state.update(high=12.0, low=12.0, close=12.0, volume=1.0)
        self.assertAlmostEqual(state.kama, 12.0 * 0.666**2)

    def test_signal_preserves_all_source_crossover_alternatives(self) -> None:
        state = AlphaTrendKamaState(common_period=1, multiplier=1.0, kama_length=1, use_rsi=False)
        state._alpha_values.extend([8.0, 10.0, 11.0])
        self.assertEqual(state._signal(current_kama=12.0, previous_kama=9.0, current_alpha=11.5), "BUY")
        state._alpha_values.clear()
        state._alpha_values.extend([12.0, 10.0, 9.0])
        self.assertEqual(state._signal(current_kama=8.0, previous_kama=11.0, current_alpha=8.5), "SELL")

    def test_invalid_bar_is_rejected(self) -> None:
        state = AlphaTrendKamaState(common_period=2, multiplier=1.0, kama_length=2, use_rsi=False)
        with self.assertRaises(ValueError):
            state.update(high=9.0, low=10.0, close=9.5, volume=1.0)


class LifecycleTests(unittest.TestCase):
    def test_reversal_resets_target_from_signal_bar_close(self) -> None:
        lifecycle = PositionLifecycle()
        self.assertEqual(lifecycle.apply_signal("BUY", 100.0, 10.0), "ENTER_LONG")
        self.assertAlmostEqual(lifecycle.partial_exit_price, 110.0)
        self.assertEqual(lifecycle.apply_signal("SELL", 120.0, 10.0), "REVERSE_SHORT")
        self.assertAlmostEqual(lifecycle.partial_exit_price, 108.0)

    def test_partial_exit_fires_once_for_each_position(self) -> None:
        lifecycle = PositionLifecycle()
        lifecycle.apply_signal("BUY", 100.0, 10.0)
        self.assertEqual(lifecycle.partial_exit_side(high=110.01, low=99.0), OrderSide.SELL)
        self.assertIsNone(lifecycle.partial_exit_side(high=120.0, low=100.0))
        lifecycle.apply_signal("SELL", 100.0, 10.0)
        self.assertEqual(lifecycle.partial_exit_side(high=101.0, low=90.0), OrderSide.BUY)


class StrategyTests(unittest.TestCase):
    def test_source_defaults_construct_strategy(self) -> None:
        strategy = AlphaTrendKamaRisk(make_config())
        self.assertEqual(strategy.config.common_period, 14)
        self.assertEqual(strategy.config.kama_length, 21)
        self.assertEqual(strategy.config.profit_target_pct, 10.0)
        self.assertFalse(strategy.config.use_rsi)

    def test_warmup_and_position_fraction_are_validated(self) -> None:
        with self.assertRaises(ValueError):
            AlphaTrendKamaRisk(make_config(warmup_days=1))
        with self.assertRaises(ValueError):
            AlphaTrendKamaRisk(make_config(order_fraction=1.1))


if __name__ == "__main__":
    unittest.main()
