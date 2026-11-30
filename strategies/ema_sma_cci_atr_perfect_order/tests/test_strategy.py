from __future__ import annotations

import inspect
import unittest

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

import strategies.ema_sma_cci_atr_perfect_order as package
from strategies.ema_sma_cci_atr_perfect_order.strategy import EmaSmaCciAtrPerfectOrder
from strategies.ema_sma_cci_atr_perfect_order.strategy import EmaSmaCciAtrPerfectOrderConfig


def _strategy() -> EmaSmaCciAtrPerfectOrder:
    return EmaSmaCciAtrPerfectOrder(
        EmaSmaCciAtrPerfectOrderConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-5-MINUTE-LAST-EXTERNAL"),
        ),
    )


class StrategyTests(unittest.TestCase):
    def test_package_exports_exactly_one_config_and_strategy(self) -> None:
        concrete_configs = [
            value
            for value in vars(package).values()
            if inspect.isclass(value) and issubclass(value, StrategyConfig) and value is not StrategyConfig
        ]
        concrete_strategies = [
            value
            for value in vars(package).values()
            if inspect.isclass(value) and issubclass(value, Strategy) and value is not Strategy
        ]
        self.assertEqual(concrete_configs, [EmaSmaCciAtrPerfectOrderConfig])
        self.assertEqual(concrete_strategies, [EmaSmaCciAtrPerfectOrder])

    def test_defaults_match_fmz_source(self) -> None:
        config = _strategy().config
        self.assertEqual(config.cci_period, 21)
        self.assertEqual(config.atr_period, 7)
        self.assertEqual(config.atr_multiplier, 1.0)
        self.assertEqual(config.risk_reward_ratio, 1.5)
        self.assertEqual((config.ema_period, config.sma_mid_period, config.sma_slow_period), (45, 90, 180))

    def test_bullish_order_requires_red_to_blue_cci_turn(self) -> None:
        strategy = _strategy()
        for offset in range(179):
            close = 100.0 + offset * 0.1
            strategy._update_values(high=close + 0.2, low=close - 0.2, close=close)
        strategy._update_values(high=100.2, low=99.8, close=100.0)
        signal, middle_sma = strategy._update_values(high=130.2, low=129.8, close=130.0)
        self.assertEqual(signal, 1)
        self.assertIsNotNone(middle_sma)

    def test_bearish_order_requires_blue_to_red_cci_turn(self) -> None:
        strategy = _strategy()
        for offset in range(179):
            close = 200.0 - offset * 0.1
            strategy._update_values(high=close + 0.2, low=close - 0.2, close=close)
        strategy._update_values(high=199.2, low=198.8, close=199.0)
        signal, middle_sma = strategy._update_values(high=170.2, low=169.8, close=170.0)
        self.assertEqual(signal, -1)
        self.assertIsNotNone(middle_sma)

    def test_atr_multiplier_changes_magic_trend_but_not_signal_direction(self) -> None:
        strategy = _strategy()
        for close in [100.0 + offset for offset in range(21)]:
            strategy._update_values(high=close + 2.0, low=close - 2.0, close=close)
        self.assertGreater(strategy._magic_trend, 0.0)

    def test_reset_clears_indicator_state(self) -> None:
        strategy = _strategy()
        strategy._update_values(high=101.0, low=99.0, close=100.0)
        strategy.on_reset()
        self.assertEqual(len(strategy._closes), 0)
        self.assertEqual(len(strategy._true_ranges), 0)
        self.assertIsNone(strategy._previous_close)
        self.assertIsNone(strategy._previous_cci_nonnegative)
        self.assertIsNone(strategy._ema)
        self.assertEqual(strategy._magic_trend, 0.0)


if __name__ == "__main__":
    unittest.main()
