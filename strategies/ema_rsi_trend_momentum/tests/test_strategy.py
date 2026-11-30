from __future__ import annotations

import unittest

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

from strategies.ema_rsi_trend_momentum import EmaRsiTrendMomentum
from strategies.ema_rsi_trend_momentum import EmaRsiTrendMomentumConfig


class EmaRsiTrendMomentumTests(unittest.TestCase):
    def setUp(self) -> None:
        self.config = EmaRsiTrendMomentumConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-MINUTE-LAST-EXTERNAL"),
        )
        self.strategy = EmaRsiTrendMomentum(self.config)

    def test_package_exposes_one_concrete_config_and_strategy(self) -> None:
        import strategies.ema_rsi_trend_momentum as package

        concrete_configs = [
            value
            for value in vars(package).values()
            if isinstance(value, type)
            and issubclass(value, StrategyConfig)
            and value is not StrategyConfig
        ]
        concrete_strategies = [
            value
            for value in vars(package).values()
            if isinstance(value, type)
            and issubclass(value, Strategy)
            and value is not Strategy
        ]
        self.assertEqual(concrete_configs, [EmaRsiTrendMomentumConfig])
        self.assertEqual(concrete_strategies, [EmaRsiTrendMomentum])

    def test_defaults_match_fmz_inputs(self) -> None:
        self.assertEqual(self.config.fast_ema_period, 90)
        self.assertEqual(self.config.slow_ema_period, 300)
        self.assertEqual(self.config.rsi_period, 5)
        self.assertEqual(self.config.rsi_upper_threshold, 85.0)
        self.assertEqual(self.config.rsi_lower_threshold, 45.0)
        self.assertEqual(self.config.take_profit_pct, 5.0)
        self.assertEqual(self.config.stop_loss_pct, 3.0)
        self.assertEqual(self.config.commission_pct, 0.075)

    def test_signal_state_preserves_direction_and_strict_thresholds(self) -> None:
        self.assertEqual(self.strategy._signal_state(101.0, 100.0, 44.0), (True, False))
        self.assertEqual(self.strategy._signal_state(99.0, 100.0, 86.0), (False, True))
        self.assertEqual(self.strategy._signal_state(101.0, 100.0, 45.0), (False, False))
        self.assertEqual(self.strategy._signal_state(99.0, 100.0, 85.0), (False, False))

    def test_indicators_initialize_from_source_bar_closes(self) -> None:
        for close in range(1, 301):
            self.strategy._update_indicators(float(close))
        self.assertTrue(self.strategy._indicators_initialized())

    def test_invalid_period_order_is_rejected(self) -> None:
        config = EmaRsiTrendMomentumConfig(
            instrument_id=self.config.instrument_id,
            bar_type=self.config.bar_type,
            fast_ema_period=300,
            slow_ema_period=90,
        )
        with self.assertRaisesRegex(ValueError, "fast_ema_period"):
            EmaRsiTrendMomentum(config)


if __name__ == "__main__":
    unittest.main()
