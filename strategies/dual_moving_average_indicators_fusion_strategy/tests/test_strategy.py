import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.dual_moving_average_indicators_fusion_strategy import (
    DualMovingAverageIndicatorsFusionStrategy,
)
from strategies.dual_moving_average_indicators_fusion_strategy import (
    DualMovingAverageIndicatorsFusionStrategyConfig,
)
from strategies.dual_moving_average_indicators_fusion_strategy.strategy import _apo_state
from strategies.dual_moving_average_indicators_fusion_strategy.strategy import _combined_signal
from strategies.dual_moving_average_indicators_fusion_strategy.strategy import _ema_state


class DualMovingAverageIndicatorsFusionStrategyTests(unittest.TestCase):
    def make_config(self, **overrides) -> DualMovingAverageIndicatorsFusionStrategyConfig:
        values = {
            "instrument_id": InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            "bar_type": BarType.from_str("BTCUSDT-PERP.BINANCE-12-HOUR-LAST-EXTERNAL"),
        }
        values.update(overrides)
        return DualMovingAverageIndicatorsFusionStrategyConfig(**values)

    def test_source_defaults_are_preserved(self):
        config = self.make_config()
        self.assertEqual(config.ema_length, 14)
        self.assertEqual(config.short_ema_length, 10)
        self.assertEqual(config.long_ema_length, 20)
        self.assertFalse(config.reverse)
        self.assertEqual((config.start_day, config.start_month, config.start_year), (1, 1, 2005))

    def test_ema_state_matches_source_comparison_order(self):
        self.assertEqual(_ema_state(0, 100.0, 102.0, 99.0, 101.0, 98.0, 100.0), -1)
        self.assertEqual(_ema_state(0, 100.0, 99.0, 97.0, 98.0, 96.0, 95.0), 1)
        self.assertEqual(_ema_state(-1, 100.0, 100.0, 99.0, 100.0, 99.0, 99.5), -1)

    def test_apo_state_retains_previous_value_at_zero(self):
        self.assertEqual(_apo_state(0, 11.0, 10.0), 1)
        self.assertEqual(_apo_state(0, 9.0, 10.0), -1)
        self.assertEqual(_apo_state(-1, 10.0, 10.0), -1)

    def test_combined_signal_closes_on_disagreement_and_supports_source_reverse(self):
        self.assertEqual(_combined_signal(1, 1), 1)
        self.assertEqual(_combined_signal(-1, -1), -1)
        self.assertEqual(_combined_signal(1, -1), 0)
        self.assertEqual(_combined_signal(1, 1, reverse=True), -1)

    def test_invalid_period_order_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "short_ema_length"):
            DualMovingAverageIndicatorsFusionStrategy(
                self.make_config(short_ema_length=20, long_ema_length=10),
            )

    def test_invalid_source_start_date_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "start date"):
            DualMovingAverageIndicatorsFusionStrategy(self.make_config(start_day=31, start_month=2))


if __name__ == "__main__":
    unittest.main()
