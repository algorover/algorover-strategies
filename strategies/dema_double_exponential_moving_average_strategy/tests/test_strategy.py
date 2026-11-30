import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.dema_double_exponential_moving_average_strategy import DemaDoubleExponentialMovingAverageStrategy
from strategies.dema_double_exponential_moving_average_strategy import DemaDoubleExponentialMovingAverageStrategyConfig
from strategies.dema_double_exponential_moving_average_strategy.strategy import _Dema


class DemaDoubleExponentialMovingAverageStrategyTests(unittest.TestCase):
    def test_fmz_defaults_construct(self):
        config = DemaDoubleExponentialMovingAverageStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-2-HOUR-LAST-EXTERNAL"),
        )
        strategy = DemaDoubleExponentialMovingAverageStrategy(config)

        self.assertEqual(strategy.config.fast_period, 32)
        self.assertEqual(strategy.config.slow_period, 2)
        self.assertEqual(strategy.config.pyramiding, 10)
        self.assertEqual(strategy.config.order_fraction, 0.1)
        self.assertEqual(strategy.config.warmup_days, 6)

    def test_dema_matches_two_ema_formula(self):
        dema = _Dema(2)
        values = [dema.update(value) for value in (1.0, 2.0, 3.0, 4.0)]

        self.assertIsNone(values[1])
        self.assertAlmostEqual(values[2], 3.0)
        self.assertAlmostEqual(values[3], 4.0)

    def test_source_crossover_direction_is_preserved(self):
        long_signal = DemaDoubleExponentialMovingAverageStrategy._cross_signals(
            previous_fast=10.0,
            previous_slow=9.0,
            fast=10.5,
            slow=11.0,
        )
        short_signal = DemaDoubleExponentialMovingAverageStrategy._cross_signals(
            previous_fast=10.0,
            previous_slow=11.0,
            fast=10.5,
            slow=9.0,
        )

        self.assertEqual(long_signal, (True, False))
        self.assertEqual(short_signal, (False, True))

    def test_equal_previous_values_can_start_a_cross(self):
        signals = DemaDoubleExponentialMovingAverageStrategy._cross_signals(
            previous_fast=10.0,
            previous_slow=10.0,
            fast=10.0,
            slow=10.1,
        )

        self.assertEqual(signals, (True, False))

    def test_reset_recreates_indicator_state(self):
        config = DemaDoubleExponentialMovingAverageStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-2-HOUR-LAST-EXTERNAL"),
        )
        strategy = DemaDoubleExponentialMovingAverageStrategy(config)
        original_fast = strategy._fast
        strategy._previous_fast = 1.0

        strategy.on_reset()

        self.assertIsNot(strategy._fast, original_fast)
        self.assertIsNone(strategy._previous_fast)
        self.assertIsNone(strategy._previous_slow)


if __name__ == "__main__":
    unittest.main()

from types import SimpleNamespace
from unittest.mock import Mock


def test_holding_limit_closes_without_cross_despite_pending():
    strategy=SimpleNamespace(config=SimpleNamespace(instrument_id='id',max_hold_bars=84),
        signal_bar_type='bar',instrument=object(),_advance=Mock(return_value=(False,False)),_held_bars=83,
        portfolio=SimpleNamespace(is_flat=lambda _:False),cancel_all_orders=Mock(),close_all_positions=Mock(),
        _has_pending_orders=lambda:True,_submit_market=Mock())
    strategy._holding_limit_reached=lambda:DemaDoubleExponentialMovingAverageStrategy._holding_limit_reached(strategy)
    bar=SimpleNamespace(bar_type='bar',close=SimpleNamespace(as_double=lambda:100))
    DemaDoubleExponentialMovingAverageStrategy.on_bar(strategy,bar)
    strategy.close_all_positions.assert_called_once_with('id',reduce_only=True)
    strategy._submit_market.assert_not_called()
